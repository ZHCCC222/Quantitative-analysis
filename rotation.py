"""ETF 动量轮动策略 + 训练/验证/测试三段验证。

思路（社区验证的主流方向）: 每 REBAL 个交易日, 按过去 LOOKBACK 日收益率排名,
持有动量最强的 TOP_N 只 ETF, 等权分配, 全仓进出。
信号用 T-1 收盘计算, T 日收盘成交 (防未来函数)。

用法: python rotation.py [--pool 510300,510500,513100,513180,518880,512890]
"""
import os
import sys
from itertools import product

import numpy as np
import pandas as pd

DATA_DIR = "data"

_pool_arg = [a for a in sys.argv if a.startswith("--pool")]
if _pool_arg:
    SYMBOLS = _pool_arg[0].split("=")[1].split(",")
else:
    SYMBOLS = ["510300", "510500", "513100", "513180", "518880", "512890"]

NAMES = {
    "510300": "沪深300", "510500": "中证500", "513100": "纳指ETF",
    "513180": "恒生科技", "518880": "黄金ETF", "512890": "红利低波",
    "512880": "证券ETF", "159915": "创业板", "510050": "上证50",
    "511010": "国债ETF", "512010": "医药ETF", "159928": "消费ETF",
}
COMMISSION_RATE = 0.0001
SLIPPAGE = 0.0005
INIT_CASH = 10_000.0
TRAIN_RATIO, VALID_RATIO = 0.6, 0.2
DEFENSIVE = ["511010", "518880", "512890"]  # 防御子池: 国债/黄金/红利低波


def calc_factor(prices: pd.DataFrame, lookback: int, factor: str = "momentum",
                weights: tuple[float, float] = (0.5, 0.5)) -> pd.DataFrame:
    """计算因子得分矩阵(越高越好, 与prices同索引同列)。
    momentum: 动量 = 过去lookback日收益率
    efficiency: 效率比 = |净变动| / 路径总长度 (过滤震荡噪音, 流畅度)
    lowvol: 低波动 = -lookback日收益标准差 (越稳分越高)
    slope: 斜率动量 = lookback日对数价格线性回归斜率, 用价格尺度归一
    composite: 横截面排名归一后按 weights 加权合成 (默认动量0.5+效率0.5)
    """
    if factor == "momentum":
        return prices / prices.shift(lookback) - 1
    if factor == "efficiency":
        net = prices.diff(lookback).abs()
        path = prices.diff().abs().rolling(lookback).sum()
        return (net / path.replace(0, np.nan)).fillna(0)
    if factor == "lowvol":
        return -prices.pct_change().rolling(lookback).std()
    if factor == "slope":
        logp = np.log(prices)
        x = np.arange(lookback)
        x_mean = x.mean()
        denom = ((x - x_mean) ** 2).sum()
        slopes = logp.rolling(lookback).apply(
            lambda w: ((w - w.mean()) * (x - x_mean)).sum() / denom, raw=True
        )
        return slopes * lookback  # 乘窗口=窗口内累计斜率变动量
    if factor == "composite":
        mom = prices / prices.shift(lookback) - 1
        net = prices.diff(lookback).abs()
        path = prices.diff().abs().rolling(lookback).sum()
        eff = (net / path.replace(0, np.nan)).fillna(0)
        # 横截面排名归一(0~1), 消除量纲差异
        mom_r = mom.rank(axis=1, pct=True)
        eff_r = eff.rank(axis=1, pct=True)
        return weights[0] * mom_r + weights[1] * eff_r
    raise ValueError(f"未知因子: {factor}")


def load_prices(symbols: list[str] | None = None) -> pd.DataFrame:
    symbols = symbols or SYMBOLS
    frames = []
    for sym in symbols:
        path = os.path.join(DATA_DIR, f"{sym}.csv")
        if not os.path.exists(path):
            raise SystemExit(f"缺少数据文件 {path}，请先运行: python fetch_data.py {sym}")
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        df.columns = [c.strip() for c in df.columns]
        frames.append(df["收盘"].rename(sym))
    prices = pd.concat(frames, axis=1, join="inner").sort_index()
    prices = prices.dropna()
    return prices


def load_opens(symbols: list[str] | None = None) -> pd.DataFrame:
    """开盘价DataFrame(列名=symbol, 与load_prices对齐), 用于成交假设验证。"""
    symbols = symbols or SYMBOLS
    frames = []
    for sym in symbols:
        path = os.path.join(DATA_DIR, f"{sym}.csv")
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        df.columns = [c.strip() for c in df.columns]
        frames.append(df["开盘"].rename(sym))
    opens = pd.concat(frames, axis=1, join="inner").sort_index()
    opens = opens.dropna()
    return opens


def run_rotation(prices: pd.DataFrame, lookback: int, top_n: int, rebal: int,
                 hyst: float = 0.0, gate: bool = False, start: int = 0,
                 end: int | None = None, regime: bool = False,
                 opens: pd.DataFrame | None = None, factor: str = "momentum",
                 weights: tuple[float, float] = (0.5, 0.5),
                 stop_loss: float = 0.0, dd_stop: float = 0.0,
                 max_changes: int | None = None, rank_hyst: float = 0.0,
                 gate_tiered: bool = False) -> tuple:
    """返回 (净值Series, 调仓次数)。信号用 T-1, 成交用 T。
    hyst: 迟滞阈值。候选因子得分的平均必须超过当前持仓平均的(1+hyst)才换仓。
    gate: 波动率门控(需池内含510300)。市场20日年化波动率高于250日75分位时, 只动用30%资金。
    regime: 指数趋势过滤(需池内含510300)。510300的20日动量为负时, 只在防御子池(国债/黄金/红利)中轮动。
    start/end: 回测区间[start, end)。门控指标用完整序列计算(防NaN)。
    opens: 若提供, 用次日开盘价成交(更贴近真实: 信号T-1收盘生成, T日开盘执行)。
    factor: 因子名(见calc_factor), 默认momentum。
    stop_loss: 单标的止损。持仓T-1收盘价 <= 买入价*(1-stop_loss) 时 T日开盘强制卖出。
    dd_stop: 组合回撤止损。净值自高点回撤超比例时全转现金, 创新高后恢复。
    max_changes: 每次调仓最多替换的持仓数(社区生产级做法, 降换手磨损)。
    rank_hyst: rank01差值迟滞(0~1)。候选排名均值需超过持仓排名均值+该值才换仓, 优先于hyst。
    gate_tiered: 4档波动率门控(百分位>=40/30/25 → 仓位10%/40%/70%)。
    """
    n = len(prices)
    if end is None:
        end = n
    cash = INIT_CASH
    holdings: list[tuple[str, int, float]] = []
    equity = np.empty(end - start)
    trades = 0
    stop_hits = 0
    protected = False
    peak = INIT_CASH

    scores = calc_factor(prices, lookback, factor, weights)

    def sell_all(i: int) -> None:
        nonlocal cash, holdings
        for sym, shares, _ in list(holdings):
            sp = trade_price(sym, i, "sell")
            cash += shares * sp * (1 - COMMISSION_RATE)
        holdings = []

    def trade_price(sym: str, i: int, side: str) -> float:
        if opens is not None:
            px = opens[sym].iloc[i]
        else:
            px = prices[sym].iloc[i]
        return px * (1 + SLIPPAGE) if side == "buy" else px * (1 - SLIPPAGE)

    if gate and "510300" in prices.columns:
        bench_ret = prices["510300"].pct_change()
        vol = bench_ret.rolling(20).std() * np.sqrt(252)
        vol_thr = vol.rolling(250).quantile(0.75)
        vol_pct = vol.rolling(250).apply(
            lambda w: (w < w.iloc[-1]).mean() if len(w) == 250 else np.nan, raw=False
        )
    else:
        vol = vol_thr = vol_pct = None

    for i in range(start, end):
        # --- 单标的止损 (T-1收盘判断, T日开盘执行) ---
        if stop_loss > 0 and holdings and i >= 1:
            for sym, shares, buy_px in [h for h in holdings]:
                if prices[sym].iloc[i - 1] <= buy_px * (1 - stop_loss):
                    sp = trade_price(sym, i, "sell")
                    cash += shares * sp * (1 - COMMISSION_RATE)
                    holdings.remove((sym, shares, buy_px))
                    stop_hits += 1

        # --- 组合回撤止损 ---
        equity_now = cash + sum(sh * prices[sym].iloc[i] for sym, sh, _ in holdings)
        peak = max(peak, equity_now)
        if dd_stop > 0:
            if not protected and equity_now <= peak * (1 - dd_stop):
                protected = True
            elif protected and equity_now >= peak:
                protected = False
            if protected and holdings:
                sell_all(i)

        need_rebal = i - 1 - lookback >= 0 and (i - 1 - lookback) % rebal == 0
        if need_rebal:
            universe = prices.columns
            if regime and "510300" in prices.columns and i - 1 >= lookback:
                idx_mom = prices["510300"].iloc[i - 1] / prices["510300"].iloc[i - 1 - lookback] - 1
                if idx_mom <= 0:
                    universe = [s for s in DEFENSIVE if s in prices.columns]
            if len(universe) == 0:
                sell_all(i)
                equity[i - start] = cash
                continue

            mom = scores.iloc[i - 1][universe].dropna()
            selected = mom.sort_values(ascending=False).head(top_n).index.tolist()

            # 迟滞: rank01差值版 优先于 分数均值比版
            if rank_hyst > 0 and holdings:
                cur = [s for s, _, _ in holdings if s in mom.index]
                if len(cur) > 0:
                    rank01 = scores.iloc[i - 1][universe].rank(pct=True)
                    cur_r = rank01[cur].mean()
                    cand_r = rank01[selected].mean()
                    if cand_r - cur_r < rank_hyst:
                        selected = cur  # 排名差距不够，保持当前持仓
            elif hyst > 0 and holdings:
                cur = [s for s, _, _ in holdings if s in mom.index]
                if len(cur) > 0:
                    cur_avg = mom[cur].mean()
                    cand_avg = mom[selected].mean()
                    if cand_avg <= cur_avg * (1 + hyst) and cur_avg > 0:
                        selected = cur  # 差距不够，保持当前持仓

            # 每次最多换 max_changes 只 (社区生产级做法, 降换手磨损)
            if max_changes is not None and holdings:
                cur_syms = {s for s, _, _ in holdings}
                keep = [s for s in selected if s in cur_syms]
                new = [s for s in selected if s not in cur_syms]
                if len(new) > max_changes:
                    selected = keep[:top_n - max_changes] + new[:max_changes]

            sell_all(i)

            position_scale = 1.0
            if gate_tiered and vol is not None and i >= 1:
                pct = vol_pct.iloc[i - 1] if not np.isnan(vol_pct.iloc[i - 1]) else 0.0
                if pct >= 0.40:
                    position_scale = 0.10
                elif pct >= 0.30:
                    position_scale = 0.40
                elif pct >= 0.25:
                    position_scale = 0.70
            elif vol is not None and vol_thr is not None and i >= 1:
                if not np.isnan(vol.iloc[i - 1]) and not np.isnan(vol_thr.iloc[i - 1]) \
                        and vol.iloc[i - 1] > vol_thr.iloc[i - 1]:
                    position_scale = 0.3  # 高波动 → 只动用30%资金

            new_hold = []
            per = cash * position_scale / top_n
            for sym in selected:
                buy_px = trade_price(sym, i, "buy")
                shares = int(per / buy_px / 100) * 100
                if shares >= 100:
                    cash -= shares * buy_px * (1 + COMMISSION_RATE)
                    new_hold.append((sym, shares, buy_px))
            holdings = new_hold
            trades += 1

        equity[i - start] = cash + sum(sh * prices[sym].iloc[i] for sym, sh, _ in holdings)

    s = pd.Series(equity, index=prices.index[start:end])
    return s, trades


def metrics(equity: pd.Series) -> dict:
    if len(equity) < 20:
        return {"ret": float("nan"), "sharpe": float("nan"), "maxdd": float("nan")}
    ret = equity.pct_change().dropna()
    total = equity.iloc[-1] / equity.iloc[0] - 1
    sharpe = ret.mean() / ret.std() * np.sqrt(252) if ret.std() > 0 else 0
    maxdd = (equity / equity.cummax() - 1).min()
    return {"ret": total, "sharpe": sharpe, "maxdd": maxdd}


def daily_signal(prices: pd.DataFrame, lookback: int = 20, factor: str = "composite",
                 weights: tuple[float, float] = (0.3, 0.7), top_n: int = 2) -> tuple:
    """今日信号(共享函数): 复合因子排名, 返回 (排名Series, top_n标的列表)。
    signal_report 与 paper_trading 必须都调用它, 从结构上消除信号漂移。
    """
    scores = calc_factor(prices, lookback, factor, weights)
    ranking = scores.iloc[-1].dropna().sort_values(ascending=False)
    return ranking, ranking.head(top_n).index.tolist()


def main() -> None:
    prices = load_prices()
    print(f"标的池: " + ", ".join(f"{s}({NAMES.get(s, s)})" for s in SYMBOLS))
    print(f"对齐后区间: {prices.index[0].date()} ~ {prices.index[-1].date()}  ({len(prices)}日)\n")

    n = len(prices)
    t1, t2 = int(n * TRAIN_RATIO), int(n * (TRAIN_RATIO + VALID_RATIO))

    bench = (prices / prices.iloc[0]).mean(axis=1)  # 等权买入持有基准

    rows = []
    for lookback, top_n, rebal in product([10, 20, 40, 60], [1, 2], [5, 10, 20]):
        eq_train, _ = run_rotation(prices.iloc[:t1], lookback, top_n, rebal)
        eq_valid, _ = run_rotation(prices.iloc[t1:t2], lookback, top_n, rebal)
        rows.append({
            "lookback": lookback, "top_n": top_n, "rebal": rebal,
            "train_sharpe": metrics(eq_train)["sharpe"],
            "valid_sharpe": metrics(eq_valid)["sharpe"],
        })

    result = pd.DataFrame(rows).dropna()
    best_train = result.loc[result["train_sharpe"].idxmax()]
    best_valid = result.loc[result["valid_sharpe"].idxmax()]

    for label, best, seg in [
        ("训练段最优", best_train, prices.iloc[:t1]),
        ("验证段最优", best_valid, prices.iloc[t1:t2]),
    ]:
        for seg_name, part in [("训练", prices.iloc[:t1]), ("验证", prices.iloc[t1:t2]), ("测试", prices.iloc[t2:])]:
            eq, trades = run_rotation(part, int(best["lookback"]), int(best["top_n"]), int(best["rebal"]))
            m = metrics(eq)
            bench_part = (part / part.iloc[0]).mean(axis=1)
            bench_ret = bench_part.iloc[-1] - 1
            print(f"{label} (lb={best['lookback']}, n={best['top_n']}, rb={best['rebal']}) {seg_name}段: "
                  f"收益 {m['ret']:.2%}  夏普 {m['sharpe']:.2f}  回撤 {m['maxdd']:.2%}  "
                  f"调仓{int(trades)}次 | 等权持有 {bench_ret:.2%}")

    corr = result["train_sharpe"].corr(result["valid_sharpe"])
    print(f"\n训练/验证夏普相关性 r = {corr:.2f}")

    print("\n===== 迟滞过滤对比 (20日动量/持2只/10日调仓, 测试段) =====")
    for hyst in [0.0, 0.15, 0.30]:
        eq, trades = run_rotation(prices.iloc[t2:], 20, 2, 10, hyst=hyst)
        m = metrics(eq)
        print(f"hyst={hyst:.0%}: 收益 {m['ret']:.2%}  夏普 {m['sharpe']:.2f}  回撤 {m['maxdd']:.2%}  调仓{int(trades)}次")
    bench_part = (prices.iloc[t2:] / prices.iloc[t2:].iloc[0]).mean(axis=1)
    print(f"基准(等权持有): {bench_part.iloc[-1]-1:.2%}")

    print("\n===== 波动率门控对比 (20日动量/持2只/10日调仓/迟滞15%, 测试段) =====")
    for gate in [False, True]:
        eq, trades = run_rotation(prices, 20, 2, 10, hyst=0.15, gate=gate, start=t2)
        m = metrics(eq)
        label = "门控开" if gate else "门控关"
        print(f"{label}: 收益 {m['ret']:.2%}  夏普 {m['sharpe']:.2f}  回撤 {m['maxdd']:.2%}  调仓{int(trades)}次")

    print("\n===== 默认参数(20日动量/持有2只/5日调仓) 测试段对比 =====")
    eq, trades = run_rotation(prices.iloc[t2:], 20, 2, 5)
    m = metrics(eq)
    print(f"策略:  收益 {m['ret']:.2%}  夏普 {m['sharpe']:.2f}  回撤 {m['maxdd']:.2%}  调仓{int(trades)}次")
    print(f"基准:  等权买入持有 {bench_part.iloc[-1]-1:.2%}")


if __name__ == "__main__":
    main()
