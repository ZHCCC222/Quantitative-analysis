"""滚动窗口验证 (Walk-Forward): 检验策略在不同市场环境下的稳定性。

做法: 以 WINDOW 天为训练段, 紧接 STEP 天为测试段, 每次滑动 STEP 天,
得到多个互不重叠的测试段, 覆盖牛/熊/震荡不同环境。
参数固定为当前配置(20日动量/2只/10日调仓/迟滞15%), 统计每段 vs 等权基准。

用法: python walk_forward.py
"""
import sys

import numpy as np
import pandas as pd

from rotation import load_prices, load_opens, run_rotation, metrics

WINDOW = 500   # 每个训练段长度(交易日, 约2年)
STEP = 126     # 每个测试段长度(约半年)
LOOKBACK, TOP_N, REBAL, HYST, GATE, REGIME = 20, 2, 10, 0.15, False, False


def main() -> None:
    px = load_prices(symbols=SYMBOLS)
    opens = load_opens(symbols=SYMBOLS)
    n = len(px)
    print(f"数据: {px.index[0].date()} ~ {px.index[-1].date()}  ({n}日, {len(px.columns)}只ETF)")

    for exec_mode in ["close", "open"]:
        rows = []
        start = WINDOW
        while start + STEP <= n:
            test = px.iloc[start:start + STEP]
            # 传完整序列+start/end索引: 调仓日历与全局对齐(与回测/模拟盘一致), 且只算本段
            eq, trades = run_rotation(px, LOOKBACK, TOP_N, REBAL, hyst=HYST, gate=GATE,
                                      start=start, end=start + STEP, regime=REGIME,
                                      opens=(opens if exec_mode == "open" else None))
            m = metrics(eq)
            bench = (test / test.iloc[0]).mean(axis=1)
            bench_ret = bench.iloc[-1] - 1
            win = m["ret"] > bench_ret
            rows.append({
                "测试段": f"{test.index[0].date()}~{test.index[-1].date()}",
                "策略收益": m["ret"], "策略夏普": m["sharpe"], "策略回撤": m["maxdd"],
                "基准收益": bench_ret, "跑赢": "WIN" if win else "LOSS",
            })
            start += STEP

        df = pd.DataFrame(rows)
        label = f"{exec_mode}成交"
        print(f"\n===== {label} (20日动量/{TOP_N}只/{REBAL}日/迟滞{HYST:.0%}) =====")
        for _, r in df.iterrows():
            print(f"{r['测试段']}: 策略 {r['策略收益']:+.1%}(夏普{r['策略夏普']:.2f},回撤{r['策略回撤']:.1%}) | "
                  f"基准 {r['基准收益']:+.1%} | {r['跑赢']}")
        wins = (df["跑赢"] == "WIN").sum()
        print(f"跑赢基准: {wins}/{len(df)} 段 ({wins/len(df):.0%}) | "
              f"策略平均 {df['策略收益'].mean():+.1%} vs 基准 {df['基准收益'].mean():+.1%} | "
              f"平均夏普 {df['策略夏普'].mean():.2f} | 平均回撤 {df['策略回撤'].mean():.1%}")


if __name__ == "__main__":
    import rotation
    SYMBOLS = rotation.SYMBOLS
    main()
