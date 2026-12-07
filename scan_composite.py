"""复合因子对比: 单动量 vs composite(权重敏感性) + 复合版窗口邻域。

用法: python scan_composite.py --pool=510300,...
"""
import sys

from rotation import load_prices, load_opens, run_rotation, metrics

WINDOW = 500
STEP = 126
TOP_N, REBAL, HYST, GATE, REGIME = 2, 10, 0.15, False, False


def wf_stats(px, opens, n, factor, weights=(0.5, 0.5), lookback=20):
    rows = []
    start = WINDOW
    while start + STEP <= n:
        test = px.iloc[start:start + STEP]
        eq, _ = run_rotation(px, lookback, TOP_N, REBAL, hyst=HYST, gate=GATE,
                             start=start, end=start + STEP, regime=REGIME,
                             opens=opens, factor=factor, weights=weights)
        m = metrics(eq)
        bench = (test / test.iloc[0]).mean(axis=1)
        rows.append({"ret": m["ret"], "sharpe": m["sharpe"], "maxdd": m["maxdd"],
                     "bench": bench.iloc[-1] - 1})
        start += STEP
    df = pd.DataFrame(rows)
    wins = (df["ret"] > df["bench"]).sum()
    return df, wins


def main() -> None:
    pool = [a.split("=")[1] for a in sys.argv if a.startswith("--pool")]
    symbols = pool[0].split(",") if pool else None
    px = load_prices(symbols=symbols)
    opens = load_opens(symbols=symbols)
    n = len(px)
    print(f"数据: {px.index[0].date()} ~ {px.index[-1].date()}  ({n}日, {len(px.columns)}只ETF)")

    print("\n=== 权重敏感性 (20日窗口, 复合=动量w1+效率w2) ===")
    df_m, wins_m = wf_stats(px, opens, n, "momentum")
    print(f"单动量: 胜率 {wins_m}/{len(df_m)} | 平均收益 {df_m['ret'].mean():+.1%} | "
          f"夏普 {df_m['sharpe'].mean():.2f} | 回撤 {df_m['maxdd'].mean():.1%}")
    for w1, w2 in [(0.3, 0.7), (0.5, 0.5), (0.7, 0.3)]:
        df, wins = wf_stats(px, opens, n, "composite", weights=(w1, w2))
        print(f"复合{w1:.0%}/{w2:.0%}: 胜率 {wins}/{len(df)} | 平均收益 {df['ret'].mean():+.1%} | "
              f"夏普 {df['sharpe'].mean():.2f} | 回撤 {df['maxdd'].mean():.1%}")

    print("\n=== 复合30%/70%窗口邻域 {15,20,25} ===")
    selected_weights = (0.3, 0.7)
    for lb in [15, 20, 25]:
        df, wins = wf_stats(px, opens, n, "composite", weights=selected_weights, lookback=lb)
        print(f"复合{lb}日: 胜率 {wins}/{len(df)} | 平均收益 {df['ret'].mean():+.1%} | "
              f"夏普 {df['sharpe'].mean():.2f} | 回撤 {df['maxdd'].mean():.1%}")


if __name__ == "__main__":
    import pandas as pd  # noqa: F401
    main()
