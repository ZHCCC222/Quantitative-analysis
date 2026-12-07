"""手动前复权: 修复新浪未复权数据中的拆分/大额除息跳变。

对每只ETF: 找出单日|变动|>25%的跳变日, 将跳变日之前的价格按比例缩放(前复权, 锚定最新价),
成交量反向调整。修正后价格序列连续, 动量/效率比等因子计算不再受假跳变污染。

用法: python fix_adjust.py
"""
import pandas as pd

SYMBOLS = ["510300", "510500", "513100", "513180", "518880", "512890",
           "512880", "159915", "510050", "511010", "512010", "159928"]
PRICE_COLS = ["开盘", "最高", "最低", "收盘"]
JUMP_THRESHOLD = 0.25


def fix_symbol(sym: str) -> int:
    path = f"data/{sym}.csv"
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.columns = [c.strip() for c in df.columns]
    df[PRICE_COLS] = df[PRICE_COLS].astype(float)
    df["成交量"] = df["成交量"].astype(float)
    ret = df["收盘"].pct_change()
    jumps = ret[ret.abs() > JUMP_THRESHOLD]
    if len(jumps) == 0:
        return 0

    price_idx = df.columns.get_indexer(PRICE_COLS)
    vol_idx = df.columns.get_indexer(["成交量"])
    for d in jumps.index:
        prev_date = df.index[df.index < d][-1]
        ratio = df.loc[d, "收盘"] / df.loc[prev_date, "收盘"]
        loc = df.index.get_loc(d)
        df.iloc[:loc, price_idx] = df.iloc[:loc, price_idx] * ratio
        df.iloc[:loc, vol_idx] = df.iloc[:loc, vol_idx] / ratio
        print(f"  {sym} {d.date()} 跳变{ret.loc[d]:+.1%} 复权比例{ratio:.4f} 已修正")

    df.to_csv(path, encoding="utf-8-sig")
    return len(jumps)


def main() -> None:
    total = 0
    for sym in SYMBOLS:
        n = fix_symbol(sym)
        total += n
    print(f"修正完成: {total} 处跳变")


if __name__ == "__main__":
    main()
