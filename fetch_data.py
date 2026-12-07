"""拉取港股/A股ETF历史日线数据，保存为 CSV。

代码位数自动识别市场:
  5位 = 港股 (如 00700, 03033)  -> 新浪接口
  6位 = A股ETF/股票 (如 513180) -> 东财接口

用法: python fetch_data.py 00700 3000
      python fetch_data.py 513180 3000   # A股恒生科技ETF
"""
import sys
import time

import akshare as ak
import pandas as pd

DATA_DIR = "data"
SYMBOL = sys.argv[1] if len(sys.argv) > 1 else "513180"
DAYS = int(sys.argv[2]) if len(sys.argv) > 2 else 3000


def fetch_hk(symbol: str) -> pd.DataFrame:
    df = ak.stock_hk_daily(symbol=symbol, adjust="qfq")
    if df is None or df.empty:
        raise SystemExit(f"未获取到港股 {symbol} 的数据")
    df = df.rename(
        columns={
            "date": "日期",
            "open": "开盘",
            "high": "最高",
            "low": "最低",
            "close": "收盘",
            "volume": "成交量",
        }
    )
    return df


def fetch_cn(symbol: str) -> pd.DataFrame:
    """统一使用新浪源(与增量更新/回测保持一致, 避免多源复权口径不一致)。"""
    prefix = "sh" if symbol.startswith("5") else "sz"
    df = ak.fund_etf_hist_sina(symbol=f"{prefix}{symbol}")
    if df is None or df.empty:
        raise SystemExit(f"未获取到A股 {symbol} 的数据")
    df = df.rename(
        columns={
            "date": "日期",
            "open": "开盘",
            "high": "最高",
            "low": "最低",
            "close": "收盘",
            "volume": "成交量",
        }
    )
    return df


def main() -> None:
    import os

    os.makedirs(DATA_DIR, exist_ok=True)

    df = fetch_hk(SYMBOL) if len(SYMBOL) == 5 else fetch_cn(SYMBOL)

    df["日期"] = pd.to_datetime(df["日期"])
    df = df.set_index("日期").sort_index().tail(DAYS)
    path = os.path.join(DATA_DIR, f"{SYMBOL}.csv")
    df.to_csv(path, encoding="utf-8-sig")
    print(f"已保存 {len(df)} 条日线数据 -> {path}")
    print(f"区间: {df.index[0].date()} ~ {df.index[-1].date()}")
    print(df.tail(3).to_string())


if __name__ == "__main__":
    main()
    time.sleep(1)
