from __future__ import annotations

import argparse
import ccxt
import pandas as pd


def fetch_symbol_since(ex, raw_sym: str, since_ms: int, timeframe: str = "1d") -> pd.DataFrame:
    sym_clean = raw_sym.replace("/", "").split(":")[0]
    ohlcv = ex.fetch_ohlcv(raw_sym, timeframe=timeframe, since=since_ms, limit=1500)
    if not ohlcv:
        return pd.DataFrame(
            columns=["date", "symbol", "open", "high", "low", "close", "volume", "daily_funding_sum"]
        )
    df = pd.DataFrame(ohlcv, columns=["ts", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["ts"], unit="ms", utc=True).dt.tz_localize(None).dt.normalize()
    df["symbol"] = sym_clean
    fmap = {}
    try:
        fr = ex.fetch_funding_rate_history(raw_sym, since=since_ms, limit=1000)
        if fr:
            fdf = pd.DataFrame(fr)
            if "timestamp" in fdf.columns and "fundingRate" in fdf.columns:
                fdf["date"] = pd.to_datetime(fdf["timestamp"], unit="ms", utc=True).dt.tz_localize(None).dt.normalize()
                fmap = fdf.groupby("date")["fundingRate"].sum().to_dict()
    except Exception:
        pass
    df["daily_funding_sum"] = df["date"].map(fmap).fillna(0.0)
    return df[["date", "symbol", "open", "high", "low", "close", "volume", "daily_funding_sum"]].drop_duplicates(
        subset=["date"]
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="data/binance_panel_730d_6sym.csv")
    ap.add_argument(
        "--symbols",
        default="BTC/USDT:USDT,ETH/USDT:USDT,SOL/USDT:USDT,AVAX/USDT:USDT,LINK/USDT:USDT,BNB/USDT:USDT",
    )
    ap.add_argument("--overlap-days", type=int, default=3)
    args = ap.parse_args()

    old_df = pd.read_csv(args.panel)
    old_df["date"] = pd.to_datetime(old_df["date"])

    ex = ccxt.binanceusdm({"enableRateLimit": True})
    syms = [x.strip() for x in args.symbols.split(",") if x.strip()]
    new_parts = []
    for raw_sym in syms:
        sym_clean = raw_sym.replace("/", "").split(":")[0]
        sub_old = old_df[old_df["symbol"] == sym_clean]
        last_dt = (
            sub_old["date"].max()
            if not sub_old.empty
            else (pd.Timestamp.now("UTC").tz_localize(None) - pd.Timedelta(days=30))
        )
        since_ms = int((last_dt - pd.Timedelta(days=args.overlap_days)).timestamp() * 1000)
        new_parts.append(fetch_symbol_since(ex, raw_sym, since_ms))

    upd = pd.concat([old_df, *new_parts], ignore_index=True)
    upd = upd.sort_values(["symbol", "date"]).drop_duplicates(subset=["symbol", "date"], keep="last").reset_index(drop=True)
    upd.to_csv(args.panel, index=False)
    latest_dt = upd["date"].max().date()
    print(f"Updated {args.panel}: {len(upd)} total rows | max_date={latest_dt}")


if __name__ == "__main__":
    main()

