from __future__ import annotations

import argparse
import os
import ccxt
import pandas as pd


def build_exchange(exchange_id: str = "okx", timeout_ms: int = 30000) -> ccxt.Exchange:
    proxy_url = (
        os.getenv("BINANCE_PROXY")
        or os.getenv("HTTPS_PROXY")
        or os.getenv("HTTP_PROXY")
        or os.getenv("SOCKS_PROXY")
    )
    config: dict = {
        "enableRateLimit": True,
        "timeout": timeout_ms,
        "options": {"defaultType": "swap"},
    }
    if proxy_url:
        if proxy_url.startswith("socks"):
            config["socksProxy"] = proxy_url
        else:
            config["proxies"] = {"http": proxy_url, "https": proxy_url}
            config["httpsProxy"] = proxy_url

    exchange_cls = getattr(ccxt, exchange_id)
    return exchange_cls(config)


def fetch_symbol_since(
    ex: ccxt.Exchange,
    raw_sym: str,
    since_ms: int,
    timeframe: str = "1d",
) -> pd.DataFrame:
    sym_clean = raw_sym.replace("/", "").split(":")[0]
    ohlcv = ex.fetch_ohlcv(raw_sym, timeframe=timeframe, since=since_ms, limit=1500)
    if not ohlcv:
        return pd.DataFrame(
            columns=["date", "symbol", "open", "high", "low", "close", "volume", "daily_funding_sum"]
        )

    df = pd.DataFrame(ohlcv, columns=["ts", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["ts"], unit="ms", utc=True).dt.tz_localize(None).dt.normalize()
    df["symbol"] = sym_clean

    fmap: dict = {}
    try:
        fr = ex.fetch_funding_rate_history(raw_sym, since=since_ms, limit=1000)
        if fr:
            fdf = pd.DataFrame(fr)
            if "timestamp" in fdf.columns and "fundingRate" in fdf.columns:
                fdf["date"] = (
                    pd.to_datetime(fdf["timestamp"], unit="ms", utc=True)
                    .dt.tz_localize(None)
                    .dt.normalize()
                )
                fmap = fdf.groupby("date")["fundingRate"].sum().to_dict()
    except Exception as exc:
        print(f"[warn] Funding rate fetch skipped for {raw_sym}: {exc}")

    df["daily_funding_sum"] = df["date"].map(fmap).fillna(0.0)
    return df[
        ["date", "symbol", "open", "high", "low", "close", "volume", "daily_funding_sum"]
    ].drop_duplicates(subset=["date"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exchange", default="okx", help="ccxt exchange id (e.g., okx, bybit, binanceusdm)")
    ap.add_argument("--panel", default="data/binance_panel_730d_6sym.csv")
    ap.add_argument(
        "--symbols",
        default="BTC/USDT:USDT,ETH/USDT:USDT,SOL/USDT:USDT,AVAX/USDT:USDT,LINK/USDT:USDT,BNB/USDT:USDT",
    )
    ap.add_argument("--overlap-days", type=int, default=3)
    ap.add_argument("--timeout-ms", type=int, default=30000)
    args = ap.parse_args()

    old_df = pd.read_csv(args.panel)
    old_df["date"] = pd.to_datetime(old_df["date"])

    ex = build_exchange(exchange_id=args.exchange, timeout_ms=args.timeout_ms)
    try:
        ex.load_markets()
    except Exception as exc:
        print(f"[warn] load_markets() failed: {exc}")

    syms = [x.strip() for x in args.symbols.split(",") if x.strip()]
    new_parts: list[pd.DataFrame] = []
    errors = 0

    for raw_sym in syms:
        sym_clean = raw_sym.replace("/", "").split(":")[0]
        sub_old = old_df[old_df["symbol"] == sym_clean]
        last_dt = (
            sub_old["date"].max()
            if not sub_old.empty
            else (pd.Timestamp.now("UTC").tz_localize(None) - pd.Timedelta(days=30))
        )
        since_ms = int((last_dt - pd.Timedelta(days=args.overlap_days)).timestamp() * 1000)

        try:
            part = fetch_symbol_since(ex, raw_sym, since_ms)
            if not part.empty:
                new_parts.append(part)
        except Exception as exc:
            errors += 1
            print(f"[error] Failed fetching {raw_sym}: {exc}")

    if not new_parts:
        raise RuntimeError(
            f"All {len(syms)} symbol fetches failed on {args.exchange} (errors={errors})."
        )

    upd = (
        pd.concat([old_df, *new_parts], ignore_index=True)
        .sort_values(["symbol", "date"])
        .drop_duplicates(subset=["symbol", "date"], keep="last")
        .reset_index(drop=True)
    )
    upd.to_csv(args.panel, index=False)
    latest_dt = upd["date"].max().date()
    print(
        f"Updated {args.panel} via {args.exchange}: "
        f"{len(upd)} total rows | max_date={latest_dt} | errors={errors}"
    )


if __name__ == "__main__":
    main()
