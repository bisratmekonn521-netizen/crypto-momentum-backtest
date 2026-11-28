from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import strategies as s
from engine.backtester import BacktestConfig, FuturesBacktester
ALL_STRATEGIES = [s.Strategy01TSMOM, s.Strategy02VolTargetTSMOM, s.Strategy03MultiHorizon, s.Strategy04MACrossover, s.Strategy05Donchian55, s.Strategy06Donchian20, s.Strategy07VolumeBreakout, s.Strategy08VolSqueeze, s.Strategy09BTCRegime, s.Strategy10DualMomentum]
def make_sample_panel(n_days: int = 240):
    idx = pd.date_range("2024-01-01", periods=n_days, freq="D")
    specs = [("BTCUSDT", 0.0025, 1.0), ("ETHUSDT", 0.0035, 1.4), ("SOLUSDT", 0.0045, 2.0)]
    parts, btc_df = [], None
    for sym, drift, vmult in specs:
        phase = np.arange(n_days) * 0.15
        c = pd.Series(100.0 * np.cumprod(1.0 + drift + 0.015 * np.sin(phase)), index=idx)
        v = pd.Series(2500.0 * vmult * (1.0 + 0.6 * (np.arange(n_days) % 25 == 0)), index=idx)
        sub = pd.DataFrame({"date": idx, "symbol": sym, "open": c.shift(1).fillna(100.0), "high": c * 1.015, "low": c * 0.985, "close": c, "volume": v, "daily_funding_sum": 0.0})
        parts.append(sub)
        if sym == "BTCUSDT": btc_df = sub.set_index("date").sort_index()
    return pd.concat(parts, ignore_index=True), btc_df
def fetch_binance_panel(symbols, days=365, timeframe="1d"):
    import ccxt
    ex = ccxt.binanceusdm({"enableRateLimit": True})
    since = int((pd.Timestamp.now('UTC') - pd.Timedelta(days=days)).timestamp() * 1000)
    frames = []
    for raw_sym in symbols:
        sym_clean = raw_sym.replace("/", "").split(":")[0]
        ohlcv = ex.fetch_ohlcv(raw_sym, timeframe=timeframe, since=since, limit=1500)
        if not ohlcv: continue
        df = pd.DataFrame(ohlcv, columns=["ts", "open", "high", "low", "close", "volume"])
        df["date"] = pd.to_datetime(df["ts"], unit="ms", utc=True).dt.tz_localize(None).dt.normalize()
        df["symbol"] = sym_clean
        fmap = {}
        try:
            fr = ex.fetch_funding_rate_history(raw_sym, since=since, limit=1000)
            if fr:
                fdf = pd.DataFrame(fr)
                if "timestamp" in fdf.columns and "fundingRate" in fdf.columns:
                    fdf["date"] = pd.to_datetime(fdf["timestamp"], unit="ms", utc=True).dt.tz_localize(None).dt.normalize()
                    fmap = fdf.groupby("date")["fundingRate"].sum().to_dict()
        except Exception: pass
        df["daily_funding_sum"] = df["date"].map(fmap).fillna(0.0)
        frames.append(df[["date", "symbol", "open", "high", "low", "close", "volume", "daily_funding_sum"]].drop_duplicates(subset=["date"]))
    if not frames: raise RuntimeError("No market data fetched.")
    return pd.concat(frames, ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True)
def save_panel(df, cache_path):
    p = Path(cache_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() == ".parquet":
        try:
            df.to_parquet(p, index=False); return
        except Exception: p = p.with_suffix(".csv")
    df.to_csv(p, index=False)
def load_panel(args):
    if args.fetch:
        syms = [x.strip() for x in args.symbols.split(",") if x.strip()]
        df = fetch_binance_panel(syms, days=args.days)
        if args.cache: save_panel(df, args.cache)
    elif args.data:
        p = Path(args.data)
        df = pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p)
    else: return make_sample_panel()
    df["date"] = pd.to_datetime(df["date"])
    if "daily_funding_sum" not in df.columns: df["daily_funding_sum"] = 0.0
    btc_sub = df[df["symbol"] == "BTCUSDT"].set_index("date").sort_index()
    if btc_sub.empty: btc_sub = df[df["symbol"] == str(df["symbol"].iloc[0])].set_index("date").sort_index()
    return df, btc_sub
def filter_strategies(raw):
    if not raw: return ALL_STRATEGIES
    wanted = {x.strip().zfill(2) for x in raw.split(",") if x.strip()}
    return [c for c in ALL_STRATEGIES if c().name[:2] in wanted] or ALL_STRATEGIES
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["universe", "single"], default="universe")
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--data", default=None)
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--symbols", default="BTC/USDT:USDT,ETH/USDT:USDT,SOL/USDT:USDT")
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--cache", default="data/binance_panel.csv")
    ap.add_argument("--strategies", default=None)
    ap.add_argument("--capital", type=float, default=100000.0)
    ap.add_argument("--max-leverage", type=float, default=3.0)
    ap.add_argument("--maker-bps", type=float, default=2.0)
    ap.add_argument("--taker-bps", type=float, default=5.0)
    ap.add_argument("--slippage-bps", type=float, default=3.0)
    ap.add_argument("--out", default="matrix_results.csv")
    args = ap.parse_args()
    panel, btc_df = load_panel(args)
    bt = FuturesBacktester(BacktestConfig(initial_capital=args.capital, maker_fee_bps=args.maker_bps, taker_fee_bps=args.taker_bps, slippage_bps=args.slippage_bps, max_leverage=args.max_leverage))
    rows = []
    for cls in filter_strategies(args.strategies):
        st = cls()
        if args.mode == "single":
            sub = panel[panel["symbol"] == args.symbol].set_index("date").sort_index()
            res = bt.run_single_asset(sub, st.generate_weights(sub, btc_df=btc_df))
        else:
            wmap = {str(sym): st.generate_weights(panel[panel["symbol"] == sym].set_index("date").sort_index(), btc_df=btc_df) for sym in panel["symbol"].unique()}
            res = bt.run_universe(panel, wmap)
        rows.append({"strategy": st.name, **res.metrics})
    out_df = pd.DataFrame(rows)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 160)
    print(out_df.round(4).to_string(index=False))
    out_df.to_csv(args.out, index=False)
    print("Saved:", args.out)
if __name__ == "__main__": main()
