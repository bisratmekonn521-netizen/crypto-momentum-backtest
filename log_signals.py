from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import strategies as s


STRATEGY_MAP = {
    "blend_06_07": [s.Strategy06Donchian20(), s.Strategy07VolumeBreakout()],
    "07_only": [s.Strategy07VolumeBreakout()],
    "06_only": [s.Strategy06Donchian20()],
    "blend_03_07": [s.Strategy03MultiHorizon(), s.Strategy07VolumeBreakout()],
    "blend_02_06_07": [
        s.Strategy02VolTargetTSMOM(),
        s.Strategy06Donchian20(),
        s.Strategy07VolumeBreakout(),
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="data/binance_panel_730d_6sym.csv")
    ap.add_argument("--strategy", choices=sorted(STRATEGY_MAP.keys()), default="blend_06_07")
    ap.add_argument("--latest-out", default="signals_latest.csv")
    ap.add_argument("--history-out", default="signals_history.csv")
    ap.add_argument("--equity", type=float, default=None)
    args = ap.parse_args()

    panel_path = Path(args.panel)
    if not panel_path.exists():
        raise FileNotFoundError(f"Panel not found: {panel_path}")

    panel = pd.read_csv(panel_path)
    panel["date"] = pd.to_datetime(panel["date"])
    btc_df = panel[panel["symbol"] == "BTCUSDT"].set_index("date").sort_index()
    syms = sorted(str(x) for x in panel["symbol"].unique())
    n_sym = max(len(syms), 1)
    sts = STRATEGY_MAP[args.strategy]

    rows = []
    for sym in syms:
        sub = panel[panel["symbol"] == sym].set_index("date").sort_index()
        raw_w = (sum(st.generate_weights(sub, btc_df=btc_df) for st in sts) / len(sts)).reindex(sub.index).fillna(0.0)
        port_w = (raw_w / n_sym).clip(-1.0, 1.0)
        prev_w = float(port_w.iloc[-2]) if len(port_w) >= 2 else 0.0
        cur_w = float(port_w.iloc[-1])
        delta_w = cur_w - prev_w

        if prev_w <= 0 and cur_w > 0:
            action = "ENTER_LONG"
        elif prev_w >= 0 and cur_w < 0:
            action = "ENTER_SHORT"
        elif prev_w != 0 and cur_w == 0:
            action = "EXIT"
        elif abs(delta_w) > 1e-6:
            action = "REBALANCE"
        else:
            action = "HOLD"

        row = {
            "signal_date": str(sub.index[-1].date()),
            "strategy": args.strategy,
            "symbol": sym,
            "close": float(sub["close"].iloc[-1]),
            "sleeve_weight": round(float(raw_w.iloc[-1]), 4),
            "prev_port_weight": round(prev_w, 4),
            "target_port_weight": round(cur_w, 4),
            "delta_weight": round(delta_w, 4),
            "action": action,
        }
        if args.equity is not None:
            row["target_notional"] = round(cur_w * args.equity, 2)
            row["delta_notional"] = round(delta_w * args.equity, 2)
        rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(args.latest_out, index=False)

    hist_p = Path(args.history_out)
    if hist_p.exists():
        hist = pd.concat([pd.read_csv(hist_p), out], ignore_index=True)
        hist = hist.drop_duplicates(subset=["signal_date", "strategy", "symbol"], keep="last")
    else:
        hist = out
    hist.to_csv(hist_p, index=False)

    print(out.to_string(index=False))
    print(f"Saved {args.latest_out} and {args.history_out} ({args.strategy})")


if __name__ == "__main__":
    main()