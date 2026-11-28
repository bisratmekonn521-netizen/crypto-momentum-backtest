"""Perpetual futures ^& spot backtest engine with fees, slippage, funding, and liquidation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BacktestConfig:
    initial_capital: float = 100_000.0
    maker_fee_bps: float = 2.0
    taker_fee_bps: float = 5.0
    slippage_bps: float = 3.0
    max_leverage: float = 3.0
    maintenance_margin_ratio: float = 0.05
    execution_price: Literal["open", "close"] = "open"
    annualization_days: float = 365.0


@dataclass
class BacktestResult:
    daily_df: pd.DataFrame
    metrics: dict[str, float]


class FuturesBacktester:
    def __init__(self, config: BacktestConfig | None = None) -> None:
        self.config = config or BacktestConfig()

    def run_single_asset(
        self,
        df: pd.DataFrame,
        target_weight: pd.Series,
        use_maker: bool = False,
    ) -> BacktestResult:
        cfg = self.config
        data = df.sort_index().copy()
        w_target = target_weight.reindex(data.index).fillna(0.0).clip(
            -cfg.max_leverage, cfg.max_leverage
        )

        w_active = w_target.shift(1).fillna(0.0)
        w_prev = w_active.shift(1).fillna(0.0)

        turnover = (w_active - w_prev).abs()
        fee_rate = (cfg.maker_fee_bps if use_maker else cfg.taker_fee_bps) / 10_000.0
        slip_rate = cfg.slippage_bps / 10_000.0
        cost_drag = turnover * (fee_rate + slip_rate)

        if cfg.execution_price == "open":
            asset_ret = data["open"].pct_change().fillna(0.0)
        else:
            asset_ret = data["close"].pct_change().fillna(0.0)

        gross_trading_ret = w_active * asset_ret
        funding_drag = -w_active * data["daily_funding_sum"].fillna(0.0)
        net_ret = gross_trading_ret + funding_drag - cost_drag

        equity = np.empty(len(data), dtype=float)
        curr_eq = cfg.initial_capital
        liquidated = np.zeros(len(data), dtype=bool)
        active_w_after_liq = w_active.copy()

        for i in range(len(data)):
            if curr_eq <= 0.0:
                equity[i] = 0.0
                liquidated[i] = True
                active_w_after_liq.iloc[i] = 0.0
                continue

            lev_used = abs(float(w_active.iloc[i]))
            if lev_used > 1.0:
                if float(w_active.iloc[i]) > 0:
                    worst_ret = (float(data["low"].iloc[i]) / float(data["close"].iloc[max(i - 1, 0)])) - 1.0
                else:
                    worst_ret = 1.0 - (float(data["high"].iloc[i]) / float(data["close"].iloc[max(i - 1, 0)]))
                margin_ratio = (1.0 / lev_used) + worst_ret
                if margin_ratio <= cfg.maintenance_margin_ratio:
                    curr_eq = 0.0
                    equity[i] = 0.0
                    liquidated[i] = True
                    active_w_after_liq.iloc[i] = 0.0
                    continue

            curr_eq = max(0.0, curr_eq * (1.0 + float(net_ret.iloc[i])))
            equity[i] = curr_eq

        out = pd.DataFrame(index=data.index)
        out["equity"] = equity
        out["net_return"] = pd.Series(equity, index=data.index).pct_change().fillna(0.0)
        out["gross_return"] = gross_trading_ret
        out["funding_pnl"] = funding_drag
        out["tx_slippage_cost"] = -cost_drag
        out["turnover"] = turnover
        out["position_weight"] = active_w_after_liq
        out["liquidated"] = liquidated

        metrics = self.compute_metrics(out)
        return BacktestResult(daily_df=out, metrics=metrics)

    def run_universe(
        self,
        panel: pd.DataFrame,
        weights_by_symbol: dict[str, pd.Series],
        use_maker: bool = False,
    ) -> BacktestResult:
        n_assets = max(len(weights_by_symbol), 1)
        sym_dfs: dict[str, pd.DataFrame] = {}

        for sym, w in weights_by_symbol.items():
            sub = panel[panel["symbol"] == sym].set_index("date").sort_index()
            if sub.empty:
                continue
            res = self.run_single_asset(sub, w / n_assets, use_maker=use_maker)
            sym_dfs[sym] = res.daily_df

        if not sym_dfs:
            raise ValueError("No valid symbols produced backtest results.")

        all_dates = sorted(set().union(*(df.index for df in sym_dfs.values())))
        idx = pd.DatetimeIndex(all_dates)

        net_ret = sum(df["net_return"].reindex(idx).fillna(0.0) for df in sym_dfs.values())
        funding_pnl = sum(df["funding_pnl"].reindex(idx).fillna(0.0) for df in sym_dfs.values())
        tx_cost = sum(df["tx_slippage_cost"].reindex(idx).fillna(0.0) for df in sym_dfs.values())
        turnover = sum(df["turnover"].reindex(idx).fillna(0.0) for df in sym_dfs.values())

        equity = self.config.initial_capital * (1.0 + net_ret).cumprod()
        out = pd.DataFrame(
            {
                "equity": equity,
                "net_return": equity.pct_change().fillna(0.0),
                "funding_pnl": funding_pnl,
                "tx_slippage_cost": tx_cost,
                "turnover": turnover,
            },
            index=idx,
        )
        return BacktestResult(daily_df=out, metrics=self.compute_metrics(out))

    def compute_metrics(self, df: pd.DataFrame) -> dict[str, float]:
        ann = self.config.annualization_days
        rets = df["net_return"].dropna()
        eq = df["equity"]

        n_days = max(len(rets), 1)
        total_ret = float(eq.iloc[-1] / eq.iloc[0] - 1.0) if len(eq) > 1 and eq.iloc[0] > 0 else 0.0
        cagr = float((1.0 + total_ret) ** (ann / n_days) - 1.0) if (1.0 + total_ret) > 0 else -1.0

        vol = float(rets.std(ddof=1) * np.sqrt(ann))
        sharpe = float((rets.mean() * ann) / vol) if vol > 1e-12 else 0.0

        downside = rets[rets < 0.0]
        down_dev = float(np.sqrt((downside**2).mean()) * np.sqrt(ann)) if len(downside) > 0 else 0.0
        sortino = float((rets.mean() * ann) / down_dev) if down_dev > 1e-12 else 0.0

        running_max = eq.cummax()
        dd = (eq / running_max.replace(0.0, np.nan)) - 1.0
        max_dd = float(dd.min()) if len(dd) > 0 else 0.0
        calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0

        active_rets = rets[rets != 0.0]
        win_rate = float((active_rets > 0.0).mean()) if len(active_rets) > 0 else 0.0
        annual_turnover = float(df["turnover"].mean() * ann) if "turnover" in df.columns else 0.0
        cum_funding_drag = float(df["funding_pnl"].sum()) if "funding_pnl" in df.columns else 0.0

        return {
            "total_return": total_ret,
            "cagr": cagr,
            "sharpe": sharpe,
            "sortino": sortino,
            "max_drawdown": max_dd,
            "calmar": calmar,
            "win_rate": win_rate,
            "annual_turnover": annual_turnover,
            "cum_funding_pnl": cum_funding_drag,
        }
