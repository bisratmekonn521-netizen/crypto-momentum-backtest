"""1. Time-Series Momentum: 90d return sign, weekly rebalance, exit on sign flip or 3 ATR protective stop."""

from __future__ import annotations

import numpy as np
import pandas as pd
from strategies.base import BaseStrategy, StrategyParams


class Strategy01TSMOM(BaseStrategy):
    name = "01_tsmom_90d_weekly"

    def __init__(
        self,
        lookback: int = 90,
        rebalance_weekday: int = 0,
        atr_mult: float = 3.0,
        params: StrategyParams | None = None,
    ) -> None:
        super().__init__(params)
        self.lookback = lookback
        self.rebalance_weekday = rebalance_weekday
        self.atr_mult = atr_mult

    def generate_weights(
        self,
        df: pd.DataFrame,
        btc_df: pd.DataFrame | None = None,
    ) -> pd.Series:
        ret_90 = df["close"].pct_change(self.lookback)
        sign_sig = pd.Series(
            np.where(ret_90 > 0, 1, np.where(ret_90 < 0, -1, 0)),
            index=df.index,
        )
        is_rebal = pd.Series(df.index.dayofweek == self.rebalance_weekday, index=df.index)
        held_sig = sign_sig.where(is_rebal).ffill().fillna(0).astype(int)
        active_sig = pd.Series(
            np.where((held_sig != 0) & (sign_sig != held_sig), 0, held_sig),
            index=df.index,
        )
        return self.apply_atr_stop(
            active_sig,
            df["high"],
            df["low"],
            df["close"],
            atr_mult=self.atr_mult,
            trailing=False,
        )
