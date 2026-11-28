"""4. Moving-Average Trend Following: EMA^(20^) vs EMA^(100^) crossover + 3 ATR protective stop."""

from __future__ import annotations

import numpy as np
import pandas as pd
from engine.indicators import ema
from strategies.base import BaseStrategy, StrategyParams


class Strategy04MACrossover(BaseStrategy):
    name = "04_ema_20_100_cross"

    def __init__(
        self,
        fast_span: int = 20,
        slow_span: int = 100,
        atr_mult: float = 3.0,
        params: StrategyParams | None = None,
    ) -> None:
        super().__init__(params)
        self.fast_span = fast_span
        self.slow_span = slow_span
        self.atr_mult = atr_mult

    def generate_weights(
        self,
        df: pd.DataFrame,
        btc_df: pd.DataFrame | None = None,
    ) -> pd.Series:
        fast = ema(df["close"], self.fast_span)
        slow = ema(df["close"], self.slow_span)
        diff = fast - slow
        prev_diff = diff.shift(1)

        sig = np.zeros(len(df), dtype=int)
        long_cross = (prev_diff <= 0) & (diff > 0)
        short_cross = (prev_diff >= 0) & (diff < 0)

        curr = 0
        for i in range(len(df)):
            if bool(long_cross.iloc[i]):
                curr = 1
            elif bool(short_cross.iloc[i]):
                curr = -1
            sig[i] = curr

        return self.apply_atr_stop(
            pd.Series(sig, index=df.index),
            df["high"],
            df["low"],
            df["close"],
            atr_mult=self.atr_mult,
            trailing=False,
        )
