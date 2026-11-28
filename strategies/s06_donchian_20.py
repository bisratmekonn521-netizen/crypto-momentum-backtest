"""6. 20-Day Breakout: Close ^> prior 20d high / ^< prior 20d low; exit on opposite 10d channel break."""

from __future__ import annotations

import pandas as pd
from strategies.base import BaseStrategy, StrategyParams


class Strategy06Donchian20(BaseStrategy):
    name = "06_donchian_20_exit_10"

    def __init__(
        self,
        entry_lookback: int = 20,
        exit_lookback: int = 10,
        params: StrategyParams | None = None,
    ) -> None:
        super().__init__(params)
        self.entry_lookback = entry_lookback
        self.exit_lookback = exit_lookback

    def generate_weights(
        self,
        df: pd.DataFrame,
        btc_df: pd.DataFrame | None = None,
    ) -> pd.Series:
        c = df["close"]
        high_20 = df["high"].shift(1).rolling(self.entry_lookback, min_periods=self.entry_lookback).max()
        low_20 = df["low"].shift(1).rolling(self.entry_lookback, min_periods=self.entry_lookback).min()

        exit_low_10 = df["low"].shift(1).rolling(self.exit_lookback, min_periods=self.exit_lookback).min()
        exit_high_10 = df["high"].shift(1).rolling(self.exit_lookback, min_periods=self.exit_lookback).max()

        weights = [0.0] * len(df)
        state = 0
        for i in range(len(df)):
            ci = float(c.iloc[i])
            if state == 1 and not pd.isna(exit_low_10.iloc[i]) and ci < float(exit_low_10.iloc[i]):
                state = 0
            elif state == -1 and not pd.isna(exit_high_10.iloc[i]) and ci > float(exit_high_10.iloc[i]):
                state = 0

            if not pd.isna(high_20.iloc[i]) and ci > float(high_20.iloc[i]):
                state = 1
            elif not pd.isna(low_20.iloc[i]) and ci < float(low_20.iloc[i]):
                state = -1

            weights[i] = float(state) * self.params.max_weight

        return pd.Series(weights, index=df.index)
