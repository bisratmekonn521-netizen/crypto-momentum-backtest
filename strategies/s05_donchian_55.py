"""5. 55-Day Donchian Breakout: Close ^> prior 55d high / ^< prior 55d low; exit on 20d channel or 3 ATR trailing stop."""

from __future__ import annotations

import pandas as pd
from strategies.base import BaseStrategy, StrategyParams


class Strategy05Donchian55(BaseStrategy):
    name = "05_donchian_55_exit_20"

    def __init__(
        self,
        entry_lookback: int = 55,
        exit_lookback: int = 20,
        atr_mult: float = 3.0,
        params: StrategyParams | None = None,
    ) -> None:
        super().__init__(params)
        self.entry_lookback = entry_lookback
        self.exit_lookback = exit_lookback
        self.atr_mult = atr_mult

    def generate_weights(
        self,
        df: pd.DataFrame,
        btc_df: pd.DataFrame | None = None,
    ) -> pd.Series:
        c = df["close"]
        high_55 = df["high"].shift(1).rolling(self.entry_lookback, min_periods=self.entry_lookback).max()
        low_55 = df["low"].shift(1).rolling(self.entry_lookback, min_periods=self.entry_lookback).min()

        exit_low_20 = df["low"].shift(1).rolling(self.exit_lookback, min_periods=self.exit_lookback).min()
        exit_high_20 = df["high"].shift(1).rolling(self.exit_lookback, min_periods=self.exit_lookback).max()

        sig = [0] * len(df)
        state = 0
        for i in range(len(df)):
            ci = float(c.iloc[i])
            if state == 1 and not pd.isna(exit_low_20.iloc[i]) and ci < float(exit_low_20.iloc[i]):
                state = 0
            elif state == -1 and not pd.isna(exit_high_20.iloc[i]) and ci > float(exit_high_20.iloc[i]):
                state = 0

            if not pd.isna(high_55.iloc[i]) and ci > float(high_55.iloc[i]):
                state = 1
            elif not pd.isna(low_55.iloc[i]) and ci < float(low_55.iloc[i]):
                state = -1

            sig[i] = state

        return self.apply_atr_stop(
            pd.Series(sig, index=df.index),
            df["high"],
            df["low"],
            c,
            atr_mult=self.atr_mult,
            trailing=True,
        )
