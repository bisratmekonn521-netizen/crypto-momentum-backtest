"""2. Volatility-Targeted TSMOM: 60d return direction sized inversely to 20d realized vol; 3 ATR trailing stop."""

from __future__ import annotations

import numpy as np
import pandas as pd
from engine.indicators import realized_vol
from strategies.base import BaseStrategy, StrategyParams


class Strategy02VolTargetTSMOM(BaseStrategy):
    name = "02_vol_target_tsmom_60d"

    def __init__(
        self,
        mom_lookback: int = 60,
        vol_lookback: int = 20,
        target_vol: float = 0.25,
        atr_mult: float = 3.0,
        params: StrategyParams | None = None,
    ) -> None:
        super().__init__(params)
        self.mom_lookback = mom_lookback
        self.vol_lookback = vol_lookback
        self.target_vol = target_vol
        self.atr_mult = atr_mult

    def generate_weights(
        self,
        df: pd.DataFrame,
        btc_df: pd.DataFrame | None = None,
    ) -> pd.Series:
        ret_60 = df["close"].pct_change(self.mom_lookback)
        raw_sig = pd.Series(
            np.where(ret_60 > 0, 1, np.where(ret_60 < 0, -1, 0)),
            index=df.index,
        )
        rv20 = realized_vol(df["close"], lookback=self.vol_lookback).replace(0.0, np.nan)
        scale = (self.target_vol / rv20).clip(lower=0.0, upper=self.params.max_weight)
        return self.apply_atr_stop(
            raw_sig,
            df["high"],
            df["low"],
            df["close"],
            atr_mult=self.atr_mult,
            trailing=True,
            weight_scale=scale,
        )
