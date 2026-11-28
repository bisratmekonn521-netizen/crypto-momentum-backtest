"""Base class and shared stop/position-sizing utilities for daily momentum strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd

from engine.indicators import atr


@dataclass
class StrategyParams:
    atr_period: int = 14
    max_weight: float = 1.0


class BaseStrategy(ABC):
    name: str = "base"

    def __init__(self, params: StrategyParams | None = None) -> None:
        self.params = params or StrategyParams()

    @abstractmethod
    def generate_weights(
        self,
        df: pd.DataFrame,
        btc_df: pd.DataFrame | None = None,
    ) -> pd.Series:
        """Return target position weight in [-max_weight, +max_weight] indexed by date."""

    def apply_atr_stop(
        self,
        raw_signal: pd.Series,
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        atr_mult: float,
        trailing: bool = False,
        weight_scale: pd.Series | None = None,
    ) -> pd.Series:
        atr_s = atr(high, low, close, period=self.params.atr_period)
        scale = weight_scale.reindex(close.index).fillna(1.0) if weight_scale is not None else pd.Series(1.0, index=close.index)

        out = np.zeros(len(close), dtype=float)
        pos = 0
        stop_level = np.nan

        for i in range(len(close)):
            sig = int(raw_signal.iloc[i]) if not np.isnan(raw_signal.iloc[i]) else 0
            c = float(close.iloc[i])
            curr_atr = float(atr_s.iloc[i]) if not np.isnan(atr_s.iloc[i]) else np.nan
            w_mag = min(abs(float(scale.iloc[i])), self.params.max_weight)

            if pos == 1 and not np.isnan(stop_level):
                if c <= stop_level:
                    pos = 0
                    stop_level = np.nan
                elif trailing and not np.isnan(curr_atr):
                    stop_level = max(stop_level, c - atr_mult * curr_atr)
            elif pos == -1 and not np.isnan(stop_level):
                if c >= stop_level:
                    pos = 0
                    stop_level = np.nan
                elif trailing and not np.isnan(curr_atr):
                    stop_level = min(stop_level, c + atr_mult * curr_atr)

            if sig == 0:
                pos = 0
                stop_level = np.nan
            elif sig != pos:
                pos = sig
                stop_level = (
                    (c - atr_mult * curr_atr)
                    if (pos == 1 and not np.isnan(curr_atr))
                    else (c + atr_mult * curr_atr)
                    if (pos == -1 and not np.isnan(curr_atr))
                    else np.nan
                )

            out[i] = pos * w_mag

        return pd.Series(out, index=close.index)
