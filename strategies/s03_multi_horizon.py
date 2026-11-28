"""3. Multi-Horizon Momentum: Majority vote of 20d, 60d, and 120d return signs ^(>=2 agree^)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from strategies.base import BaseStrategy, StrategyParams


class Strategy03MultiHorizon(BaseStrategy):
    name = "03_multi_horizon_20_60_120"

    def __init__(
        self,
        windows: tuple[int, int, int] = (20, 60, 120),
        params: StrategyParams | None = None,
    ) -> None:
        super().__init__(params)
        self.windows = windows

    def generate_weights(
        self,
        df: pd.DataFrame,
        btc_df: pd.DataFrame | None = None,
    ) -> pd.Series:
        votes = []
        for w in self.windows:
            r = df["close"].pct_change(w)
            votes.append(
                pd.Series(
                    np.where(r > 0, 1, np.where(r < 0, -1, 0)),
                    index=df.index,
                )
            )
        vote_sum = sum(votes)
        sig = np.where(
            vote_sum >= 2,
            self.params.max_weight,
            np.where(vote_sum <= -2, -self.params.max_weight, 0.0),
        )
        return pd.Series(sig, index=df.index)
