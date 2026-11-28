"""8. Volatility Squeeze Breakout: BBW in bottom 20% percentile over 120d, then 10d breakout; half size if BBW >= 80th pcti; exit on 2.5 ATR trailing stop."""
from __future__ import annotations
import pandas as pd
from engine.indicators import bollinger_bandwidth, rolling_percentile_rank
from strategies.base import BaseStrategy, StrategyParams

class Strategy08VolSqueeze(BaseStrategy):
    name = '08_vol_squeeze_10d'
    def __init__(self, bb_period: int = 20, bb_std: float = 2.0, pqtl_window: int = 120, squeeze_pctl: float = 20.0, breakout_lookback: int = 10, atr_mult: float = 2.5, params: StrategyParams | None = None) -> None:
        super().__init__(params)
        self.bb_period, self.bb_std, self.pqtl_window = bb_period, bb_std, pqtl_window
        self.squeeze_pctl, self.breakout_lookback, self.atr_mult = squeeze_pctl, breakout_lookback, atr_mult
    def generate_weights(self, df: pd.DataFrame, btc_df: pd.DataFrame | None = None) -> pd.Series:
        c = df['close']
        bbw = bollinger_bandwidth(c, self.bb_period, self.bb_std)
        pctl = rolling_percentile_rank(bbw, self.pqtl_window)
        sq_now = pctl <= self.squeeze_pctl
        h10 = df['high'].shift(1).rolling(self.breakout_lookback, min_periods=self.breakout_lookback).max()
        l10 = df['low'].shift(1).rolling(self.breakout_lookback, min_periods=self.breakout_lookback).min()
        sig, sc, st, sq = [0]*len(df), [0.0]*len(df), 0, False
        for i in range(len(df)):
            if bool(sq_now.iloc[i]): sq = True
            ci = float(c.iloc[i])
            pi = float(pctl.iloc[i]) if not pd.isna(pctl.iloc[i]) else float('nan')
            if st != 0 and not pd.isna(pi) and pi >= 80.0: st, sq = 0, False
            if sq:
                if not pd.isna(h10.iloc[i]) and ci > float(h10.iloc[i]): st, sq = 1, False
                elif not pd.isna(l10.iloc[i]) and ci < float(l10.iloc[i]): st, sq = -1, False
            sig[i] = st
            sc[i] = (0.5 * self.params.max_weight) if (not pd.isna(pi) and pi >= 80.0) else self.params.max_weight
        return self.apply_atr_stop(pd.Series(sig, index=df.index), df['high'], df['low'], c, atr_mult=self.atr_mult, trailing=True, weight_scale=pd.Series(sc, index=df.index))
