"""10. Dual Momentum: 60d asset return > 0 AND 60d asset return > 60d BTC return; exit on 20d low or 2.5 ATR stop."""
from __future__ import annotations
import pandas as pd
from strategies.base import BaseStrategy, StrategyParams

class Strategy10DualMomentum(BaseStrategy):
    name = '10_dual_momentum_60d'
    def __init__(self, mom_lookback: int = 60, exit_lookback: int = 20, atr_mult: float = 2.5, params: StrategyParams | None = None) -> None:
        super().__init__(params)
        self.mom_lookback, self.exit_lookback, self.atr_mult = mom_lookback, exit_lookback, atr_mult
    def generate_weights(self, df: pd.DataFrame, btc_df: pd.DataFrame | None = None) -> pd.Series:
        c = df['close']
        asset_ret = c.pct_change(self.mom_lookback)
        ref = btc_df if btc_df is not None else df
        bc = ref['close'].reindex(df.index).ffill()
        btc_ret = bc.pct_change(self.mom_lookback)
        l20 = df['low'].shift(1).rolling(self.exit_lookback, min_periods=self.exit_lookback).min()
        sig, st = [0] * len(df), 0
        for i in range(len(df)):
            ci = float(c.iloc[i])
            if st == 1 and not pd.isna(l20.iloc[i]) and ci < float(l20.iloc[i]): st = 0
            ar = float(asset_ret.iloc[i]) if not pd.isna(asset_ret.iloc[i]) else float('nan')
            br = float(btc_ret.iloc[i]) if not pd.isna(btc_ret.iloc[i]) else float('nan')
            if not pd.isna(ar) and not pd.isna(br) and ar > 0.0 and ar > br: st = 1
            sig[i] = st
        return self.apply_atr_stop(pd.Series(sig, index=df.index), df['high'], df['low'], c, atr_mult=self.atr_mult, trailing=False)
