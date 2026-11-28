"""7. Volume-Confirmed Breakout: 20d high/low break with volume > 1.5x 20d SMA; exit on close < EMA(20) or 2.5 ATR stop."""
from __future__ import annotations
import pandas as pd
from engine.indicators import ema
from strategies.base import BaseStrategy, StrategyParams

class Strategy07VolumeBreakout(BaseStrategy):
    name = '07_vol_confirmed_breakout_20d'
    def __init__(self, break_lookback: int = 20, vol_mult: float = 1.5, exit_ema_span: int = 20, atr_mult: float = 2.5, params: StrategyParams | None = None) -> None:
        super().__init__(params)
        self.break_lookback, self.vol_mult, self.exit_ema_span, self.atr_mult = break_lookback, vol_mult, exit_ema_span, atr_mult
    def generate_weights(self, df: pd.DataFrame, btc_df: pd.DataFrame | None = None) -> pd.Series:
        c = df['close']
        vc = 'quote_volume' if 'quote_volume' in df.columns else 'volume'
        vol_ok = df[vc] > (self.vol_mult * df[vc].rolling(self.break_lookback, min_periods=self.break_lookback).mean())
        h20 = df['high'].shift(1).rolling(self.break_lookback, min_periods=self.break_lookback).max()
        l20 = df['low'].shift(1).rolling(self.break_lookback, min_periods=self.break_lookback).min()
        ee = ema(c, self.exit_ema_span)
        sig, st = [0] * len(df), 0
        for i in range(len(df)):
            ci = float(c.iloc[i])
            ei = float(ee.iloc[i]) if not pd.isna(ee.iloc[i]) else float('nan')
            if st == 1 and not pd.isna(ei) and ci < ei: st = 0
            elif st == -1 and not pd.isna(ei) and ci > ei: st = 0
            if bool(vol_ok.iloc[i]):
                if not pd.isna(h20.iloc[i]) and ci > float(h20.iloc[i]): st = 1
                elif not pd.isna(l20.iloc[i]) and ci < float(l20.iloc[i]): st = -1
            sig[i] = st
        return self.apply_atr_stop(pd.Series(sig, index=df.index), df['high'], df['low'], c, atr_mult=self.atr_mult, trailing=False)
