"""9. BTC-Regime Filtered Alt Momentum: 40d alt return sign gated by BTC > EMA(200) and BTC 40d return > 0; exit on regime flip or 2.5 ATR stop."""
from __future__ import annotations
import numpy as np
import pandas as pd
from engine.indicators import ema
from strategies.base import BaseStrategy, StrategyParams

class Strategy09BTCRegime(BaseStrategy):
    name = '09_btc_regime_alt_mom_40d'
    def __init__(self, mom_lookback: int = 40, btc_ema_span: int = 200, btc_mom_lookback: int = 40, atr_mult: float = 2.5, params: StrategyParams | None = None) -> None:
        super().__init__(params)
        self.mom_lookback, self.btc_ema_span, self.btc_mom_lookback, self.atr_mult = mom_lookback, btc_ema_span, btc_mom_lookback, atr_mult
    def generate_weights(self, df: pd.DataFrame, btc_df: pd.DataFrame | None = None) -> pd.Series:
        c = df['close']
        alt_ret = c.pct_change(self.mom_lookback)
        alt_sig = pd.Series(np.where(alt_ret > 0, 1, np.where(alt_ret < 0, -1, 0)), index=df.index)
        ref = btc_df if btc_df is not None else df
        bc = ref['close'].reindex(df.index).ffill()
        b_ema = ema(bc, self.btc_ema_span)
        b_ret = bc.pct_change(self.btc_mom_lookback)
        bull_reg = (bc > b_ema) & (b_ret > 0)
        bear_reg = (bc < b_ema) & (b_ret < 0)
        gated = pd.Series(np.where(bull_reg & (alt_sig > 0), 1, np.where(bear_reg & (alt_sig < 0), -1, 0)), index=df.index)
        return self.apply_atr_stop(gated, df['high'], df['low'], c, atr_mult=self.atr_mult, trailing=False)
