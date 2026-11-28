"""Trend and momentum strategy modules."""
from __future__ import annotations
from strategies.base import BaseStrategy, StrategyParams
from strategies.s01_tsmom import Strategy01TSMOM
from strategies.s02_vol_target_tsmom import Strategy02VolTargetTSMOM
from strategies.s03_multi_horizon import Strategy03MultiHorizon
from strategies.s04_ma_crossover import Strategy04MACrossover
from strategies.s05_donchian_55 import Strategy05Donchian55
from strategies.s06_donchian_20 import Strategy06Donchian20
from strategies.s07_volume_breakout import Strategy07VolumeBreakout
from strategies.s08_vol_squeeze import Strategy08VolSqueeze
from strategies.s09_btc_regime import Strategy09BTCRegime
from strategies.s10_dual_momentum import Strategy10DualMomentum

__all__ = [
    'BaseStrategy',
    'StrategyParams',
    'Strategy01TSMOM',
    'Strategy02VolTargetTSMOM',
    'Strategy03MultiHorizon',
    'Strategy04MACrossover',
    'Strategy05Donchian55',
    'Strategy06Donchian20',
    'Strategy07VolumeBreakout',
    'Strategy08VolSqueeze',
    'Strategy09BTCRegime',
    'Strategy10DualMomentum',
]
