"""Shared technical and volatility indicators for daily crypto backtesting."""

from __future__ import annotations

import numpy as np
import pandas as pd


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def realized_vol(close: pd.Series, lookback: int = 20, annualization: float = 365.0) -> pd.Series:
    log_ret = np.log(close / close.shift(1))
    return log_ret.rolling(lookback, min_periods=lookback).std(ddof=1) * np.sqrt(annualization)


def bollinger_bandwidth(
    close: pd.Series, window: int = 20, num_std: float = 2.0
) -> pd.Series:
    mid = close.rolling(window, min_periods=window).mean()
    std = close.rolling(window, min_periods=window).std(ddof=1)
    upper = mid + num_std * std
    lower = mid - num_std * std
    return (upper - lower) / mid.replace(0.0, np.nan)


def rolling_percentile_rank(series: pd.Series, window: int = 180) -> pd.Series:
    """Return percentile ^(0..100^) of the current value within its trailing window."""

    def _pct_last(arr: np.ndarray) -> float:
        if np.isnan(arr[-1]):
            return np.nan
        valid = arr[~np.isnan(arr)]
        if len(valid) == 0:
            return np.nan
        return float((valid <= arr[-1]).sum() / len(valid) * 100.0)

    return series.rolling(window, min_periods=min(window, 30)).apply(_pct_last, raw=True)
