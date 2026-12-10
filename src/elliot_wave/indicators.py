"""Technical indicators: RSI, MACD, TRIX, Ichimoku, TSI, EMA, A/D line."""

from __future__ import annotations

import numpy as np
import pandas as pd


def ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential moving average, α = 2/(period+1)."""
    return series.ewm(span=period, adjust=False).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def macd(
    series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast = ema(series, fast)
    ema_slow = ema(series, slow)
    line = ema_fast - ema_slow
    sig = line.ewm(span=signal, adjust=False).mean()
    hist = line - sig
    return line, sig, hist


def trix(series: pd.Series, period: int = 15) -> pd.Series:
    ema1 = ema(series, period)
    ema2 = ema(ema1, period)
    ema3 = ema(ema2, period)
    return ema3.pct_change() * 10000


def tsi(
    series: pd.Series, long_period: int = 25, short_period: int = 13
) -> pd.Series:
    """True Strength Index (double-smoothed momentum / double-smoothed abs momentum)."""
    pc = series.diff()
    smoothed_pc = pc.ewm(span=long_period, adjust=False).mean()
    smoothed_pc = smoothed_pc.ewm(span=short_period, adjust=False).mean()
    smoothed_abs = pc.abs().ewm(span=long_period, adjust=False).mean()
    smoothed_abs = smoothed_abs.ewm(span=short_period, adjust=False).mean()
    return 100 * smoothed_pc / smoothed_abs.replace(0, np.nan)


def ichimoku(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    tenkan_period: int = 9,
    kijun_period: int = 26,
    senkou_b_period: int = 52,
    displacement: int = 26,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    Ichimoku components. Senkou spans are shifted +displacement (cloud at bar t).
    Chikou is close shifted -displacement (for plotting only).
    """
    tenkan = (high.rolling(tenkan_period).max() + low.rolling(tenkan_period).min()) / 2
    kijun = (high.rolling(kijun_period).max() + low.rolling(kijun_period).min()) / 2
    senkou_a = ((tenkan + kijun) / 2).shift(displacement)
    senkou_b = (
        (high.rolling(senkou_b_period).max() + low.rolling(senkou_b_period).min()) / 2
    ).shift(displacement)
    chikou = close.shift(-displacement)
    return tenkan, kijun, senkou_a, senkou_b, chikou


def accumulation_distribution(
    high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series
) -> pd.Series:
    hl = high - low
    clv = pd.Series(
        np.where(hl != 0, ((close - low) - (high - close)) / hl, 0.0),
        index=close.index,
        dtype=float,
    )
    return (clv * volume).cumsum()