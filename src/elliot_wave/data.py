"""Market data fetch and per-timeframe analysis snapshots."""

from __future__ import annotations

from dataclasses import dataclass
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

from elliot_wave.confluence import IndicatorConfluence, compute_confluence
from elliot_wave.indicators import macd, rsi, trix
from elliot_wave.swings import infer_bias_heuristic, merge_swings, swing_points, swings_to_records

TZ_BERLIN = ZoneInfo("Europe/Berlin")

TIMEFRAME_CONFIG = {
    "daily": {"interval": "1d", "period": "5y", "swing_left": 5, "swing_right": 5, "label": "Daily (swing)"},
    "daily_tactical": {"interval": "1d", "period": "2y", "swing_left": 3, "swing_right": 3, "label": "Daily (2y tactical)"},
    "weekly": {"interval": "1wk", "period": "max", "swing_left": 3, "swing_right": 3, "label": "Weekly (position)"},
    "longterm": {"interval": "1mo", "period": "max", "swing_left": 2, "swing_right": 2, "label": "Long-term (monthly)"},
}


@dataclass
class TimeframeSnapshot:
    key: str
    label: str
    interval: str
    period: str
    rows: int
    start: str
    end: str
    as_of_berlin: str
    last_close: float
    last_high: float
    last_low: float
    rsi14: float | None
    macd: float | None
    macd_signal: float | None
    macd_hist: float | None
    trix15: float | None
    volume: int
    vol_vs_20ma: float | None
    swings_recent: list[dict]
    swings_all_count: int
    swings: list[tuple]
    confluence: IndicatorConfluence | None = None


def _as_of_berlin(ts) -> str:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return t.tz_convert(TZ_BERLIN).isoformat()


def analyze_interval(
    symbol: str,
    interval: str,
    period: str,
    swing_left: int,
    swing_right: int,
) -> TimeframeSnapshot | None:
    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period, interval=interval, auto_adjust=True)
    if df.empty:
        return None
    df = df.dropna(subset=["Close"])
    close = df["Close"]
    df = df.copy()
    df["RSI14"] = rsi(close)
    mline, msig, mhist = macd(close)
    df["MACD"] = mline
    df["MACD_Signal"] = msig
    df["MACD_Hist"] = mhist
    df["TRIX15"] = trix(close, 15)

    highs, lows = swing_points(df, swing_left, swing_right)
    swings = merge_swings(highs, lows)

    last = df.iloc[-1]
    vol_ma = df["Volume"].rolling(20).mean()
    vol_ratio = None
    if len(vol_ma) and vol_ma.iloc[-1] and not np.isnan(vol_ma.iloc[-1]):
        vol_ratio = float(last["Volume"] / vol_ma.iloc[-1])

    swing_records = swings_to_records(swings, tail=30)

    bias = infer_bias_heuristic(swings)
    confluence = compute_confluence(df, wave_bias=bias)

    return TimeframeSnapshot(
        key="",
        label="",
        interval=interval,
        period=period,
        rows=len(df),
        start=str(df.index[0].date()),
        end=str(df.index[-1].date()),
        as_of_berlin=_as_of_berlin(df.index[-1]),
        last_close=round(float(last["Close"]), 2),
        last_high=round(float(last["High"]), 2),
        last_low=round(float(last["Low"]), 2),
        rsi14=round(float(last["RSI14"]), 2) if not np.isnan(last["RSI14"]) else None,
        macd=round(float(last["MACD"]), 4) if not np.isnan(last["MACD"]) else None,
        macd_signal=round(float(last["MACD_Signal"]), 4) if not np.isnan(last["MACD_Signal"]) else None,
        macd_hist=round(float(last["MACD_Hist"]), 4) if not np.isnan(last["MACD_Hist"]) else None,
        trix15=round(float(last["TRIX15"]), 4) if not np.isnan(last["TRIX15"]) else None,
        volume=int(last["Volume"]),
        vol_vs_20ma=round(vol_ratio, 2) if vol_ratio is not None else None,
        swings_recent=swing_records,
        swings_all_count=len(swings),
        swings=[(d, p, t) for d, p, t in swings],
        confluence=confluence,
    )


def collect_snapshots(symbol: str) -> dict[str, TimeframeSnapshot]:
    result: dict[str, TimeframeSnapshot] = {}
    for key, cfg in TIMEFRAME_CONFIG.items():
        snap = analyze_interval(
            symbol,
            cfg["interval"],
            cfg["period"],
            cfg["swing_left"],
            cfg["swing_right"],
        )
        if snap is None:
            continue
        snap.key = key
        snap.label = cfg["label"]
        result[key] = snap
    return result