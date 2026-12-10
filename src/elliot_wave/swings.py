"""Swing high/low detection and merge."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

import pandas as pd

SwingType = Literal["H", "L"]
SwingPoint = tuple[pd.Timestamp, float, SwingType]


def swing_points(df: pd.DataFrame, left: int, right: int) -> tuple[list[tuple], list[tuple]]:
    """Local extrema on High/Low columns."""
    highs: list[tuple] = []
    lows: list[tuple] = []
    h = df["High"].values
    l = df["Low"].values
    idx = df.index
    n = len(df)
    for i in range(left, n - right):
        window_h = h[i - left : i + right + 1]
        window_l = l[i - left : i + right + 1]
        if h[i] == window_h.max():
            highs.append((idx[i], float(h[i])))
        if l[i] == window_l.min():
            lows.append((idx[i], float(l[i])))
    return highs, lows


def merge_swings(highs: list[tuple], lows: list[tuple]) -> list[SwingPoint]:
    """Alternate H-L-H-L timeline, keeping more extreme when same type repeats."""
    points: list[SwingPoint] = [(d, p, "H") for d, p in highs] + [(d, p, "L") for d, p in lows]
    points.sort(key=lambda x: x[0])
    if not points:
        return []
    merged: list[SwingPoint] = [points[0]]
    for d, p, t in points[1:]:
        if merged[-1][2] == t:
            if t == "H" and p >= merged[-1][1]:
                merged[-1] = (d, p, t)
            elif t == "L" and p <= merged[-1][1]:
                merged[-1] = (d, p, t)
        else:
            merged.append((d, p, t))
    return merged


def infer_bias_heuristic(swings: list[SwingPoint] | list[tuple]) -> str:
    if len(swings) < 4:
        return "Insufficient swing structure — manual count required"
    last_four = swings[-4:]
    types = [t for _, _, t in last_four]
    prices = [p for _, p, _ in last_four]
    if types[-1] == "H" and prices[-1] > prices[-3]:
        return "Bullish sequence (higher high forming)"
    if types[-1] == "L" and prices[-1] < prices[-3]:
        return "Bearish sequence (lower low forming)"
    return "Mixed / corrective — confirm with macro timeframe"


def swings_to_records(swings: list[SwingPoint], tail: int | None = None) -> list[dict]:
    subset = swings[-tail:] if tail else swings
    out = []
    for d, p, t in subset:
        date_val: datetime | pd.Timestamp = d
        if hasattr(date_val, "date"):
            date_str = str(date_val.date())
        else:
            date_str = str(d)
        out.append({"date": date_str, "price": round(p, 2), "type": t})
    return out