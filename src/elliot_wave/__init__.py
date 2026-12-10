"""Elliott Wave technical analysis CLI and indicator confluence hooks."""

from elliot_wave.confluence import (
    IndicatorConfluence,
    compute_confluence,
    confluence_for_ticker,
)
from elliot_wave.data import TimeframeSnapshot, collect_snapshots, analyze_interval
from elliot_wave.report import build_report, infer_bias_heuristic

__version__ = "0.1.0"

__all__ = [
    "IndicatorConfluence",
    "TimeframeSnapshot",
    "analyze_interval",
    "build_report",
    "collect_snapshots",
    "compute_confluence",
    "confluence_for_ticker",
    "infer_bias_heuristic",
]