"""Unit tests for indicator confluence (no live market data required)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from elliot_wave.confluence import compute_confluence
from elliot_wave.data import collect_snapshots
from elliot_wave.indicators import ema, ichimoku, rsi, trix, tsi


def _synthetic_ohlcv(n: int = 260, *, trend: str = "down") -> pd.DataFrame:
    idx = pd.date_range("2020-01-01", periods=n, freq="W")
    t = np.arange(n, dtype=float)
    if trend == "down":
        close = 200 - 0.15 * t + np.sin(t / 8) * 2
    else:
        close = 50 + 0.1 * t
    close = np.maximum(close, 1.0)
    high = close + 1.5
    low = close - 1.5
    volume = np.full(n, 1_000_000.0)
    if trend == "down":
        volume[-15:] = 1_000_000.0
    return pd.DataFrame(
        {"Open": close, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=idx,
    )


def test_indicator_primitives_finite():
    df = _synthetic_ohlcv(100)
    close = df["Close"]
    assert rsi(close).iloc[-1] == pytest.approx(rsi(close).iloc[-1])
    assert not np.isnan(ema(close, 20).iloc[-1])
    assert not np.isnan(tsi(close).iloc[-1])
    assert not np.isnan(trix(close, 16).iloc[-1])
    t, k, sa, sb, _ = ichimoku(df["High"], df["Low"], close)
    assert len(t) == len(df)


def test_compute_confluence_down_trend_bearish_filters():
    df = _synthetic_ohlcv(260, trend="down")
    conf = compute_confluence(df, wave_bias="Bearish sequence (lower low forming)")
    assert conf is not None
    assert conf.rsi14 is not None
    assert conf.ema200 is not None
    assert conf.price_above_ema200 is False
    assert conf.ichimoku_cloud in ("below", "inside", "above")
    assert conf.trix_3 is not None and conf.trix_16 is not None
    assert conf.trix_stack in ("collapse", "recovery_hook", "negative", "positive", "mixed")
    assert conf.ad_vs_price in (
        "bullish_divergence",
        "bearish_divergence",
        "aligned_down",
        "aligned_up",
        "flat",
    )
    assert conf.ew_reversal_gate in ("open", "blocked")
    assert len(conf.bullets) >= 4
    d = conf.to_dict()
    assert d["rsi_zone"] == conf.rsi_zone


@pytest.mark.integration
def test_nvda_weekly_confluence_live():
    """Live path for NVDA weekly — matches Head-of-Staff / dashboard ticker flow."""
    from elliot_wave import confluence_for_ticker

    conf = confluence_for_ticker("NVDA", interval="1wk", period="5y")
    assert conf is not None
    assert conf.rsi14 is not None
    assert conf.tenkan is not None
    assert conf.kijun is not None


def test_collect_snapshots_attaches_confluence(monkeypatch):
    """collect_snapshots wires confluence without calling yfinance in unit test."""

    def fake_analyze(*_args, **_kwargs):
        from elliot_wave.data import TimeframeSnapshot
        from elliot_wave.confluence import compute_confluence

        df = _synthetic_ohlcv(260)
        conf = compute_confluence(df)
        return TimeframeSnapshot(
            key="weekly",
            label="Weekly (position)",
            interval="1wk",
            period="max",
            rows=len(df),
            start="2020-01-01",
            end="2024-12-01",
            as_of_berlin="2024-12-01T00:00:00+01:00",
            last_close=100.0,
            last_high=101.0,
            last_low=99.0,
            rsi14=40.0,
            macd=None,
            macd_signal=None,
            macd_hist=None,
            trix15=None,
            volume=1_000_000,
            vol_vs_20ma=None,
            swings_recent=[],
            swings_all_count=0,
            swings=[],
            confluence=conf,
        )

    import elliot_wave.data as data_mod

    monkeypatch.setattr(data_mod, "analyze_interval", fake_analyze)
    snaps = collect_snapshots("TEST")
    assert "weekly" in snaps
    assert snaps["weekly"].confluence is not None
    assert snaps["weekly"].confluence.rsi14 is not None