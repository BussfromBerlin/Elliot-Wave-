"""Indicator confluence layer for Elliott Wave context (EOD / dashboard hooks)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from elliot_wave.indicators import (
    accumulation_distribution,
    ema,
    ichimoku,
    rsi,
    trix,
    tsi,
)

DIVERGENCE_LOOKBACK = 10


@dataclass
class IndicatorConfluence:
    """Latest-bar technical confluence snapshot (JSON-serializable via to_dict)."""

    ema200: float | None
    price_above_ema200: bool | None
    tenkan: float | None
    kijun: float | None
    tk_cross_bullish: bool | None
    ichimoku_cloud: str  # above | below | inside | unknown
    rsi14: float | None
    rsi_zone: str  # oversold | approaching_oversold | neutral | approaching_overbought | overbought
    tsi: float | None
    tsi_bullish: bool | None
    trix_3: float | None
    trix_5: float | None
    trix_16: float | None
    trix_stack: str  # collapse | recovery_hook | negative | positive | mixed
    ad_vs_price: str  # bullish_divergence | bearish_divergence | aligned_down | aligned_up | flat
    ew_reversal_gate: str  # open | blocked — no reversal call until RSI stabilizes / TRIX hooks
    bullets: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _cloud_position(
    close: float, senkou_a: float, senkou_b: float
) -> str:
    if np.isnan(senkou_a) or np.isnan(senkou_b):
        return "unknown"
    top = max(senkou_a, senkou_b)
    bottom = min(senkou_a, senkou_b)
    if close > top:
        return "above"
    if close < bottom:
        return "below"
    return "inside"


def _rsi_zone(value: float) -> str:
    if value < 30:
        return "oversold"
    if value < 35:
        return "approaching_oversold"
    if value > 70:
        return "overbought"
    if value > 65:
        return "approaching_overbought"
    return "neutral"


def _trix_stack(
    t3: float | None, t5: float | None, t16: float | None, trix16_series: pd.Series
) -> str:
    if t3 is None or t5 is None or t16 is None:
        return "mixed"
    if t3 < 0 and t5 < 0 and t16 < 0:
        if len(trix16_series) >= 2 and not np.isnan(trix16_series.iloc[-2]):
            if t16 > trix16_series.iloc[-2] and t16 < 0:
                return "recovery_hook"
        if t16 < -100 or abs(t16) > max(abs(t3), abs(t5)) * 2:
            return "collapse"
        return "negative"
    if t3 > 0 and t5 > 0 and t16 > 0:
        return "positive"
    return "mixed"


def _ad_price_relationship(
    close: pd.Series, ad: pd.Series, lookback: int = DIVERGENCE_LOOKBACK
) -> str:
    if len(close) < lookback + 1:
        return "flat"
    c0, c1 = float(close.iloc[-1]), float(close.iloc[-1 - lookback])
    a0, a1 = float(ad.iloc[-1]), float(ad.iloc[-1 - lookback])
    price_pct = (c0 - c1) / c1 if c1 else 0.0
    ad_pct = (a0 - a1) / abs(a1) if a1 else 0.0
    price_down = price_pct < -0.02
    price_up = price_pct > 0.02
    ad_flat = abs(ad_pct) < 0.005
    ad_up = ad_pct > 0.005
    ad_down = ad_pct < -0.005
    if price_down and (ad_flat or ad_up):
        return "bullish_divergence"
    if price_up and (ad_flat or ad_down):
        return "bearish_divergence"
    if price_down and ad_down:
        return "aligned_down"
    if price_up and ad_up:
        return "aligned_up"
    return "flat"


def _reversal_gate(rsi_zone: str, trix_stack: str, rsi14: float | None) -> str:
    """Block discretionary reversal calls until momentum stabilizes (per NVDA brief)."""
    rsi_stabilized = rsi_zone in ("neutral", "approaching_overbought", "overbought") or (
        rsi14 is not None and rsi14 >= 35
    )
    trix_recovering = trix_stack in ("recovery_hook", "positive")
    if rsi_stabilized and trix_recovering:
        return "open"
    return "blocked"


def _build_bullets(conf: IndicatorConfluence, wave_bias: str | None) -> list[str]:
    bullets: list[str] = []

    if conf.price_above_ema200 is not None:
        trend = "above" if conf.price_above_ema200 else "below"
        bullets.append(
            f"Trend filter: price {trend} EMA 200"
            f"{f' ({conf.ema200:.2f})' if conf.ema200 else ''}."
        )

    if conf.ichimoku_cloud != "unknown":
        cloud_txt = {
            "above": "above Kumo (bullish structure)",
            "below": "below Kumo (bearish structure)",
            "inside": "inside Kumo (transition)",
        }[conf.ichimoku_cloud]
        tk = "TK bullish" if conf.tk_cross_bullish else "TK bearish"
        bullets.append(f"Ichimoku: {cloud_txt}; {tk} (Tenkan/Kijun).")

    mom_parts = []
    if conf.rsi14 is not None:
        mom_parts.append(f"RSI {conf.rsi14} ({conf.rsi_zone.replace('_', ' ')})")
    if conf.tsi is not None:
        mom_parts.append(f"TSI {'+' if conf.tsi_bullish else '−'} ({conf.tsi:.2f})")
    if conf.trix_stack != "mixed":
        mom_parts.append(
            f"TRIX stack {conf.trix_stack}"
            f" (3/5/16: {conf.trix_3}/{conf.trix_5}/{conf.trix_16})"
        )
    if mom_parts:
        bullets.append("Momentum: " + "; ".join(mom_parts) + ".")

    ad_labels = {
        "bullish_divergence": "A/D holding vs falling price (accumulation context)",
        "bearish_divergence": "A/D fading vs rising price (distribution context)",
        "aligned_down": "A/D and price both weakening",
        "aligned_up": "A/D and price both strengthening",
        "flat": "A/D vs price: no strong divergence",
    }
    bullets.append(f"Money flow: {ad_labels.get(conf.ad_vs_price, conf.ad_vs_price)}.")

    if wave_bias:
        bullets.append(f"Elliott structure (heuristic): {wave_bias}.")
    gate = (
        "Reversal confluence gate open — RSI stabilized / TRIX hooking."
        if conf.ew_reversal_gate == "open"
        else "No reversal call yet — wait for RSI stabilization and TRIX recovery hook."
    )
    bullets.append(gate)
    return bullets


def compute_confluence(
    df: pd.DataFrame,
    *,
    wave_bias: str | None = None,
) -> IndicatorConfluence | None:
    """
    Compute confluence from OHLCV DataFrame (columns: Open, High, Low, Close, Volume).

    Used by multi-timeframe snapshots, EOD pipelines, and Stocks dashboard imports.
    """
    if df.empty or len(df) < 30:
        return None
    df = df.dropna(subset=["Close", "High", "Low"])
    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"] if "Volume" in df.columns else pd.Series(0.0, index=df.index)

    ema200_s = ema(close, 200)
    rsi_s = rsi(close)
    tsi_s = tsi(close)
    t3_s = trix(close, 3)
    t5_s = trix(close, 5)
    t16_s = trix(close, 16)
    tenkan, kijun, sa, sb, _chikou = ichimoku(high, low, close)
    ad = accumulation_distribution(high, low, close, volume)

    last_close = float(close.iloc[-1])
    ema200_v = float(ema200_s.iloc[-1]) if not np.isnan(ema200_s.iloc[-1]) else None
    rsi_v = float(rsi_s.iloc[-1]) if not np.isnan(rsi_s.iloc[-1]) else None
    tsi_v = float(tsi_s.iloc[-1]) if not np.isnan(tsi_s.iloc[-1]) else None

    def _last(series: pd.Series) -> float | None:
        v = series.iloc[-1]
        return None if np.isnan(v) else float(v)

    t3, t5, t16 = _last(t3_s), _last(t5_s), _last(t16_s)
    tenkan_v, kijun_v = _last(tenkan), _last(kijun)
    sa_v, sb_v = _last(sa), _last(sb)

    price_above = None if ema200_v is None else last_close > ema200_v
    tk_bull = None
    if tenkan_v is not None and kijun_v is not None:
        tk_bull = tenkan_v > kijun_v

    cloud = "unknown"
    if sa_v is not None and sb_v is not None:
        cloud = _cloud_position(last_close, sa_v, sb_v)

    rsi_z = _rsi_zone(rsi_v) if rsi_v is not None else "neutral"
    trix_st = _trix_stack(t3, t5, t16, t16_s)
    ad_rel = _ad_price_relationship(close, ad)
    gate = _reversal_gate(rsi_z, trix_st, rsi_v)

    conf = IndicatorConfluence(
        ema200=round(ema200_v, 2) if ema200_v is not None else None,
        price_above_ema200=price_above,
        tenkan=round(tenkan_v, 2) if tenkan_v is not None else None,
        kijun=round(kijun_v, 2) if kijun_v is not None else None,
        tk_cross_bullish=tk_bull,
        ichimoku_cloud=cloud,
        rsi14=round(rsi_v, 2) if rsi_v is not None else None,
        rsi_zone=rsi_z,
        tsi=round(tsi_v, 2) if tsi_v is not None else None,
        tsi_bullish=None if tsi_v is None else tsi_v > 0,
        trix_3=round(t3, 2) if t3 is not None else None,
        trix_5=round(t5, 2) if t5 is not None else None,
        trix_16=round(t16, 2) if t16 is not None else None,
        trix_stack=trix_st,
        ad_vs_price=ad_rel,
        ew_reversal_gate=gate,
        bullets=[],
    )
    conf.bullets = _build_bullets(conf, wave_bias)
    return conf


def confluence_for_ticker(
    symbol: str,
    interval: str = "1wk",
    period: str = "max",
    *,
    wave_bias: str | None = None,
) -> IndicatorConfluence | None:
    """Fetch OHLCV via yfinance and return confluence (single-series entry point)."""
    import yfinance as yf

    df = yf.Ticker(symbol).history(period=period, interval=interval, auto_adjust=True)
    if df.empty:
        return None
    return compute_confluence(df, wave_bias=wave_bias)