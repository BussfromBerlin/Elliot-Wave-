"""Markdown report generation aligned with the EW analysis framework."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from elliot_wave.data import TimeframeSnapshot, TZ_BERLIN
from elliot_wave.swings import infer_bias_heuristic


def _fmt_swings(swings: list[dict], n: int = 8) -> str:
    if not swings:
        return "_No swings detected._"
    lines = ["| Date | Type | Price |", "| --- | --- | --- |"]
    for s in swings[-n:]:
        lines.append(f"| {s['date']} | {s['type']} | {s['price']} |")
    return "\n".join(lines)


def _infer_bias(snap: TimeframeSnapshot) -> str:
    return infer_bias_heuristic(snap.swings)


def _fib_levels_from_swings(swings: list[tuple]) -> list[tuple[str, float]]:
    """Simple retracement from last impulse leg (last L→H or H→L)."""
    if len(swings) < 2:
        return []
    a_date, a_price, a_type = swings[-2]
    b_date, b_price, b_type = swings[-1]
    if a_type == b_type:
        return []
    leg = b_price - a_price
    levels = [0.382, 0.5, 0.618, 1.618]
    out = []
    for lvl in levels:
        if leg > 0:
            target = b_price - leg * lvl if b_type == "H" else b_price + leg * lvl
        else:
            target = b_price + abs(leg) * lvl if b_type == "L" else b_price - abs(leg) * lvl
        out.append((f"{lvl * 100:.1f}%", round(target, 2)))
    return out


def _wave_rules_note(snap: TimeframeSnapshot) -> str:
    swings = snap.swings
    if len(swings) < 5:
        return (
            "Not enough labeled swing points for automated rule verification. "
            "Apply cardinal rules manually after assigning wave numbers."
        )
    recent = swings[-5:]
    lows = [p for _, p, t in recent if t == "L"]
    highs = [p for _, p, t in recent if t == "H"]
    notes = []
    if len(lows) >= 2 and lows[-1] < lows[0]:
        notes.append("⚠ Possible Wave 2 > 100% retrace — validate count.")
    if len(highs) >= 3:
        leg_sizes = [abs(highs[i] - lows[i]) for i in range(min(len(highs), len(lows)))]
        if len(leg_sizes) >= 3 and leg_sizes[1] == min(leg_sizes[:3]):
            notes.append("⚠ Middle impulse leg is smallest — Wave 3 rule at risk.")
    if not notes:
        notes.append("Automated pre-check: no obvious cardinal-rule violations in recent swings.")
    inv = lows[-1] if lows else snap.last_low
    notes.append(f"Suggested invalidation reference (recent swing low): **{inv:.2f}**")
    return "\n".join(f"- {n}" for n in notes)


def _indicator_paragraph(snap: TimeframeSnapshot) -> str:
    parts = []
    if snap.rsi14 is not None:
        zone = "overbought" if snap.rsi14 > 70 else "oversold" if snap.rsi14 < 30 else "neutral"
        parts.append(f"RSI(14) **{snap.rsi14}** ({zone}).")
    if snap.macd_hist is not None:
        mom = "positive" if snap.macd_hist > 0 else "negative"
        parts.append(f"MACD histogram **{snap.macd_hist}** ({mom} momentum).")
    if snap.trix15 is not None:
        parts.append(f"TRIX(15) **{snap.trix15}**.")
    if snap.confluence is not None:
        c = snap.confluence
        if c.ema200 is not None:
            parts.append(
                f"EMA200 **{c.ema200}** ({'above' if c.price_above_ema200 else 'below'})."
            )
        parts.append(f"Ichimoku **{c.ichimoku_cloud}** cloud; TSI **{c.tsi}**.")
        parts.append(f"TRIX stack **{c.trix_stack}**; A/D vs price **{c.ad_vs_price}**.")
    if snap.vol_vs_20ma is not None:
        parts.append(f"Volume vs 20-day MA: **{snap.vol_vs_20ma}x**.")
    return " ".join(parts) if parts else "_Indicators unavailable._"


def build_report(
    symbol: str,
    snapshots: dict[str, TimeframeSnapshot],
    focus: str,
) -> str:
    now = datetime.now(TZ_BERLIN)
    focus_labels = {
        "daily": "Swing (daily)",
        "weekly": "Position (weekly)",
        "longterm": "Long-term (monthly / multi-year)",
    }
    focus_label = focus_labels.get(focus, focus)

    primary_keys = {
        "daily": ["daily", "daily_tactical", "weekly", "longterm"],
        "weekly": ["weekly", "daily", "longterm"],
        "longterm": ["longterm", "weekly", "daily"],
    }
    order = primary_keys.get(focus, list(snapshots.keys()))

    primary = None
    for k in order:
        if k in snapshots:
            primary = snapshots[k]
            break
    if primary is None and snapshots:
        primary = next(iter(snapshots.values()))

    close_line = f"**{symbol}** last close **{primary.last_close}**" if primary else f"**{symbol}**"
    bias = _infer_bias(primary) if primary else "N/A"

    lines = [
        f"# Elliott Wave Analysis — {symbol.upper()}",
        "",
        f"_Generated {now.strftime('%Y-%m-%d %H:%M')} Europe/Berlin · Primary focus: {focus_label}_",
        "",
        "## 1. Executive summary",
        "",
        f"{close_line}. Data through **{primary.end}** on the primary series. "
        f"Automated swing read: {bias}. "
        "Assign formal wave labels (1–5 / A–B–C) using the swing tables below; "
        "this tool supplies structure and indicators, not a discretionary final count.",
        "",
        "## 2. Multi-timeframe breakdown",
        "",
        "| Timeframe | Close | RSI | MACD hist | Bias (heuristic) | Swings |",
        "| --- | ---: | ---: | ---: | --- | ---: |",
    ]

    for key in order:
        snap = snapshots.get(key)
        if not snap:
            continue
        lines.append(
            f"| {snap.label} | {snap.last_close} | {snap.rsi14 or '—'} | "
            f"{snap.macd_hist or '—'} | {_infer_bias(snap)[:60]}… | {snap.swings_all_count} |"
        )

    if primary:
        lines.extend(
            [
                "",
                f"### Recent swings — {primary.label}",
                "",
                _fmt_swings(primary.swings_recent, n=12),
                "",
            ]
        )

    lines.extend(
        [
            "## 3. Rule verification and invalidation",
            "",
            _wave_rules_note(primary) if primary else "_No data._",
            "",
            "## 4. Fibonacci price targets (last swing leg)",
            "",
        ]
    )

    fibs = _fib_levels_from_swings(primary.swings) if primary else []
    if fibs:
        lines.extend(["| Ratio | Level |", "| --- | ---: |"])
        for label, price in fibs:
            lines.append(f"| Retrace/extension {label} | {price} |")
    else:
        lines.append("_Insufficient swings for Fibonacci projection._")

    lines.extend(
        [
            "",
            "## 5. Indicators and volume",
            "",
        ]
    )
    for key in order:
        snap = snapshots.get(key)
        if snap:
            lines.append(f"- **{snap.label}:** {_indicator_paragraph(snap)}")

    primary_conf = primary.confluence if primary else None
    if primary_conf and primary_conf.bullets:
        lines.extend(
            [
                "",
                "### EOD indicator confluence (primary timeframe)",
                "",
            ]
        )
        for b in primary_conf.bullets:
            lines.append(f"- {b}")

    lines.extend(
        [
            "",
            "## 6. Alternative count / triggers",
            "",
            "- **Bullish continuation:** Higher high above the most recent swing high with "
            "volume expansion and RSI holding above 50 on the focus timeframe.",
            "- **Bearish alternate:** Break below the invalidation swing low with "
            "MACD histogram accelerating negative — favors corrective A–B–C or larger-degree Wave 2/4.",
            "",
            "---",
            "_Report produced by `elliot_wave` CLI. Validate all counts against "
            "[Elliott Wave cardinal rules](https://github.com/BussfromBerlin/Elliot-Wave-)._",
            "",
        ]
    )

    return "\n".join(lines)