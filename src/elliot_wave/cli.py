"""Command-line interface."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from elliot_wave.data import collect_snapshots
from elliot_wave.report import build_report


def cmd_analyze(args: argparse.Namespace) -> int:
    symbol = args.ticker.upper().strip()
    if not symbol:
        print("error: ticker required", file=sys.stderr)
        return 1

    snapshots = collect_snapshots(symbol)
    if not snapshots:
        print(f"error: no market data for {symbol}", file=sys.stderr)
        return 1

    md = build_report(symbol, snapshots, focus=args.focus)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
        print(f"Wrote {out_path}")
    else:
        print(md)

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="elliot_wave",
        description="Elliott Wave technical analysis helpers",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    analyze = sub.add_parser("analyze", help="Run multi-timeframe EW structure report")
    analyze.add_argument("ticker", help="Ticker symbol (e.g. MU, AAPL)")
    analyze.add_argument(
        "--focus",
        choices=("daily", "weekly", "longterm"),
        default="weekly",
        help="Primary analysis focus (default: weekly)",
    )
    analyze.add_argument(
        "--out",
        metavar="path.md",
        help="Write markdown report to file instead of stdout",
    )
    analyze.set_defaults(func=cmd_analyze)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    code = args.func(args)
    raise SystemExit(code)