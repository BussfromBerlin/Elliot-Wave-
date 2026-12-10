# Elliot-Wave-

Python CLI for multi-timeframe Elliott Wave **structure** analysis: swing detection, RSI/MACD/TRIX, Fibonacci hints, and markdown reports aligned with the Project analyst framework.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Usage

```bash
python -m elliot_wave analyze TICKER [--focus weekly|daily|longterm] [--out path.md]
```

Examples:

```bash
python -m elliot_wave analyze MU --focus weekly --out reports/mu-sample.md
python -m elliot_wave analyze AAPL --focus daily
```

## Layout

| Path | Role |
| --- | --- |
| `src/elliot_wave/cli.py` | CLI entry and `analyze` command |
| `src/elliot_wave/data.py` | yfinance fetch and timeframe snapshots |
| `src/elliot_wave/indicators.py` | EMA, RSI, MACD, TRIX, TSI, Ichimoku, A/D |
| `src/elliot_wave/confluence.py` | EOD/dashboard confluence (EMA200, Ichimoku, TRIX stack, A/D divergence) |
| `src/elliot_wave/swings.py` | Swing high/low detection |
| `src/elliot_wave/report.py` | Markdown report builder |

## Notes

- Reports include executive summary, multi-timeframe table, rule pre-checks, Fibonacci levels from the last swing leg, indicators, and alternative scenarios.
- Formal wave numbering remains analyst judgment; the CLI accelerates data prep and consistency.

## License

MIT (see repository owner).