"""Command line entry point.

    python -m equity_research --csv data/sample/sample_company.csv --name "Sample Co" --out reports/sample
    python -m equity_research --ticker RELIANCE.NS --out reports/reliance   # needs yfinance
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .data import fetch_yfinance, load_csv
from .dcf import assumptions_from_history, sensitivity, value
from .ratios import compute_ratios
from .report import build_report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Ratio analysis and DCF valuation")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", help="CSV with a 'year' column and the required financial columns")
    src.add_argument("--ticker", help="Yahoo Finance ticker (needs: pip install yfinance)")
    p.add_argument("--name", default=None, help="Company name for the report title")
    p.add_argument("--out", default="reports/output", help="Output directory")
    p.add_argument("--wacc", type=float, default=None, help="Override WACC, e.g. 0.11")
    p.add_argument("--terminal-growth", type=float, default=0.05)
    p.add_argument("--beta", type=float, default=1.0)
    args = p.parse_args(argv)

    df = load_csv(args.csv) if args.csv else fetch_yfinance(args.ticker)
    name = args.name or args.ticker or Path(args.csv).stem
    ratios = compute_ratios(df)
    a = assumptions_from_history(df, terminal_growth=args.terminal_growth, beta=args.beta, wacc=args.wacc)
    result = value(a)

    step_w, step_g = 0.01, 0.005
    waccs = [round(a.wacc + k * step_w, 4) for k in (-2, -1, 0, 1, 2)]
    growths = [round(a.terminal_growth + k * step_g, 4) for k in (-2, -1, 0, 1, 2)]
    grid = sensitivity(a, waccs, growths)

    note = build_report(name, df, ratios, a, result, grid, args.out)
    price = float(df["price"].iloc[-1])
    print(f"{name}: DCF value/share {result.value_per_share:,.2f} vs price {price:,.2f} "
          f"({result.value_per_share / price - 1:+.1%})")
    print(f"Report written to {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
