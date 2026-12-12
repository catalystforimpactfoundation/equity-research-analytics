"""Loading and validating company financials.

Two sources:

* ``load_csv``: offline, works anywhere. Used for the bundled sample.
* ``fetch_yfinance``: optional live data (``pip install yfinance``). It needs
  network access and Yahoo's field names can change, so check the output
  with ``validate`` before relying on it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "revenue", "cogs", "depreciation", "ebit", "interest_expense",
    "pretax_income", "tax_expense", "net_income",
    "cash", "receivables", "inventory", "current_assets", "current_liabilities",
    "total_assets", "total_debt", "total_equity",
    "operating_cash_flow", "capex",
    "shares_outstanding", "price",
]


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Check schema and completeness. Returns a year-sorted copy."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    out = df[REQUIRED_COLUMNS].apply(pd.to_numeric, errors="raise").sort_index()
    nulls = out.columns[out.isna().any()].tolist()
    if nulls:
        raise ValueError(f"Columns contain missing values: {nulls}")
    if out.index.has_duplicates:
        raise ValueError("Duplicate fiscal years in index")
    if (out["capex"] < 0).any():
        raise ValueError("capex must be entered as a positive number")
    return out


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load a CSV with a ``year`` column plus REQUIRED_COLUMNS."""
    df = pd.read_csv(path, index_col="year")
    df.index = df.index.astype(int)
    return validate(df)


def fetch_yfinance(ticker: str) -> pd.DataFrame:
    """Build the standard frame from Yahoo Finance annual statements.

    Yahoo typically returns about four fiscal years. Prices are the last close on
    or before each fiscal year end.
    """
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Live data needs yfinance: pip install yfinance") from exc

    t = yf.Ticker(ticker)
    income, balance, cashflow = t.income_stmt, t.balance_sheet, t.cashflow
    closes = t.history(period="max")["Close"]

    def pick(frame: pd.DataFrame, col, *names: str) -> float:
        for name in names:
            if name in frame.index and col in frame.columns:
                v = frame.at[name, col]
                if pd.notna(v):
                    return float(v)
        return float("nan")

    rows: dict[int, dict[str, float]] = {}
    for col in income.columns:
        stamp = pd.Timestamp(col)
        if closes.index.tz is not None:
            stamp = stamp.tz_localize(closes.index.tz)
        prior = closes[closes.index <= stamp]
        capex = pick(cashflow, col, "Capital Expenditure")
        rows[stamp.year] = {
            "revenue": pick(income, col, "Total Revenue"),
            "cogs": pick(income, col, "Cost Of Revenue"),
            "depreciation": pick(cashflow, col, "Depreciation And Amortization", "Depreciation Amortization Depletion")
            if not np.isnan(pick(cashflow, col, "Depreciation And Amortization", "Depreciation Amortization Depletion"))
            else pick(income, col, "Reconciled Depreciation"),
            "ebit": pick(income, col, "EBIT", "Operating Income"),
            "interest_expense": pick(income, col, "Interest Expense"),
            "pretax_income": pick(income, col, "Pretax Income"),
            "tax_expense": pick(income, col, "Tax Provision"),
            "net_income": pick(income, col, "Net Income"),
            "cash": pick(balance, col, "Cash And Cash Equivalents"),
            "receivables": pick(balance, col, "Accounts Receivable", "Receivables"),
            "inventory": pick(balance, col, "Inventory"),
            "current_assets": pick(balance, col, "Current Assets"),
            "current_liabilities": pick(balance, col, "Current Liabilities"),
            "total_assets": pick(balance, col, "Total Assets"),
            "total_debt": pick(balance, col, "Total Debt"),
            "total_equity": pick(balance, col, "Stockholders Equity", "Common Stock Equity"),
            "operating_cash_flow": pick(cashflow, col, "Operating Cash Flow"),
            "capex": abs(capex) if not np.isnan(capex) else float("nan"),
            "shares_outstanding": pick(balance, col, "Ordinary Shares Number", "Share Issued"),
            "price": float(prior.iloc[-1]) if len(prior) else float("nan"),
        }
    df = pd.DataFrame.from_dict(rows, orient="index")
    df.index.name = "year"
    return validate(df)
