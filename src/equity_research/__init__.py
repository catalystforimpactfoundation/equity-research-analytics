"""Equity research toolkit: financial ratio analysis and DCF valuation."""

from .dcf import (
    DCFAssumptions,
    DCFResult,
    assumptions_from_history,
    capm_wacc,
    sensitivity,
    value,
)
from .data import REQUIRED_COLUMNS, fetch_yfinance, load_csv, validate
from .ratios import cagr, compute_ratios

__all__ = [
    "DCFAssumptions",
    "DCFResult",
    "REQUIRED_COLUMNS",
    "assumptions_from_history",
    "cagr",
    "capm_wacc",
    "compute_ratios",
    "fetch_yfinance",
    "load_csv",
    "sensitivity",
    "validate",
    "value",
]
__version__ = "0.1.0"
