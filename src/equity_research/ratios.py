"""Financial ratio engine.

Input is a DataFrame indexed by fiscal year with the columns listed in
``equity_research.data.REQUIRED_COLUMNS``. Conventions:

* ``capex`` is entered as a positive number (cash spent).
* Balance-sheet ratios use year-end balances (not averages), so every year,
  including the first, has a value.
* ``shares_outstanding`` and ``price`` must be in consistent units with the
  statements (e.g. crore shares and INR per share for statements in INR crore).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DAYS = 365


def _div(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Element-wise division that returns NaN instead of inf for zero denominators."""
    return numerator / denominator.replace(0, np.nan)


def cagr(start: float, end: float, years: float) -> float:
    """Compound annual growth rate. Returns NaN if it is not defined."""
    if years <= 0 or start <= 0 or end <= 0:
        return float("nan")
    return (end / start) ** (1.0 / years) - 1.0


def compute_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Compute profitability, liquidity, leverage, efficiency, cash-flow,
    growth and valuation ratios for every year in ``df``."""
    d = df.sort_index()
    ebitda = d["ebit"] + d["depreciation"]
    fcf = d["operating_cash_flow"] - d["capex"]
    market_cap = d["price"] * d["shares_outstanding"]
    enterprise_value = market_cap + d["total_debt"] - d["cash"]
    eps = _div(d["net_income"], d["shares_outstanding"])

    r = pd.DataFrame(index=d.index)

    # Profitability
    r["gross_margin"] = _div(d["revenue"] - d["cogs"], d["revenue"])
    r["ebitda_margin"] = _div(ebitda, d["revenue"])
    r["ebit_margin"] = _div(d["ebit"], d["revenue"])
    r["net_margin"] = _div(d["net_income"], d["revenue"])
    r["roe"] = _div(d["net_income"], d["total_equity"])
    r["roa"] = _div(d["net_income"], d["total_assets"])
    r["roce"] = _div(d["ebit"], d["total_assets"] - d["current_liabilities"])

    # DuPont decomposition: ROE = net margin x asset turnover x equity multiplier
    r["asset_turnover"] = _div(d["revenue"], d["total_assets"])
    r["equity_multiplier"] = _div(d["total_assets"], d["total_equity"])

    # Liquidity
    r["current_ratio"] = _div(d["current_assets"], d["current_liabilities"])
    r["quick_ratio"] = _div(d["current_assets"] - d["inventory"], d["current_liabilities"])

    # Leverage and coverage
    r["debt_to_equity"] = _div(d["total_debt"], d["total_equity"])
    r["net_debt_to_ebitda"] = _div(d["total_debt"] - d["cash"], ebitda)
    r["interest_coverage"] = _div(d["ebit"], d["interest_expense"])

    # Working-capital efficiency
    r["inventory_days"] = _div(d["inventory"], d["cogs"]) * DAYS
    r["receivable_days"] = _div(d["receivables"], d["revenue"]) * DAYS

    # Cash flow
    r["free_cash_flow"] = fcf
    r["fcf_margin"] = _div(fcf, d["revenue"])
    r["cash_conversion"] = _div(d["operating_cash_flow"], d["net_income"])

    # Growth
    r["revenue_growth"] = d["revenue"].pct_change()
    r["net_income_growth"] = d["net_income"].pct_change()

    # Valuation (at each year's recorded price)
    r["eps"] = eps
    r["market_cap"] = market_cap
    r["enterprise_value"] = enterprise_value
    r["pe"] = _div(d["price"], eps)
    r["pb"] = _div(market_cap, d["total_equity"])
    r["ev_ebitda"] = _div(enterprise_value, ebitda)
    r["fcf_yield"] = _div(fcf, market_cap)
    return r
