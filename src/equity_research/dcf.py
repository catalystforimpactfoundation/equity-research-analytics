"""Discounted cash flow (DCF) valuation using free cash flow to the firm (FCFF).

Method
------
1. Project revenue with explicit growth rates.
2. Move the EBIT margin linearly from today's level to a target level.
3. FCFF = EBIT x (1 - tax) + D&A - capex - increase in net working capital.
4. Discount FCFF at WACC (end-of-year convention).
5. Terminal value by Gordon growth: FCFF_N x (1 + g) / (WACC - g).
6. Equity value = enterprise value - net debt; divide by shares for value per share.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DCFAssumptions:
    base_revenue: float
    growth_rates: tuple[float, ...]
    ebit_margin_start: float
    ebit_margin_target: float
    tax_rate: float
    da_pct_revenue: float
    capex_pct_revenue: float
    nwc_pct_revenue: float
    wacc: float
    terminal_growth: float
    net_debt: float
    shares_outstanding: float

    def __post_init__(self) -> None:
        if len(self.growth_rates) == 0:
            raise ValueError("growth_rates must contain at least one year")
        if self.wacc <= self.terminal_growth:
            raise ValueError(
                f"WACC ({self.wacc:.2%}) must be greater than terminal growth "
                f"({self.terminal_growth:.2%}) or the terminal value is undefined"
            )
        if self.shares_outstanding <= 0:
            raise ValueError("shares_outstanding must be positive")
        if not 0 <= self.tax_rate < 1:
            raise ValueError("tax_rate must be between 0 and 1")


@dataclass(frozen=True)
class DCFResult:
    projection: pd.DataFrame
    pv_fcff: float
    terminal_value: float
    pv_terminal_value: float
    enterprise_value: float
    equity_value: float
    value_per_share: float

    @property
    def terminal_share(self) -> float:
        """Share of enterprise value that comes from the terminal value."""
        return self.pv_terminal_value / self.enterprise_value


def capm_wacc(
    risk_free: float,
    beta: float,
    equity_risk_premium: float,
    pre_tax_cost_of_debt: float,
    tax_rate: float,
    market_cap: float,
    total_debt: float,
) -> float:
    """WACC with cost of equity from CAPM and market-value weights."""
    cost_of_equity = risk_free + beta * equity_risk_premium
    total = market_cap + total_debt
    w_e, w_d = market_cap / total, total_debt / total
    return w_e * cost_of_equity + w_d * pre_tax_cost_of_debt * (1 - tax_rate)


def project_fcff(a: DCFAssumptions) -> pd.DataFrame:
    n = len(a.growth_rates)
    t = np.arange(1, n + 1)
    revenue = a.base_revenue * np.cumprod(1 + np.asarray(a.growth_rates, dtype=float))
    prior_revenue = np.concatenate([[a.base_revenue], revenue[:-1]])
    margin = a.ebit_margin_start + (a.ebit_margin_target - a.ebit_margin_start) * t / n

    ebit = revenue * margin
    nopat = ebit * (1 - a.tax_rate)
    da = revenue * a.da_pct_revenue
    capex = revenue * a.capex_pct_revenue
    delta_nwc = a.nwc_pct_revenue * (revenue - prior_revenue)
    fcff = nopat + da - capex - delta_nwc
    discount_factor = 1 / (1 + a.wacc) ** t

    return pd.DataFrame(
        {
            "revenue": revenue,
            "ebit_margin": margin,
            "ebit": ebit,
            "nopat": nopat,
            "da": da,
            "capex": capex,
            "delta_nwc": delta_nwc,
            "fcff": fcff,
            "discount_factor": discount_factor,
            "pv_fcff": fcff * discount_factor,
        },
        index=pd.Index(t, name="forecast_year"),
    )


def value(a: DCFAssumptions) -> DCFResult:
    proj = project_fcff(a)
    terminal_value = proj["fcff"].iloc[-1] * (1 + a.terminal_growth) / (a.wacc - a.terminal_growth)
    pv_terminal = terminal_value * proj["discount_factor"].iloc[-1]
    pv_fcff = proj["pv_fcff"].sum()
    ev = pv_fcff + pv_terminal
    equity = ev - a.net_debt
    return DCFResult(
        projection=proj,
        pv_fcff=float(pv_fcff),
        terminal_value=float(terminal_value),
        pv_terminal_value=float(pv_terminal),
        enterprise_value=float(ev),
        equity_value=float(equity),
        value_per_share=float(equity / a.shares_outstanding),
    )


def sensitivity(
    a: DCFAssumptions,
    waccs: Sequence[float],
    growths: Sequence[float],
) -> pd.DataFrame:
    """Value per share across a WACC x terminal-growth grid.
    Combinations where WACC <= g are returned as NaN."""
    grid = pd.DataFrame(index=pd.Index(list(waccs), name="wacc"), columns=list(growths), dtype=float)
    grid.columns.name = "terminal_growth"
    for w in waccs:
        for g in growths:
            if w <= g:
                continue
            grid.loc[w, g] = value(replace(a, wacc=w, terminal_growth=g)).value_per_share
    return grid


def assumptions_from_history(
    df: pd.DataFrame,
    growth_rates: Sequence[float] = (0.12, 0.11, 0.10, 0.09, 0.08),
    margin_expansion: float = 0.01,
    terminal_growth: float = 0.05,
    risk_free: float = 0.07,
    beta: float = 1.0,
    equity_risk_premium: float = 0.06,
    pre_tax_cost_of_debt: float = 0.085,
    wacc: float | None = None,
) -> DCFAssumptions:
    """Build base-case assumptions anchored on the latest year of ``df``.

    The defaults (7% risk-free, 6% equity risk premium, 5% terminal growth) are
    illustrative INR-market inputs. Replace them with your own view.
    """
    last = df.sort_index().iloc[-1]
    revenue = float(last["revenue"])
    tax_rate = float(last["tax_expense"] / last["pretax_income"])
    market_cap = float(last["price"] * last["shares_outstanding"])
    operating_nwc = float((last["current_assets"] - last["cash"]) - last["current_liabilities"])

    if wacc is None:
        wacc = capm_wacc(
            risk_free, beta, equity_risk_premium, pre_tax_cost_of_debt,
            tax_rate, market_cap, float(last["total_debt"]),
        )
    margin = float(last["ebit"] / revenue)
    return DCFAssumptions(
        base_revenue=revenue,
        growth_rates=tuple(growth_rates),
        ebit_margin_start=margin,
        ebit_margin_target=margin + margin_expansion,
        tax_rate=tax_rate,
        da_pct_revenue=float(last["depreciation"] / revenue),
        capex_pct_revenue=float(last["capex"] / revenue),
        nwc_pct_revenue=operating_nwc / revenue,
        wacc=wacc,
        terminal_growth=terminal_growth,
        net_debt=float(last["total_debt"] - last["cash"]),
        shares_outstanding=float(last["shares_outstanding"]),
    )
