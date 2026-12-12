import math
from pathlib import Path

import pandas as pd
import pytest

from equity_research import cagr, compute_ratios, load_csv, validate

SAMPLE = Path(__file__).parent.parent / "data" / "sample" / "sample_company.csv"


@pytest.fixture(scope="module")
def df():
    return load_csv(SAMPLE)


@pytest.fixture(scope="module")
def r(df):
    return compute_ratios(df)


def test_margins_2025(r):
    y = r.loc[2025]
    assert y["gross_margin"] == pytest.approx((12100 - 7650) / 12100)
    assert y["ebitda_margin"] == pytest.approx((1830 + 440) / 12100)
    assert y["net_margin"] == pytest.approx(1297.5 / 12100)


def test_returns_2025(r):
    y = r.loc[2025]
    assert y["roe"] == pytest.approx(1297.5 / 7100)
    assert y["roa"] == pytest.approx(1297.5 / 11050)
    assert y["roce"] == pytest.approx(1830 / (11050 - 2550))


def test_dupont_identity(r):
    """ROE must equal net margin x asset turnover x equity multiplier."""
    product = r["net_margin"] * r["asset_turnover"] * r["equity_multiplier"]
    pd.testing.assert_series_equal(product, r["roe"], check_names=False)


def test_liquidity_and_leverage(r):
    y = r.loc[2025]
    assert y["current_ratio"] == pytest.approx(4250 / 2550)
    assert y["quick_ratio"] == pytest.approx((4250 - 1350) / 2550)
    assert y["debt_to_equity"] == pytest.approx(1100 / 7100)
    assert y["net_debt_to_ebitda"] == pytest.approx((1100 - 1200) / (1830 + 440))
    assert y["interest_coverage"] == pytest.approx(18.3)


def test_efficiency_and_cash_flow(r):
    y = r.loc[2025]
    assert y["inventory_days"] == pytest.approx(1350 / 7650 * 365)
    assert y["receivable_days"] == pytest.approx(1500 / 12100 * 365)
    assert y["free_cash_flow"] == pytest.approx(1780 - 690)
    assert y["cash_conversion"] == pytest.approx(1780 / 1297.5)


def test_valuation_multiples(r):
    y = r.loc[2025]
    eps = 1297.5 / 100
    assert y["eps"] == pytest.approx(eps)
    assert y["pe"] == pytest.approx(260 / eps)
    ev = 260 * 100 + 1100 - 1200
    assert y["enterprise_value"] == pytest.approx(ev)
    assert y["ev_ebitda"] == pytest.approx(ev / 2270)


def test_growth_first_year_is_nan(r):
    assert math.isnan(r.loc[2021, "revenue_growth"])
    assert r.loc[2022, "revenue_growth"] == pytest.approx(8900 / 8000 - 1)


def test_zero_denominator_gives_nan_not_inf(df):
    bad = df.copy()
    bad.loc[2025, "total_equity"] = 0
    out = compute_ratios(bad)
    assert math.isnan(out.loc[2025, "roe"])


def test_cagr():
    assert cagr(100, 200, 5) == pytest.approx(2 ** 0.2 - 1)
    assert math.isnan(cagr(-1, 5, 3))
    assert math.isnan(cagr(100, 200, 0))


def test_validate_rejects_missing_column(df):
    with pytest.raises(ValueError, match="Missing required columns"):
        validate(df.drop(columns=["revenue"]))


def test_validate_rejects_negative_capex(df):
    bad = df.copy()
    bad.loc[2025, "capex"] = -5
    with pytest.raises(ValueError, match="capex"):
        validate(bad)


def test_validate_rejects_nulls(df):
    bad = df.copy()
    bad.loc[2024, "cash"] = float("nan")
    with pytest.raises(ValueError, match="missing values"):
        validate(bad)
