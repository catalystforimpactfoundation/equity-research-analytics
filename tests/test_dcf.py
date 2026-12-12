from pathlib import Path

import pytest

from equity_research import (
    DCFAssumptions,
    assumptions_from_history,
    capm_wacc,
    load_csv,
    sensitivity,
    value,
)

SAMPLE = Path(__file__).parent.parent / "data" / "sample" / "sample_company.csv"


def simple(**overrides) -> DCFAssumptions:
    base = dict(
        base_revenue=1000.0,
        growth_rates=(0.0, 0.0),
        ebit_margin_start=0.20,
        ebit_margin_target=0.20,
        tax_rate=0.25,
        da_pct_revenue=0.0,
        capex_pct_revenue=0.0,
        nwc_pct_revenue=0.0,
        wacc=0.10,
        terminal_growth=0.0,
        net_debt=0.0,
        shares_outstanding=10.0,
    )
    base.update(overrides)
    return DCFAssumptions(**base)


def test_flat_perpetuity_matches_closed_form():
    """Constant FCFF of 150 forever at 10% is worth 1500 (= 150 / 0.10)."""
    res = value(simple())
    assert res.enterprise_value == pytest.approx(1500.0)
    assert res.value_per_share == pytest.approx(150.0)


def test_hand_calculated_two_year_case():
    a = simple(growth_rates=(0.10, 0.10), terminal_growth=0.03)
    res = value(a)
    f1, f2 = 1100 * 0.2 * 0.75, 1210 * 0.2 * 0.75  # 165, 181.5
    tv = f2 * 1.03 / (0.10 - 0.03)
    expected = f1 / 1.1 + f2 / 1.1 ** 2 + tv / 1.1 ** 2
    assert res.enterprise_value == pytest.approx(expected)


def test_net_debt_reduces_equity_value():
    res = value(simple(net_debt=300.0))
    assert res.equity_value == pytest.approx(1500.0 - 300.0)
    assert res.value_per_share == pytest.approx(120.0)


def test_working_capital_investment_reduces_fcff():
    no_nwc = value(simple(growth_rates=(0.1, 0.1)))
    with_nwc = value(simple(growth_rates=(0.1, 0.1), nwc_pct_revenue=0.2))
    assert with_nwc.projection["delta_nwc"].iloc[0] == pytest.approx(0.2 * 100)
    assert with_nwc.enterprise_value < no_nwc.enterprise_value


def test_margin_interpolates_linearly():
    a = simple(growth_rates=(0, 0, 0, 0), ebit_margin_start=0.10, ebit_margin_target=0.14)
    margins = value(a).projection["ebit_margin"].tolist()
    assert margins == pytest.approx([0.11, 0.12, 0.13, 0.14])


def test_wacc_must_exceed_terminal_growth():
    with pytest.raises(ValueError, match="WACC"):
        simple(wacc=0.04, terminal_growth=0.05)


def test_higher_wacc_lowers_value():
    assert value(simple(wacc=0.12)).value_per_share < value(simple(wacc=0.09)).value_per_share


def test_sensitivity_grid_shape_and_invalid_cells():
    a = simple(growth_rates=(0.05, 0.05), terminal_growth=0.03)
    grid = sensitivity(a, [0.03, 0.08, 0.10], [0.02, 0.04])
    assert grid.shape == (3, 2)
    assert grid.loc[0.03, 0.04] != grid.loc[0.03, 0.04]  # NaN: wacc <= g
    assert grid.loc[0.08, 0.02] > grid.loc[0.10, 0.02]
    centre = value(simple(growth_rates=(0.05, 0.05), wacc=0.10, terminal_growth=0.04)).value_per_share
    assert grid.loc[0.10, 0.04] == pytest.approx(centre)


def test_capm_wacc():
    # Equity 80 / debt 20, Ke = 6% + 1.2 x 5% = 12%, Kd after tax = 8% x 0.75 = 6%
    w = capm_wacc(0.06, 1.2, 0.05, 0.08, 0.25, market_cap=80, total_debt=20)
    assert w == pytest.approx(0.8 * 0.12 + 0.2 * 0.06)


def test_assumptions_from_sample_history():
    df = load_csv(SAMPLE)
    a = assumptions_from_history(df)
    assert a.base_revenue == 12100
    assert a.tax_rate == pytest.approx(0.25)
    assert a.net_debt == pytest.approx(1100 - 1200)
    assert 0.08 < a.wacc < 0.16
    res = value(a)
    assert res.value_per_share > 0
    assert 0 < res.terminal_share < 1
