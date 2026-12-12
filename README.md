# Equity Research Analytics

![tests](https://github.com/catalystforimpactfoundation/equity-research-analytics/actions/workflows/tests.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

A Python toolkit that does what an equity research analyst does at the start of coverage: turn a company's financial statements into **ratio analysis**, a **DCF valuation** and a **written research note with charts**, in one command.

> **Author:** Wahid. Built as a practical project alongside coursework in financial markets and valuation.
> **Target roles:** Equity Research Analyst, Investment Research, Financial Modelling.

## What it produces

Running the tool on a company's financials generates a research note ([see the sample](reports/sample/research_note.md)) containing:

| Section | Content |
|---|---|
| Summary | DCF value per share vs current price, implied upside, share of value in the terminal period |
| Ratio analysis | Margins, ROE/ROA/ROCE, DuPont decomposition, liquidity, leverage, coverage, working-capital days, cash conversion, valuation multiples (P/E, P/B, EV/EBITDA, FCF yield) |
| DCF | 5-year FCFF projection, CAPM-based WACC, Gordon growth terminal value, equity bridge |
| Sensitivity | Value per share across a WACC x terminal growth grid |
| Risks | Auto-generated caveats, e.g. how much of the value is terminal value |

| Margins | Sensitivity |
|---|---|
| ![margins](reports/sample/margins.png) | ![sensitivity](reports/sample/dcf_sensitivity.png) |

## Quick start

```bash
git clone https://github.com/catalystforimpactfoundation/equity-research-analytics.git
cd equity-research-analytics
pip install -r requirements.txt
pip install -e .

# Offline demo on the bundled sample company
equity-research --csv data/sample/sample_company.csv --name "Sample Co" --out reports/sample

# Live data for a listed company (optional)
pip install yfinance
equity-research --ticker RELIANCE.NS --out reports/reliance
```

Override assumptions from the command line: `--wacc 0.11 --terminal-growth 0.045 --beta 1.1`.

Use it as a library:

```python
from equity_research import load_csv, compute_ratios, assumptions_from_history, value

df = load_csv("data/sample/sample_company.csv")
ratios = compute_ratios(df)
result = value(assumptions_from_history(df, growth_rates=(0.12, 0.10, 0.09, 0.08, 0.07)))
print(result.value_per_share, result.terminal_share)
```

## Methodology

**Ratios** (`src/equity_research/ratios.py`). Year-end balances are used throughout. Division by zero returns `NaN` rather than `inf`. ROE is verified in the tests against the DuPont identity (net margin x asset turnover x equity multiplier).

**DCF** (`src/equity_research/dcf.py`).

1. Revenue grows at explicit yearly rates.
2. EBIT margin moves linearly from the current level to a target.
3. `FCFF = EBIT x (1 - t) + D&A - capex - change in NWC`
4. Cash flows are discounted at `WACC = E/V x Ke + D/V x Kd x (1 - t)`, with `Ke = Rf + beta x ERP` (CAPM).
5. Terminal value: `FCFF_N x (1 + g) / (WACC - g)`. The model refuses WACC <= g.
6. `Equity value = EV - net debt`, divided by shares outstanding.

Default market inputs (7% risk-free, 6% equity risk premium, 5% terminal growth) are illustrative for an Indian-market setting. Change them to reflect your own view.

## Project structure

```
src/equity_research/
  data.py      load and validate CSV or Yahoo Finance data
  ratios.py    ratio engine
  dcf.py       FCFF DCF, CAPM WACC, sensitivity grid
  report.py    charts and Markdown research note
  cli.py       command line interface
tests/         22 unit tests (hand-calculated expected values)
data/sample/   synthetic sample company
reports/       generated example output
```

## Tests

```bash
pip install pytest
pytest
```

The DCF tests check the engine against closed-form results (for example, a flat 150 cash flow at 10% must be worth exactly 1,500) and a hand-computed two-year case.

## Limitations

- The bundled **sample company is synthetic**, so its valuation says nothing about a real stock. Run the tool on a real company's filings to produce a real note.
- Yahoo Finance data usually covers about four fiscal years and field names can change. Always run output through `validate` and sanity-check it against the annual report.
- Single-scenario DCF. A bull/base/bear layer, peer comparables and banks/NBFC-specific models are natural next steps.
- Not investment advice.

## Roadmap

- [ ] Bull / base / bear scenarios
- [ ] Peer comparables (relative valuation)
- [ ] Jupyter notebook walkthrough of a real NSE-listed company
- [ ] Reverse DCF (what growth is the market pricing in?)

## License

MIT
