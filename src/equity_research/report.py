"""Charts and a Markdown research note built from ratio and DCF output."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .dcf import DCFAssumptions, DCFResult

# Validated categorical palette (light surface): blue, orange, aqua
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def _style(ax, title: str, ylabel: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(colors=MUTED, labelsize=9, length=0)


def plot_margins(ratios: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=150)
    years = ratios.index.astype(str)
    series = [("gross_margin", "Gross margin", BLUE),
              ("ebitda_margin", "EBITDA margin", ORANGE),
              ("net_margin", "Net margin", AQUA)]
    for col, label, color in series:
        ax.plot(years, ratios[col] * 100, color=color, linewidth=2, marker="o", markersize=5,
                markeredgecolor="white", markeredgewidth=1.5, label=label)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    _style(ax, "Profitability margins")
    ax.legend(frameon=False, fontsize=9, labelcolor=MUTED, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_roe_dupont(ratios: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=150)
    years = ratios.index.astype(str)
    ax.bar(years, ratios["roe"] * 100, color=BLUE, width=0.55)
    for x, v in zip(years, ratios["roe"] * 100):
        ax.text(x, v + 0.3, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, color=INK)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    _style(ax, "Return on equity")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_sensitivity(grid: pd.DataFrame, current_price: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=150)
    data = grid.to_numpy(dtype=float)
    im = ax.imshow(data, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(grid.columns)), [f"{c:.1%}" for c in grid.columns], color=MUTED, fontsize=9)
    ax.set_yticks(range(len(grid.index)), [f"{i:.1%}" for i in grid.index], color=MUTED, fontsize=9)
    ax.set_xlabel("Terminal growth", color=MUTED, fontsize=9)
    ax.set_ylabel("WACC", color=MUTED, fontsize=9)
    ax.set_title(f"Value per share sensitivity (current price {current_price:,.0f})",
                 loc="left", fontsize=11, color=INK, fontweight="bold")
    lo, hi = data[~pd.isna(data)].min(), data[~pd.isna(data)].max()
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            if pd.isna(v):
                continue
            dark = (v - lo) / (hi - lo + 1e-9) > 0.55
            ax.text(j, i, f"{v:,.0f}", ha="center", va="center", fontsize=9,
                    color="white" if dark else INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def _pct(x: float) -> str:
    return f"{x:.1%}"


def build_report(
    name: str,
    df: pd.DataFrame,
    ratios: pd.DataFrame,
    a: DCFAssumptions,
    result: DCFResult,
    grid: pd.DataFrame,
    out_dir: str | Path,
) -> Path:
    """Write charts and ``research_note.md`` into ``out_dir``. Returns the note path."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plot_margins(ratios, out / "margins.png")
    plot_roe_dupont(ratios, out / "roe.png")
    price = float(df["price"].iloc[-1])
    plot_sensitivity(grid, price, out / "dcf_sensitivity.png")

    upside = result.value_per_share / price - 1
    verdict = "undervalued" if upside > 0.10 else "overvalued" if upside < -0.10 else "fairly valued"
    last = ratios.iloc[-1]
    year = ratios.index[-1]

    table_cols = ["gross_margin", "ebitda_margin", "net_margin", "roe", "roce",
                  "current_ratio", "debt_to_equity", "interest_coverage", "revenue_growth"]
    pct_cols = {"gross_margin", "ebitda_margin", "net_margin", "roe", "roce", "revenue_growth"}
    labels = {"gross_margin": "Gross margin", "ebitda_margin": "EBITDA margin", "net_margin": "Net margin",
              "roe": "ROE", "roce": "ROCE", "current_ratio": "Current ratio",
              "debt_to_equity": "Debt/Equity", "interest_coverage": "Interest cover",
              "revenue_growth": "Revenue growth"}
    header = "| Year | " + " | ".join(labels[c] for c in table_cols) + " |"
    sep = "|" + "---|" * (len(table_cols) + 1)
    rows = []
    for y, r in ratios.iterrows():
        cells = []
        for c in table_cols:
            v = r[c]
            cells.append("n/a" if pd.isna(v) else (_pct(v) if c in pct_cols else f"{v:.2f}"))
        rows.append(f"| {y} | " + " | ".join(cells) + " |")

    proj = result.projection
    proj_rows = [
        f"| {int(t)} | {r.revenue:,.0f} | {r.ebit_margin:.1%} | {r.fcff:,.0f} | {r.pv_fcff:,.0f} |"
        for t, r in proj.iterrows()
    ]

    note = f"""# {name}: equity research note

*Generated by `equity-research-analytics`. Illustrative figures, not investment advice.*

## Summary

| | |
|---|---|
| Current price | {price:,.2f} |
| DCF value per share | **{result.value_per_share:,.2f}** |
| Implied upside | {upside:+.1%} ({verdict}) |
| Enterprise value | {result.enterprise_value:,.0f} |
| Terminal value share of EV | {result.terminal_share:.0%} |
| WACC / terminal growth | {_pct(a.wacc)} / {_pct(a.terminal_growth)} |

## Historical ratio analysis

{header}
{sep}
{chr(10).join(rows)}

In {year}, ROE was {_pct(last['roe'])}, built from a {_pct(last['net_margin'])} net margin,
{last['asset_turnover']:.2f}x asset turnover and {last['equity_multiplier']:.2f}x leverage
(DuPont). Net debt / EBITDA stood at {last['net_debt_to_ebitda']:.2f}x and free cash flow
conversion (CFO / net income) at {last['cash_conversion']:.2f}x. The stock traded at
{last['pe']:.1f}x earnings and {last['ev_ebitda']:.1f}x EV/EBITDA.

![Margins](margins.png)
![ROE](roe.png)

## DCF valuation

Revenue grows {_pct(a.growth_rates[0])} in year 1 fading to {_pct(a.growth_rates[-1])} in year
{len(a.growth_rates)}. EBIT margin moves from {_pct(a.ebit_margin_start)} to
{_pct(a.ebit_margin_target)}. Tax rate {_pct(a.tax_rate)}; capex {_pct(a.capex_pct_revenue)} and
D&A {_pct(a.da_pct_revenue)} of revenue; net working capital {_pct(a.nwc_pct_revenue)} of revenue.

| Year | Revenue | EBIT margin | FCFF | PV of FCFF |
|---|---|---|---|---|
{chr(10).join(proj_rows)}

PV of explicit FCFF {result.pv_fcff:,.0f} + PV of terminal value {result.pv_terminal_value:,.0f}
= enterprise value {result.enterprise_value:,.0f}. Less net debt {a.net_debt:,.0f} gives equity value
{result.equity_value:,.0f} over {a.shares_outstanding:,.0f} shares.

![DCF sensitivity](dcf_sensitivity.png)

## Key risks and caveats

- Terminal value is {result.terminal_share:.0%} of enterprise value, so the result is very sensitive to WACC and terminal growth (see grid above).
- Margin expansion and growth fade are assumptions, not forecasts derived from data.
- The bundled sample company is synthetic. Replace it with real filings before drawing conclusions.
"""
    path = out / "research_note.md"
    path.write_text(note, encoding="utf-8")
    return path
