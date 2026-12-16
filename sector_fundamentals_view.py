from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SUMMARY_PATH = DATA_DIR / "sp500_sector_fundamentals.csv"
HISTORY_PATH = DATA_DIR / "sp500_sector_fundamentals_history.csv"
SNAPSHOTS_PATH = DATA_DIR / "sp500_sector_fundamentals_snapshots.csv"
BANK_HISTORY_PATH = DATA_DIR / "financials_bank_regulatory_history.csv"
META_PATH = DATA_DIR / "sp500_sector_fundamentals_meta.json"

SECTOR_ORDER = [
    "Information Technology",
    "Communication Services",
    "Consumer Discretionary",
    "Consumer Staples",
    "Health Care",
    "Industrials",
    "Materials",
    "Energy",
    "Utilities",
    "Real Estate",
    "Financials",
]

METRICS = {
    "P/E (TTM)": ("pe_ttm", "pe_ttm_5y_avg", "x"),
    "EV / EBITDA": ("ev_ebitda", "ev_ebitda_5y_avg", "x"),
    "FCF Yield": ("fcf_yield", "fcf_yield_5y_avg", "%"),
    "Net Debt / EBITDA": ("net_debt_ebitda", "net_debt_ebitda_5y_avg", "x"),
    "CFO Margin": ("cfo_margin", "cfo_margin_5y_avg", "%"),
    "Capex / CFO": ("capex_cfo", "capex_cfo_5y_avg", "%"),
    "FCF Margin": ("fcf_margin", "fcf_margin_5y_avg", "%"),
    "ROIC": ("roic", "roic_5y_avg", "%"),
    "EBITDA Margin": ("ebitda_margin", "ebitda_margin_5y_avg", "%"),
    "ROE": ("roe", "roe_5y_avg", "%"),
    "P/B": ("p_book", "p_book_5y_avg", "x"),
    "P/TBV (Financials)": ("p_tbv", "p_tbv_5y_avg", "x"),
    "ROTCE (Financials)": ("rotce", "rotce_5y_avg", "%"),
    "ROA": ("roa", "roa_5y_avg", "%"),
    "Net Margin": ("net_margin", "net_margin_5y_avg", "%"),
    "Dividend Yield": ("dividend_yield", "dividend_yield_5y_avg", "%"),
    "Equity / Assets": ("equity_assets", "equity_assets_5y_avg", "%"),
    "Assets / Equity": ("assets_equity", "assets_equity_5y_avg", "x"),
    "P/FFO Proxy (Real Estate)": ("p_ffo_proxy", "p_ffo_proxy_5y_avg", "x"),
    "FFO Yield Proxy (Real Estate)": ("ffo_proxy_yield", "ffo_proxy_yield_5y_avg", "%"),
    "Debt / Assets": ("debt_assets", "debt_assets_5y_avg", "%"),
    "Interest Coverage": ("interest_coverage", "interest_coverage_5y_avg", "x"),
}


@st.cache_data(ttl=300, show_spinner=False)
def load_data():
    if not SUMMARY_PATH.exists():
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {}
    summary = pd.read_csv(SUMMARY_PATH)
    history = pd.read_csv(HISTORY_PATH) if HISTORY_PATH.exists() else pd.DataFrame()
    snapshots = pd.read_csv(SNAPSHOTS_PATH) if SNAPSHOTS_PATH.exists() else pd.DataFrame()
    bank_history = pd.read_csv(BANK_HISTORY_PATH) if BANK_HISTORY_PATH.exists() else pd.DataFrame()
    meta = {}
    if META_PATH.exists():
        try:
            meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    return summary, history, snapshots, bank_history, meta


# Theme-adaptive translucent tokens (clean on both dark and light Streamlit themes).
_AVG_BG = "rgba(148, 163, 184, 0.08)"
_AVG_TEXT = "#94A3B8"
_SECTION_HDR_BG = "rgba(59, 130, 246, 0.14)"
_SECTION_HDR_AVG_BG = "rgba(59, 130, 246, 0.10)"
_SECTION_DATA_BG = "rgba(59, 130, 246, 0.04)"
_CHART_PRIMARY = "#3B82F6"
_CHART_BENCHMARK_FILL = "rgba(148, 163, 184, 0.42)"
_CHART_BENCHMARK_LINE = "rgba(148, 163, 184, 0.72)"
_CHART_LINE = "#38BDF8"
_CHART_LINE_FILL = "rgba(56, 189, 248, 0.10)"


def _style_fundamental_chart(
    fig: go.Figure,
    *,
    height: int,
    yaxis_title: str,
    xaxis_title: str | None = None,
    tick_format: str | None = None,
    showlegend: bool = True,
    tickangle: int = 0,
    bottom_margin: int = 44,
) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=14, r=14, t=42 if showlegend else 22, b=bottom_margin),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        yaxis_title=yaxis_title,
        xaxis_title=xaxis_title,
        showlegend=showlegend,
        font=dict(size=12),
        legend=(
            dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="left",
                x=0,
                bgcolor="rgba(0,0,0,0)",
                borderwidth=0,
            )
            if showlegend
            else None
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        showline=True,
        linecolor="rgba(148,163,184,0.24)",
        tickangle=tickangle,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(148,163,184,0.14)",
        zeroline=True,
        zerolinecolor="rgba(148,163,184,0.24)",
        showline=False,
        tickformat=tick_format,
    )
    return fig


def style_view(df, percent_cols=(), ratio_cols=()):
    fmt = {"Coverage": "{:.0%}"}
    fmt.update({c: "{:.1%}" for c in percent_cols if c in df.columns})
    fmt.update({c: "{:.1f}x" for c in ratio_cols if c in df.columns})
    styler = df.style.format(fmt, na_rep="—")
    if "Sector" in df.columns:
        styler = styler.set_properties(subset=["Sector"], **{"font-weight": "600"})
    avg_cols = [c for c in df.columns if "5Y" in str(c)]
    if avg_cols:
        styler = styler.set_properties(
            subset=avg_cols,
            **{
                "color": _AVG_TEXT,
                "background-color": _AVG_BG,
            },
        )
    return styler


def fmt_metric(value, kind):
    if value is None or pd.isna(value):
        return "—"
    if kind == "%":
        return f"{value:.1%}"
    if kind == "coverage":
        return f"{value:.0%}"
    return f"{value:.1f}x"


OVERVIEW_COLUMNS = [
    "Sector",
    "P/E",
    "P/E 5Y",
    "EV/EBITDA",
    "EV/EBITDA 5Y",
    "FCF Yield",
    "FCF Yield 5Y",
    "Net Debt/EBITDA",
    "Net Debt/EBITDA 5Y",
    "CFO Margin",
    "CFO Margin 5Y",
    "Capex/CFO",
    "Capex/CFO 5Y",
    "FCF Margin",
    "FCF Margin 5Y",
    "ROIC",
    "ROIC 5Y",
    "EBITDA Margin",
    "EBITDA Margin 5Y",
    "Coverage",
]


STANDARD_SPECS = [
    ("pe_ttm", "x"),
    ("pe_ttm_5y_avg", "x"),
    ("ev_ebitda", "x"),
    ("ev_ebitda_5y_avg", "x"),
    ("fcf_yield", "%"),
    ("fcf_yield_5y_avg", "%"),
    ("net_debt_ebitda", "x"),
    ("net_debt_ebitda_5y_avg", "x"),
    ("cfo_margin", "%"),
    ("cfo_margin_5y_avg", "%"),
    ("capex_cfo", "%"),
    ("capex_cfo_5y_avg", "%"),
    ("fcf_margin", "%"),
    ("fcf_margin_5y_avg", "%"),
    ("roic", "%"),
    ("roic_5y_avg", "%"),
    ("ebitda_margin", "%"),
    ("ebitda_margin_5y_avg", "%"),
    ("coverage_pct", "coverage"),
]


REAL_ESTATE_SPECS = [
    ("P/B", "p_book", "x"),
    ("P/B 5Y Avg", "p_book_5y_avg", "x"),
    ("P/NAV", "p_nav", "x"),
    ("P/NAV 5Y Avg", "p_nav_5y_avg", "x"),
    ("P/FFO", "p_ffo_proxy", "x"),
    ("P/FFO 5Y Avg", "p_ffo_proxy_5y_avg", "x"),
    ("FFO Yield", "ffo_proxy_yield", "%"),
    ("FFO Yield 5Y Avg", "ffo_proxy_yield_5y_avg", "%"),
    ("Net Debt / EBITDA", "net_debt_ebitda", "x"),
    ("Net Debt / EBITDA 5Y Avg", "net_debt_ebitda_5y_avg", "x"),
    ("Debt / Assets", "debt_assets", "%"),
    ("Debt / Assets 5Y Avg", "debt_assets_5y_avg", "%"),
    ("Interest Coverage", "interest_coverage", "x"),
    ("Interest Coverage 5Y Avg", "interest_coverage_5y_avg", "x"),
    ("EBITDA Margin", "ebitda_margin", "%"),
    ("EBITDA Margin 5Y Avg", "ebitda_margin_5y_avg", "%"),
    ("Dividend Yield", "dividend_yield", "%"),
    ("Dividend Yield 5Y Avg", "dividend_yield_5y_avg", "%"),
    ("Coverage", "coverage_pct", "coverage"),
]


FINANCIALS_SPECS = [
    ("P/B", "p_book", "x"),
    ("P/B 5Y Avg", "p_book_5y_avg", "x"),
    ("P/TBV", "p_tbv", "x"),
    ("P/TBV 5Y Avg", "p_tbv_5y_avg", "x"),
    ("ROE", "roe", "%"),
    ("ROE 5Y Avg", "roe_5y_avg", "%"),
    ("NIM", "nim", "%"),
    ("NIM 5Y Avg", "nim_5y_avg", "%"),
    ("Equity / Assets", "equity_assets", "%"),
    ("Equity / Assets 5Y Avg", "equity_assets_5y_avg", "%"),
    ("NPL Ratio", "npl_ratio", "%"),
    ("NPL Ratio 5Y Avg", "npl_ratio_5y_avg", "%"),
    ("CET1 Ratio", "cet1_ratio", "%"),
    ("CET1 Ratio 5Y Avg", "cet1_ratio_5y_avg", "%"),
    ("Dividend Yield", "dividend_yield", "%"),
    ("Dividend Yield 5Y Avg", "dividend_yield_5y_avg", "%"),
    ("ROTCE", "rotce", "%"),
    ("ROTCE 5Y Avg", "rotce_5y_avg", "%"),
    ("Coverage", "coverage_pct", "coverage"),
]


def build_overview_table(summary, standard_summary):
    rows = []

    for _, row in standard_summary.iterrows():
        out = {"Sector": str(row["sector"])}
        for col, (field, kind) in zip(OVERVIEW_COLUMNS[1:], STANDARD_SPECS):
            out[col] = fmt_metric(row.get(field), kind)
        rows.append(out)

    def append_special(sector_name, specs):
        sector_row = summary.loc[
            summary["sector"].astype(str) == sector_name
        ]
        if sector_row.empty:
            return
        sector_row = sector_row.iloc[0]

        metric_row = {"Sector": f"{sector_name} 指标"}
        data_row = {"Sector": sector_name}
        for col, (label, field, kind) in zip(OVERVIEW_COLUMNS[1:], specs):
            metric_row[col] = label
            data_row[col] = fmt_metric(sector_row.get(field), kind)

        rows.append(metric_row)
        rows.append(data_row)

    append_special("Real Estate", REAL_ESTATE_SPECS)
    append_special("Financials", FINANCIALS_SPECS)

    return pd.DataFrame(rows, columns=OVERVIEW_COLUMNS)


def style_overview(df):
    styler = df.style

    if "Sector" in df.columns:
        styler = styler.set_properties(subset=["Sector"], **{"font-weight": "600"})

    avg_cols = [c for c in df.columns if "5Y" in c]
    if avg_cols:
        styler = styler.set_properties(
            subset=avg_cols,
            **{
                "color": _AVG_TEXT,
                "background-color": _AVG_BG,
            },
        )

    metric_rows = [
        i
        for i, label in enumerate(df["Sector"].astype(str))
        if label.endswith("指标")
    ]
    special_data_rows = [
        i + 1
        for i in metric_rows
        if i + 1 < len(df)
    ]
    if special_data_rows:
        styler = styler.set_properties(
            subset=pd.IndexSlice[special_data_rows, :],
            **{"background-color": _SECTION_DATA_BG},
        )
        if avg_cols:
            styler = styler.set_properties(
                subset=pd.IndexSlice[special_data_rows, avg_cols],
                **{
                    "background-color": _AVG_BG,
                    "color": _AVG_TEXT,
                },
            )
    if metric_rows:
        styler = styler.set_properties(
            subset=pd.IndexSlice[metric_rows, :],
            **{
                "font-weight": "600",
                "background-color": _SECTION_HDR_BG,
            },
        )
        if avg_cols:
            styler = styler.set_properties(
                subset=pd.IndexSlice[metric_rows, avg_cols],
                **{
                    "font-weight": "600",
                    "background-color": _SECTION_HDR_AVG_BG,
                    "color": _AVG_TEXT,
                },
            )

    return styler



MATRIX_METRIC_GROUPS = [
    ("估值", [
        ("P/E (TTM)", "pe_ttm", "x", "standard"),
        ("EV / EBITDA", "ev_ebitda", "x", "standard"),
        ("FCF Yield", "fcf_yield", "%", "standard"),
        ("P/B", "p_book", "x", "all"),
        ("P/TBV", "p_tbv", "x", "financials"),
        ("P/NAV", "p_nav", "x", "real_estate"),
        ("P/FFO", "p_ffo_proxy", "x", "real_estate"),
    ]),
    ("现金流与杠杆", [
        ("Net Debt / EBITDA", "net_debt_ebitda", "x", "standard"),
        ("CFO Margin", "cfo_margin", "%", "standard"),
        ("Capex / CFO", "capex_cfo", "%", "standard"),
        ("FCF Margin", "fcf_margin", "%", "standard"),
        ("Debt / Assets", "debt_assets", "%", "real_estate"),
        ("Interest Coverage", "interest_coverage", "x", "real_estate"),
    ]),
    ("盈利能力与资本回报", [
        ("ROIC", "roic", "%", "standard"),
        ("EBITDA Margin", "ebitda_margin", "%", "standard"),
        ("ROE", "roe", "%", "all"),
        ("ROA", "roa", "%", "financials"),
        ("Net Margin", "net_margin", "%", "financials"),
        ("ROTCE", "rotce", "%", "financials"),
    ]),
    ("银行监管与资本结构", [
        ("NIM", "nim", "%", "financials_bank"),
        ("NPL Ratio", "npl_ratio", "%", "financials_bank"),
        ("CET1 Ratio", "cet1_ratio", "%", "financials_bank"),
        ("Equity / Assets", "equity_assets", "%", "financials"),
        ("Assets / Equity", "assets_equity", "x", "financials"),
    ]),
    ("股东回报", [
        ("Dividend Yield", "dividend_yield", "%", "all"),
        ("FFO Yield", "ffo_proxy_yield", "%", "real_estate"),
    ]),
]


def _metric_applies(scope: str, sector: str) -> bool:
    if scope == "all":
        return True
    if scope == "standard":
        return sector not in {"Real Estate", "Financials"}
    if scope == "financials":
        return sector == "Financials"
    if scope == "financials_bank":
        return sector == "Financials"
    if scope == "real_estate":
        return sector == "Real Estate"
    return False


def _history_range(history: pd.DataFrame, bank_history: pd.DataFrame, sector: str, field: str):
    """Return low/high/mean plus the actual historical window and observation count."""
    if sector == "Financials" and field in {"nim", "npl_ratio", "cet1_ratio"}:
        source = bank_history
        if source is None or source.empty or field not in source.columns or "report_date" not in source.columns:
            return None
        work = source.copy()
        work["_date"] = pd.to_datetime(work["report_date"], errors="coerce")
        work = work.dropna(subset=["_date"]).sort_values("_date")
        if work.empty:
            return None
        latest_date = work["_date"].max()
        cutoff = latest_date - pd.DateOffset(years=5)
        work = work.loc[work["_date"] >= cutoff]
        values = pd.to_numeric(work[field], errors="coerce")
        period_label = "5Y"
        observation_count = int(values.notna().sum())
    else:
        source = history
        if source is None or source.empty or field not in source.columns or "sector" not in source.columns or "year" not in source.columns:
            return None
        work = source.loc[source["sector"].astype(str) == sector].copy()
        work["_year"] = pd.to_numeric(work["year"], errors="coerce")
        work = work.dropna(subset=["_year"])
        if work.empty:
            return None
        latest_year = int(work["_year"].max())
        work = work.loc[work["_year"] >= latest_year - 4]
        values = pd.to_numeric(work[field], errors="coerce")
        observed_years = sorted(work.loc[values.notna(), "_year"].astype(int).unique().tolist())
        if not observed_years:
            return None
        span_years = observed_years[-1] - observed_years[0] + 1
        period_label = f"{span_years}Y"
        observation_count = len(observed_years)
    values = values.replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty:
        return None
    return float(values.min()), float(values.max()), float(values.mean()), observation_count, period_label


def _fmt_matrix_metric(value, kind: str) -> str:
    if value is None or pd.isna(value):
        return "—"
    if kind == "%":
        return f"{float(value):.2%}"
    return f"{float(value):.2f}x"


def _range_cell(current, history_range, kind: str) -> str:
    if current is None or pd.isna(current):
        return '<div class="sf-cell-empty">—</div>'
    current = float(current)
    current_text = _fmt_matrix_metric(current, kind)
    if history_range is None:
        return f'<div class="sf-current">{current_text}</div><div class="sf-no-history">暂无可靠历史区间</div>'
    low, high, avg, count, period_label = history_range
    # The scale includes the current value, so an observation outside the historical
    # range is plotted beyond the low/high markers rather than being clipped.
    scale_low = min(low, current)
    scale_high = max(high, current)
    span = scale_high - scale_low
    if not np.isfinite(span) or span <= 1e-12:
        x_low, x_high, x_avg, x_cur = 12.0, 118.0, 65.0, 65.0
    else:
        x_low = 12.0 + 106.0 * (low - scale_low) / span
        x_high = 12.0 + 106.0 * (high - scale_low) / span
        x_avg = 12.0 + 106.0 * (avg - scale_low) / span
        x_cur = 12.0 + 106.0 * (current - scale_low) / span
    svg = (
        '<svg class="sf-range" viewBox="0 0 130 18" role="img" aria-label="Historical low, average, high and current position">'
        f'<line x1="{x_low:.1f}" y1="9" x2="{x_high:.1f}" y2="9" stroke="#94A3B8" stroke-width="2.2" stroke-linecap="round"/>'
        f'<rect x="{x_low-3.2:.1f}" y="5.8" width="6.4" height="6.4" rx="1" fill="#64748B"/>'
        f'<rect x="{x_high-3.2:.1f}" y="5.8" width="6.4" height="6.4" rx="1" fill="#64748B"/>'
        f'<rect x="{x_avg-3.2:.1f}" y="5.8" width="6.4" height="6.4" rx="1" fill="#F59E0B"/>'
        f'<line x1="{x_cur:.1f}" y1="1.5" x2="{x_cur:.1f}" y2="16.5" stroke="#38BDF8" stroke-width="1.8"/>'
        f'<circle cx="{x_cur:.1f}" cy="9" r="3.1" fill="#38BDF8" stroke="#0F172A" stroke-width="0.8"/>'
        '</svg>'
    )
    low_text, avg_text, high_text = (
        _fmt_matrix_metric(v, kind) for v in (low, avg, high)
    )
    title = (
        f"{period_label} Low: {low_text} | {period_label} Avg: {avg_text} | "
        f"{period_label} High: {high_text} | Observations: {count}"
    )
    return (
        f'<div class="sf-cell" title="{title}">'
        f'<div class="sf-current">{current_text}</div>{svg}'
        f'<div class="sf-range-labels"><span>{low_text}</span><span>{avg_text}</span><span>{high_text}</span></div>'
        '</div>'
    )


def render_fundamentals_matrix(summary, history, bank_history):
    sector_rows = {
        str(row["sector"]): row
        for _, row in summary.iterrows()
    }
    sectors = [s for s in SECTOR_ORDER if s in sector_rows]
    css = """
    <style>
    .sf-matrix-wrap{overflow-x:auto;max-width:100%;border:1px solid rgba(148,163,184,.22);border-radius:10px}
    table.sf-matrix{border-collapse:separate;border-spacing:0;width:100%;min-width:1500px;font-size:12px}
    .sf-matrix th,.sf-matrix td{padding:8px 7px;border-bottom:1px solid rgba(148,163,184,.16);border-right:1px solid rgba(148,163,184,.12);text-align:center;vertical-align:middle}
    .sf-matrix thead th{position:sticky;top:0;background:var(--background-color,#111827);z-index:2;font-weight:700;min-width:132px}
    .sf-matrix th.sf-metric{position:sticky;left:0;z-index:3;text-align:left;min-width:175px;width:175px;background:var(--background-color,#111827)}
    .sf-matrix td.sf-metric{position:sticky;left:0;z-index:1;text-align:left;font-weight:650;background:var(--secondary-background-color,#1f2937);white-space:nowrap}
    .sf-matrix tr.sf-group td{background:rgba(59,130,246,.13);font-weight:700;text-align:left;padding:7px 10px}
    .sf-matrix td{min-width:132px}
    .sf-cell{min-width:118px}
    .sf-current{font-size:12px;font-weight:700;font-variant-numeric:tabular-nums;margin-bottom:1px}
    .sf-range{display:block;width:100%;height:18px;overflow:visible}
    .sf-range-labels{display:flex;justify-content:space-between;gap:3px;font-size:9px;line-height:1.2;color:#94A3B8;font-variant-numeric:tabular-nums;white-space:nowrap}
    .sf-cell-empty{color:#94A3B8}
    .sf-no-history{font-size:9px;color:#94A3B8}
    </style>
    """
    parts = [css, '<div class="sf-matrix-wrap"><table class="sf-matrix"><thead><tr><th class="sf-metric">指标 / 行业</th>']
    parts.extend(f"<th>{sector}</th>" for sector in sectors)
    parts.append("</tr></thead><tbody>")
    for group_name, specs in MATRIX_METRIC_GROUPS:
        parts.append(f'<tr class="sf-group"><td colspan="{len(sectors)+1}">{group_name}</td></tr>')
        for label, field, kind, scope in specs:
            parts.append(f'<tr><td class="sf-metric">{label}</td>')
            for sector in sectors:
                if not _metric_applies(scope, sector):
                    parts.append('<td><div class="sf-cell-empty">—</div></td>')
                    continue
                row = sector_rows[sector]
                current = pd.to_numeric(pd.Series([row.get(field)]), errors="coerce").iloc[0]
                hist_range = _history_range(history, bank_history, sector, field)
                parts.append(f"<td>{_range_cell(current, hist_range, kind)}</td>")
            parts.append("</tr>")
    parts.append("</tbody></table></div>")
    st.markdown("".join(parts), unsafe_allow_html=True)
    st.caption(
        "图例：灰色短线及两端方块 = 过去5年低点至高点；橙色方块 = 5年均值；蓝色竖线/圆点 = 当前值。"
        "当前值若超出历史区间，刻度会自动延伸。悬停单元格可查看精确低点、均值、高点及历史观测数。"
        "普通行业使用最近最多5个完整财年，标签按实际覆盖年数显示；Financials 的 NIM / NPL / CET1 使用最近5年季度监管序列。"
    )


def render_sector_fundamentals():
    summary, history, snapshots, bank_history, meta = load_data()

    st.title("S&P 500 Sector Fundamentals")
    st.caption("11个GICS板块 · 当前值相对历史低点、高点及均值的位置 · 标准板块 + Real Estate / Financials 专属指标")

    if summary.empty:
        st.warning(
            "板块基本面数据快照尚未生成。代码已支持由 GitHub Action 自动构建；"
            "首次数据任务完成后，本页会自动显示结果。"
        )
        return

    summary["sector"] = pd.Categorical(summary["sector"], categories=SECTOR_ORDER, ordered=True)
    summary = summary.sort_values("sector").reset_index(drop=True)
    standard_summary = summary[
        ~summary["sector"].astype(str).isin(["Real Estate", "Financials"])
    ].copy()

    as_of = meta.get("as_of") or (
        summary["as_of"].iloc[0] if "as_of" in summary.columns and len(summary) else "—"
    )
    source_note = meta.get(
        "source",
        "Yahoo Finance statements + S&P 500 constituent classification",
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("数据日期", str(as_of))
    m2.metric("覆盖板块", f"{summary['sector'].notna().sum()} / 11")
    m3.metric(
        "成分股",
        f"{int(pd.to_numeric(summary.get('constituents'), errors='coerce').fillna(0).sum())}",
    )
    coverage = pd.to_numeric(summary.get("coverage_pct"), errors="coerce")
    m4.metric(
        "中位数据覆盖",
        "—" if coverage is None or coverage.dropna().empty else f"{coverage.median():.0%}",
    )

    st.caption(
        "历史口径：以当前S&P 500成分股向后回溯其完整财年财务报表，按板块自下而上聚合；"
        "矩阵历史区间为最近最多5个完整财年的板块年度比率；按实际可用年份显示区间与均值（自动剔除覆盖率不足的半年度/残缺财年）。"
        "P/E 使用TTM口径，因为免费公开数据无法稳定获得5年历史 forward-consensus P/E。"
    )

    tab_all, tab_val, tab_cf, tab_bs, tab_hist = st.tabs(
        ["总览", "估值", "现金流", "杠杆与回报", "历史回溯"]
    )

    with tab_all:
        render_fundamentals_matrix(summary, history, bank_history)
        bank_reg = meta.get("financials_bank_regulatory", {}) if isinstance(meta, dict) else {}
        bank_date = bank_reg.get("report_date") or "—"
        bank_matched = bank_reg.get("matched_count", 0)
        bank_candidates = bank_reg.get("candidate_count", 0)
        st.caption(
            "地产与金融业专属指标分别独立展示；不适用的行业单元格留空。"
            "Real Estate 的 FFO 当前仍为公开财报推导 proxy，并非正式 NAREIT FFO/AFFO；P/NAV 如无可靠数据则显示“—”。"
        )
        st.caption(
            f"Financials 的 NIM / NPL Ratio / CET1 Ratio 来自 FDIC BankFind Suite，"
            f"覆盖具有 FDIC 银行主体的银行类成分股（{bank_matched}/{bank_candidates}），"
            f"最新监管数据期：{bank_date}。NIM 与 CET1 按资产加权，NPL 按 Gross Loans 加权。"
        )

    with tab_val:
        val = standard_summary[
            [
                "sector",
                "pe_ttm",
                "pe_ttm_5y_avg",
                "ev_ebitda",
                "ev_ebitda_5y_avg",
                "fcf_yield",
                "fcf_yield_5y_avg",
            ]
        ].copy()
        val.columns = [
            "Sector",
            "P/E (TTM)",
            "P/E 5Y Avg",
            "EV/EBITDA",
            "EV/EBITDA 5Y Avg",
            "FCF Yield",
            "FCF Yield 5Y Avg",
        ]
        st.dataframe(
            style_view(
                val,
                percent_cols=["FCF Yield", "FCF Yield 5Y Avg"],
                ratio_cols=["P/E (TTM)", "P/E 5Y Avg", "EV/EBITDA", "EV/EBITDA 5Y Avg"],
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "估值采用板块聚合口径：总市值/总净利润、总EV/总EBITDA、总FCF/总市值，"
            "不对个股倍数做简单平均。"
        )

    with tab_cf:
        cf = standard_summary[
            [
                "sector",
                "cfo_margin",
                "cfo_margin_5y_avg",
                "capex_cfo",
                "capex_cfo_5y_avg",
                "fcf_margin",
                "fcf_margin_5y_avg",
                "fcf_yield",
                "fcf_yield_5y_avg",
            ]
        ].copy()
        cf.columns = [
            "Sector",
            "CFO Margin",
            "CFO Margin 5Y Avg",
            "Capex/CFO",
            "Capex/CFO 5Y Avg",
            "FCF Margin",
            "FCF Margin 5Y Avg",
            "FCF Yield",
            "FCF Yield 5Y Avg",
        ]
        st.dataframe(
            style_view(cf, percent_cols=[c for c in cf.columns if c != "Sector"]),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "现金流链：Revenue → CFO → Capex → FCF → Market Valuation。"
            "Capex/CFO 是再投资强度指标，不机械按越低越好解读。"
        )

    with tab_bs:
        bs = summary[
            [
                "sector",
                "net_debt_ebitda",
                "net_debt_ebitda_5y_avg",
                "roic",
                "roic_5y_avg",
                "ebitda_margin",
                "ebitda_margin_5y_avg",
                "roe",
                "roe_5y_avg",
            ]
        ].copy()
        bs.columns = [
            "Sector",
            "Net Debt/EBITDA",
            "Net Debt/EBITDA 5Y Avg",
            "ROIC",
            "ROIC 5Y Avg",
            "EBITDA Margin",
            "EBITDA Margin 5Y Avg",
            "ROE",
            "ROE 5Y Avg",
        ]
        st.dataframe(
            style_view(
                bs,
                percent_cols=[
                    "ROIC",
                    "ROIC 5Y Avg",
                    "EBITDA Margin",
                    "EBITDA Margin 5Y Avg",
                    "ROE",
                    "ROE 5Y Avg",
                ],
                ratio_cols=["Net Debt/EBITDA", "Net Debt/EBITDA 5Y Avg"],
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "Financials：Net Debt/EBITDA、ROIC、EBITDA Margin 等企业工业口径留空（—）；"
            "同时保留 ROE 作为参考。"
        )

    with st.expander("方法与数据质量说明"):
        st.markdown(
            f"""
    - **数据源**：{source_note}。
    - **Universe**：当前 S&P 500 成分股及其 GICS Sector；历史部分为 current-constituent backcast，存在 survivorship bias。
    - **完整财年门控**：年度历史与 5Y Avg 仅纳入市值权重覆盖 ≥ 70% 且成分股覆盖 ≥ 50% 的完整财年，自动剔除尚未出完年报的半年度/少数非自然年样本。
    - **P/E**：Current = 当前总市值 / TTM总净利润；5Y Avg = 最近最多5个完整财年的板块年度 P/E 平均。
    - **EV/EBITDA**：EV = Market Cap + Total Debt - Cash。
    - **FCF**：Operating Cash Flow - Capex；Capex 按现金流出绝对值处理。
    - **ROIC**：NOPAT / Invested Capital（统一使用 Total Debt + Equity - Cash 口径）；税率由 Tax Provision / Pretax Income 估算并做合理边界处理。
    - **Coverage**：可计算核心财务指标的公司市值 / 该板块成分股总市值。
    - **Financials**：在总览中使用专属指标：P/B、P/TBV、ROE、NIM、Equity/Assets、NPL Ratio、CET1 Ratio、Dividend Yield、ROTCE，各自配 Current/5Y Avg，再加 Coverage。NIM / NPL / CET1 来自 FDIC BankFind Suite 显式 CERT 映射并去重。
    - **Real Estate**：在总览中使用专属指标：P/B、P/NAV（留空）、P/FFO Proxy、FFO Yield Proxy、Net Debt/EBITDA、Debt/Assets、Interest Coverage、EBITDA Margin、Dividend Yield，各自配 Current/5Y Avg，再加 Coverage。FFO Proxy = Net Income + D&A，不等同于正式 NAREIT FFO/AFFO。
    - **历史区间**：普通行业以可用完整财年序列计算；Financials 的 NIM / NPL / CET1 使用 FDIC 季度监管历史计算。
            """
        )
    
