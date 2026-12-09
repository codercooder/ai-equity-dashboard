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


def render_sector_fundamentals():
    summary, history, snapshots, bank_history, meta = load_data()

    st.title("S&P 500 Sector Fundamentals")
    st.caption("11个GICS板块 · 当前值 vs 过去5个完整财年平均 · 标准板块 + Real Estate / Financials 专属指标")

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
        "5Y Avg 为最近最多5个完整财年的板块年度比率算术平均（自动剔除覆盖率不足的半年度/残缺财年）。"
        "P/E 使用TTM口径，因为免费公开数据无法稳定获得5年历史 forward-consensus P/E。"
    )

    metric_name = st.selectbox("跨板块比较指标", list(METRICS.keys()), index=0)
    current_col, avg_col, kind = METRICS[metric_name]
    # Industrial/cash-flow metrics naturally exclude Financials (NaN); universal
    # metrics (P/E, P/B, ROE, Dividend Yield, etc.) compare all available sectors.
    if "(Financials)" in metric_name:
        chart_source = summary[summary["sector"].astype(str) == "Financials"]
    elif "(Real Estate)" in metric_name:
        chart_source = summary[summary["sector"].astype(str) == "Real Estate"]
    elif current_col in {"ev_ebitda", "fcf_yield", "net_debt_ebitda", "cfo_margin", "capex_cfo", "fcf_margin", "roic", "ebitda_margin"}:
        chart_source = standard_summary
    else:
        chart_source = summary

    plot_cols = [c for c in ["sector", current_col, avg_col] if c in chart_source.columns]
    plot_df = chart_source[plot_cols].copy()
    plot_df["sector"] = plot_df["sector"].astype(str)
    if current_col in plot_df.columns and avg_col in plot_df.columns:
        plot_df = plot_df.dropna(how="all", subset=[current_col, avg_col])

    if not plot_df.empty and current_col in plot_df.columns:
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=plot_df["sector"],
                y=plot_df[current_col],
                name="Current",
                marker=dict(color=_CHART_PRIMARY),
            )
        )
        if avg_col in plot_df.columns:
            fig.add_trace(
                go.Bar(
                    x=plot_df["sector"],
                    y=plot_df[avg_col],
                    name="5Y Avg",
                    marker=dict(
                        color=_CHART_BENCHMARK_FILL,
                        line=dict(color=_CHART_BENCHMARK_LINE, width=1),
                    ),
                )
            )
        fig.update_layout(barmode="group", bargap=0.22, bargroupgap=0.08)
        _style_fundamental_chart(
            fig,
            height=430,
            yaxis_title=metric_name,
            tick_format=".0%" if kind == "%" else None,
            showlegend=True,
            tickangle=-25 if len(plot_df) > 4 else 0,
            bottom_margin=100 if len(plot_df) > 4 else 44,
        )
        st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})

    tab_all, tab_val, tab_cf, tab_bs, tab_hist = st.tabs(
        ["总览", "估值", "现金流", "杠杆与回报", "历史回溯"]
    )

    with tab_all:
        overview = build_overview_table(summary, standard_summary)
        st.dataframe(
            style_overview(overview),
            use_container_width=True,
            hide_index=True,
            height=560,
        )
        bank_reg = meta.get("financials_bank_regulatory", {}) if isinstance(meta, dict) else {}
        bank_date = bank_reg.get("report_date") or "—"
        bank_matched = bank_reg.get("matched_count", 0)
        bank_candidates = bank_reg.get("candidate_count", 0)
        st.caption(
            "Utilities 后直接接 Real Estate 指标行/数据行，再接 Financials 指标行/数据行；"
            "所有 5Y Avg 列使用半透明灰底与弱化字体区分（自适应深/浅色主题）。"
            "Real Estate 的 FFO 当前仍为公开财报推导 proxy，并非正式 NAREIT FFO/AFFO；P/NAV 继续显示“—”。"
        )
        st.caption(
            f"Financials 的 NIM / NPL Ratio / CET1 Ratio 来自 FDIC BankFind Suite（显式 CERT 精确映射并去重），"
            f"覆盖具有 FDIC 银行主体的银行类成分股（{bank_matched}/{bank_candidates}），"
            f"最新监管数据期：{bank_date}。NIM 与 CET1 按资产加权，NPL 按 Gross Loans 加权；"
            "这三个指标的 5Y Avg 为最近最多20个季度的板块银行子集序列平均。"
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

    with tab_hist:
        hist_mode = st.radio(
            "历史维度",
            ["年度财报历史 (5Y)", "FDIC 银行监管季度历史", "截面快照回溯"],
            horizontal=True,
            key="fund_hist_mode",
        )

        if hist_mode == "年度财报历史 (5Y)":
            if history.empty:
                st.info("暂无年度历史明细。")
            else:
                selected_sector = st.selectbox(
                    "板块",
                    SECTOR_ORDER,
                    index=0,
                    key="fund_hist_sector",
                )
                hist_metric = st.selectbox(
                    "历史指标",
                    list(METRICS.keys()),
                    index=0,
                    key="fund_hist_metric",
                )
                hist_col, _, hist_kind = METRICS[hist_metric]
                if hist_col not in history.columns:
                    h = pd.DataFrame(columns=["year", hist_col])
                else:
                    h = (
                        history.loc[
                            history["sector"] == selected_sector,
                            ["year", hist_col],
                        ]
                        .dropna()
                        .sort_values("year")
                    )
                if h.empty:
                    st.info(f"{selected_sector} 暂无 {hist_metric} 可用历史数据。")
                else:
                    line = go.Figure(
                        go.Scatter(
                            x=h["year"].astype(str),
                            y=h[hist_col],
                            mode="lines+markers",
                            name=hist_metric,
                            line=dict(color=_CHART_LINE, width=2.4),
                            marker=dict(size=7, color=_CHART_LINE),
                            fill="tozeroy",
                            fillcolor=_CHART_LINE_FILL,
                        )
                    )
                    _style_fundamental_chart(
                        line,
                        height=380,
                        yaxis_title=hist_metric,
                        xaxis_title="Fiscal year",
                        tick_format=".0%" if hist_kind == "%" else None,
                        showlegend=False,
                    )
                    st.plotly_chart(line, use_container_width=True, config={"displaylogo": False})

        elif hist_mode == "FDIC 银行监管季度历史":
            if bank_history.empty:
                st.info("FDIC 银行季度历史文件尚未生成，将在下次基本面更新任务运行后自动填充。")
            else:
                bh = bank_history.copy().sort_values("report_date")
                reg_metric = st.selectbox(
                    "银行监管指标",
                    [("NIM (Net Interest Margin)", "nim"), ("NPL Ratio", "npl_ratio"), ("CET1 Ratio", "cet1_ratio")],
                    format_func=lambda x: x[0],
                    key="fund_bank_reg_metric",
                )
                label, col = reg_metric
                if col in bh.columns and bh[col].notna().any():
                    fig_b = go.Figure(
                        go.Scatter(
                            x=bh["report_date"].astype(str),
                            y=pd.to_numeric(bh[col], errors="coerce"),
                            mode="lines+markers",
                            name=label,
                            line=dict(color=_CHART_LINE, width=2.4),
                            marker=dict(size=6, color=_CHART_LINE),
                            fill="tozeroy",
                            fillcolor=_CHART_LINE_FILL,
                        )
                    )
                    _style_fundamental_chart(
                        fig_b,
                        height=380,
                        yaxis_title=label,
                        xaxis_title="FDIC Call Report Date",
                        tick_format=".2%",
                        showlegend=False,
                    )
                    st.plotly_chart(fig_b, use_container_width=True, config={"displaylogo": False})
                    bh_view = bh.copy()
                    st.dataframe(
                        bh_view.style.format(
                            {"nim": "{:.2%}", "npl_ratio": "{:.2%}", "cet1_ratio": "{:.2%}"},
                            na_rep="—",
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("暂无可用银行监管季度序列。")

        else:
            if snapshots.empty:
                st.info("截面快照回溯表尚未生成，每次基本面任务运行会自动按日期追加记录。")
            else:
                snap_sector = st.selectbox(
                    "板块",
                    SECTOR_ORDER,
                    index=0,
                    key="fund_snap_sector",
                )
                snap_metric = st.selectbox(
                    "回溯指标",
                    list(METRICS.keys()),
                    index=0,
                    key="fund_snap_metric",
                )
                snap_col, _, snap_kind = METRICS[snap_metric]
                s_df = snapshots.loc[snapshots["sector"].astype(str) == snap_sector].sort_values("as_of")
                if snap_col not in s_df.columns or s_df[snap_col].dropna().empty:
                    st.info(f"{snap_sector} 暂无 {snap_metric} 截面快照记录。")
                else:
                    fig_s = go.Figure(
                        go.Scatter(
                            x=s_df["as_of"].astype(str),
                            y=pd.to_numeric(s_df[snap_col], errors="coerce"),
                            mode="lines+markers",
                            name=snap_metric,
                            line=dict(color=_CHART_LINE, width=2.4),
                            marker=dict(size=7, color=_CHART_LINE),
                            fill="tozeroy",
                            fillcolor=_CHART_LINE_FILL,
                        )
                    )
                    _style_fundamental_chart(
                        fig_s,
                        height=360,
                        yaxis_title=snap_metric,
                        xaxis_title="Snapshot Date",
                        tick_format=".1%" if snap_kind == "%" else None,
                        showlegend=False,
                    )
                    st.plotly_chart(fig_s, use_container_width=True, config={"displaylogo": False})
                    st.caption(f"当前已累计 {snapshots['as_of'].nunique()} 个日期截面快照，可用于追踪估值与基本面随时间的变化。")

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
    - **历史回溯**：每次定时运行自动将当日截面幂等追加至 `sp500_sector_fundamentals_snapshots.csv`，并将 20 季度 FDIC 银行监管指标保存至 `financials_bank_regulatory_history.csv`。
            """
        )
    
