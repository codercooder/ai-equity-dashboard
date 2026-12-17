from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SUMMARY_PATH = DATA_DIR / "sp500_sector_fundamentals.csv"
HISTORY_PATH = DATA_DIR / "sp500_sector_fundamentals_history.csv"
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


@st.cache_data(ttl=300, show_spinner=False)
def load_data():
    if not SUMMARY_PATH.exists():
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {}
    summary = pd.read_csv(SUMMARY_PATH)
    history = pd.read_csv(HISTORY_PATH) if HISTORY_PATH.exists() else pd.DataFrame()
    bank_history = pd.read_csv(BANK_HISTORY_PATH) if BANK_HISTORY_PATH.exists() else pd.DataFrame()
    meta = {}
    if META_PATH.exists():
        try:
            meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    return summary, history, bank_history, meta


def fmt_metric(value, kind: str) -> str:
    if value is None or pd.isna(value):
        return "—"
    if kind == "%":
        return f"{value:.1%}"
    if kind == "coverage":
        return f"{value:.0%}"
    return f"{value:.1f}x"


def _metric_applies(scope: str, sector: str) -> bool:
    if scope == "all":
        return True
    if scope == "standard":
        return sector not in {"Real Estate", "Financials"}
    if scope in {"financials", "financials_bank"}:
        return sector == "Financials"
    if scope == "real_estate":
        return sector == "Real Estate"
    return False


def _history_range(history: pd.DataFrame, bank_history: pd.DataFrame, sector: str, field: str):
    source = history
    if sector == "Financials" and field in {"nim", "npl_ratio", "cet1_ratio"}:
        source = bank_history
        if source is None or source.empty or field not in source.columns:
            return None
        work = source.copy()
        work["_date"] = pd.to_datetime(work.get("report_date"), errors="coerce")
        work = work.dropna(subset=["_date"]).sort_values("_date")
        if work.empty:
            return None
        cutoff = work["_date"].max() - pd.DateOffset(years=5)
        values = pd.to_numeric(work.loc[work["_date"] >= cutoff, field], errors="coerce")
    else:
        if source is None or source.empty or field not in source.columns or "sector" not in source.columns:
            return None
        work = source.loc[source["sector"].astype(str) == sector].copy()
        if "year" in work.columns:
            work["_year"] = pd.to_numeric(work["year"], errors="coerce")
            max_year = work["_year"].max()
            if pd.notna(max_year):
                work = work.loc[work["_year"] >= max_year - 4]
        values = pd.to_numeric(work[field], errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty:
        return None
    return float(values.min()), float(values.max()), float(values.mean()), int(values.count())


def _range_cell(current, history_range, kind: str) -> str:
    if current is None or pd.isna(current):
        return '<div class="sf-cell-empty">—</div>'
    current = float(current)
    current_text = fmt_metric(current, kind)
    if history_range is None:
        return (
            '<div class="sf-cell">'
            f'<div class="sf-head"><span class="sf-current">{current_text}</span></div>'
            '<div class="sf-no-history">暂无5年历史</div>'
            '</div>'
        )

    low, high, avg, count = history_range
    scale_low = min(low, current)
    scale_high = max(high, current)
    span = scale_high - scale_low

    if not np.isfinite(span) or span <= 1e-12:
        x_low, x_high, x_avg, x_cur = 14.0, 122.0, 68.0, 68.0
    else:
        x_low = 14.0 + 108.0 * (low - scale_low) / span
        x_high = 14.0 + 108.0 * (high - scale_low) / span
        x_avg = 14.0 + 108.0 * (avg - scale_low) / span
        x_cur = 14.0 + 108.0 * (current - scale_low) / span

    # Dashed extension line whenever current breaks below 5Y low or above 5Y high
    ext_line = ""
    pos_note = "位于5Y区间内"
    if current < low - 1e-12:
        ext_line = (
            f'<line x1="{x_cur:.1f}" y1="11" x2="{x_low:.1f}" y2="11" '
            'stroke="#38BDF8" stroke-width="1.6" stroke-dasharray="3,2" opacity="0.85"/>'
        )
        pos_note = "低于5Y最低"
    elif current > high + 1e-12:
        ext_line = (
            f'<line x1="{x_high:.1f}" y1="11" x2="{x_cur:.1f}" y2="11" '
            'stroke="#38BDF8" stroke-width="1.6" stroke-dasharray="3,2" opacity="0.85"/>'
        )
        pos_note = "高于5Y最高"

    # Compact vs-5Y-avg badge beside current value
    badge_html = ""
    diff_tip = ""
    if np.isfinite(avg) and abs(avg) > 1e-6:
        if kind == "%":
            delta_pp = (current - avg) * 100.0
            badge_txt = f"{delta_pp:+.1f}pp"
            diff_tip = f"（较5Y均值 {delta_pp:+.1f}pp）"
        else:
            rel = current / abs(avg) - 1.0
            badge_txt = f"{rel * 100.0:+.0f}%"
            diff_tip = f"（较5Y均值 {rel:+.1%}）"
        badge_cls = "sf-badge-out" if pos_note != "位于5Y区间内" else "sf-badge"
        badge_html = f'<span class="{badge_cls}">{badge_txt}</span>'

    # Orange diamond centered at x_avg
    diamond = f"{x_avg:.1f},6.4 {x_avg + 4.2:.1f},11.0 {x_avg:.1f},15.6 {x_avg - 4.2:.1f},11.0"

    svg = (
        '<svg class="sf-range" viewBox="0 0 136 22" role="img" '
        'aria-label="Current value vs 5-year range">'
        '<line x1="8" y1="11" x2="128" y2="11" stroke="rgba(148,163,184,0.16)" stroke-width="2" stroke-linecap="round"/>'
        f'{ext_line}'
        f'<line x1="{x_low:.1f}" y1="11" x2="{x_high:.1f}" y2="11" stroke="#94A3B8" stroke-width="3.0" stroke-linecap="round"/>'
        f'<line x1="{x_low:.1f}" y1="7" x2="{x_low:.1f}" y2="15" stroke="#CBD5E1" stroke-width="1.6" stroke-linecap="round"/>'
        f'<line x1="{x_high:.1f}" y1="7" x2="{x_high:.1f}" y2="15" stroke="#CBD5E1" stroke-width="1.6" stroke-linecap="round"/>'
        f'<polygon points="{diamond}" fill="#F59E0B" stroke="#0B1220" stroke-width="0.9"/>'
        f'<line x1="{x_cur:.1f}" y1="2.5" x2="{x_cur:.1f}" y2="19.5" stroke="#38BDF8" stroke-width="1.8" stroke-linecap="round"/>'
        f'<circle cx="{x_cur:.1f}" cy="11" r="3.6" fill="#38BDF8" stroke="#0B1220" stroke-width="1.1"/>'
        '</svg>'
    )

    low_text, avg_text, high_text = (fmt_metric(v, kind) for v in (low, avg, high))
    title = (
        f"当前现值: {current_text}{diff_tip} · {pos_note} | "
        f"5Y低: {low_text} | 5Y均: {avg_text} | 5Y高: {high_text} | 观测期数: {count}"
    )
    return (
        f'<div class="sf-cell" title="{title}">'
        f'<div class="sf-head"><span class="sf-current">{current_text}</span>{badge_html}</div>'
        f'{svg}'
        f'<div class="sf-range-labels">'
        f'<span>低 {low_text}</span>'
        f'<span class="sf-avg-lbl">均 {avg_text}</span>'
        f'<span>高 {high_text}</span>'
        f'</div>'
        '</div>'
    )


def render_fundamentals_matrix(summary: pd.DataFrame, history: pd.DataFrame, bank_history: pd.DataFrame) -> None:
    sector_rows = {str(row["sector"]): row for _, row in summary.iterrows()}
    sectors = [s for s in SECTOR_ORDER if s in sector_rows]

    css = """
    <style>
    .sf-legend-bar{
      display:flex;flex-wrap:wrap;align-items:center;gap:18px;
      padding:9px 14px;margin:4px 0 10px 0;
      background:#0F172A;border:1px solid rgba(148,163,184,0.22);border-radius:10px;
      color:#CBD5E1;font-size:12px;line-height:1.4;
    }
    .sf-legend-item{display:inline-flex;align-items:center;gap:6px;white-space:nowrap}
    .sf-dot-cur{width:9px;height:9px;border-radius:50%;background:#38BDF8;display:inline-block;box-shadow:0 0 0 2px rgba(56,189,248,0.25)}
    .sf-dot-avg{width:8px;height:8px;background:#F59E0B;display:inline-block;transform:rotate(45deg)}
    .sf-bar-rng{width:18px;height:3px;border-radius:2px;background:#94A3B8;display:inline-block}
    .sf-bar-ext{width:18px;height:0;border-top:2px dashed #38BDF8;display:inline-block}

    .sf-matrix-wrap{
      overflow-x:auto;max-width:100%;
      background:#0B1220;
      border:1px solid rgba(148,163,184,0.24);
      border-radius:12px;
      box-shadow:0 6px 20px rgba(2,6,23,0.28);
    }
    table.sf-matrix{
      border-collapse:separate;border-spacing:0;width:100%;
      min-width:1720px;font-size:12px;color:#E2E8F0;background:#0B1220;
    }
    .sf-matrix th,.sf-matrix td{
      padding:9px 8px;
      border-bottom:1px solid rgba(148,163,184,0.14);
      border-right:1px solid rgba(148,163,184,0.10);
      text-align:center;vertical-align:middle;
    }
    .sf-matrix thead th{
      position:sticky;top:0;z-index:2;
      background:#162032;color:#F8FAFC;
      font-weight:700;font-size:12px;line-height:1.3;
      padding:11px 8px;min-width:144px;
      border-bottom:1px solid rgba(148,163,184,0.28);
    }
    .sf-matrix th.sf-metric{
      position:sticky;left:0;z-index:3;text-align:left;
      min-width:166px;width:166px;padding-left:14px;
      background:#162032;color:#F8FAFC;
      border-right:1px solid rgba(148,163,184,0.28);
    }
    .sf-matrix td.sf-metric{
      position:sticky;left:0;z-index:1;text-align:left;
      padding-left:14px;font-weight:650;color:#E2E8F0;
      background:#111B2E;white-space:nowrap;
      border-right:1px solid rgba(148,163,184,0.22);
    }
    .sf-matrix tbody tr.sf-data-row:nth-child(even) td:not(.sf-metric){background:#0E1627}
    .sf-matrix tbody tr.sf-data-row:nth-child(odd) td:not(.sf-metric){background:#0B1220}
    .sf-matrix tbody tr.sf-data-row:hover td:not(.sf-metric){background:rgba(56,189,248,0.08)}
    .sf-matrix tbody tr.sf-data-row:hover td.sf-metric{background:#16243D;color:#FFFFFF}

    .sf-matrix tr.sf-group td{
      background:linear-gradient(90deg, rgba(59,130,246,0.26) 0%, rgba(30,41,59,0.85) 55%, rgba(15,23,42,0.95) 100%);
      color:#93C5FD;font-weight:700;font-size:12px;letter-spacing:0.03em;
      text-align:left;padding:8px 14px;
      border-left:3px solid #3B82F6;
      border-bottom:1px solid rgba(59,130,246,0.28);
    }
    .sf-cell{min-width:128px;padding:1px 2px}
    .sf-head{display:flex;align-items:baseline;justify-content:center;gap:5px;margin-bottom:2px}
    .sf-current{font-size:13px;font-weight:750;color:#38BDF8;font-variant-numeric:tabular-nums;letter-spacing:-0.01em}
    .sf-badge{
      font-size:9.5px;font-weight:650;color:#94A3B8;
      background:rgba(148,163,184,0.14);padding:0 4px;border-radius:4px;
      font-variant-numeric:tabular-nums;
    }
    .sf-badge-out{
      font-size:9.5px;font-weight:700;color:#7DD3FC;
      background:rgba(56,189,248,0.16);border:1px solid rgba(56,189,248,0.32);
      padding:0 4px;border-radius:4px;font-variant-numeric:tabular-nums;
    }
    .sf-range{display:block;width:100%;height:22px;overflow:visible}
    .sf-range-labels{
      display:flex;justify-content:space-between;gap:4px;margin-top:1px;
      font-size:9px;line-height:1.25;color:#94A3B8;
      font-variant-numeric:tabular-nums;white-space:nowrap;
    }
    .sf-avg-lbl{color:#FBBF24;font-weight:650}
    .sf-cell-empty{color:#475569;font-size:12px}
    .sf-no-history{font-size:9.5px;color:#64748B;margin-top:2px}
    </style>
    """

    legend_html = (
        '<div class="sf-legend-bar">'
        '<span class="sf-legend-item"><span class="sf-dot-cur"></span><b style="color:#38BDF8">蓝色数字 / 圆点</b> = 当前现值（旁注为较 5Y 均值偏离）</span>'
        '<span class="sf-legend-item"><span class="sf-dot-avg"></span><b style="color:#FBBF24">橙色菱形 / 均</b> = 5Y 均值</span>'
        '<span class="sf-legend-item"><span class="sf-bar-rng"></span><span>灰色实线（低 ~ 高）= 过去 5 年完整财年区间</span></span>'
        '<span class="sf-legend-item"><span class="sf-bar-ext"></span><span>蓝色虚线 = 当前值突破/低于 5Y 历史区间</span></span>'
        '</div>'
    )

    parts = [
        css,
        legend_html,
        '<div class="sf-matrix-wrap"><table class="sf-matrix"><thead><tr><th class="sf-metric">指标 / 行业</th>',
    ]
    parts.extend(f"<th>{sector}</th>" for sector in sectors)
    parts.append("</tr></thead><tbody>")

    for group_name, specs in MATRIX_METRIC_GROUPS:
        parts.append(f'<tr class="sf-group"><td colspan="{len(sectors) + 1}">{group_name}</td></tr>')
        for label, field, kind, scope in specs:
            parts.append(f'<tr class="sf-data-row"><td class="sf-metric">{label}</td>')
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


def render_sector_fundamentals() -> None:
    summary, history, bank_history, meta = load_data()

    st.title("S&P 500 Sector Fundamentals")
    st.caption("11 个 GICS 板块 · 当前现值 vs 过去 5 年历史区间与均值 · 标准板块 + Real Estate / Financials 专属指标")

    if summary.empty:
        st.warning(
            "板块基本面数据快照尚未生成。代码已支持由 GitHub Action 自动构建；"
            "首次数据任务完成后，本页会自动显示结果。"
        )
        return

    summary["sector"] = pd.Categorical(summary["sector"], categories=SECTOR_ORDER, ordered=True)
    summary = summary.sort_values("sector").reset_index(drop=True)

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

    render_fundamentals_matrix(summary, history, bank_history)

    bank_reg = meta.get("financials_bank_regulatory", {}) if isinstance(meta, dict) else {}
    bank_date = bank_reg.get("report_date") or "—"
    bank_matched = bank_reg.get("matched_count", 0)
    bank_candidates = bank_reg.get("candidate_count", 0)
    st.caption(
        f"悬停任意单元格可查看精确现值、较 5Y 均值偏离度、历史低/均/高及观测期数。"
        f"Financials 的 NIM / NPL / CET1 来自 FDIC BankFind Suite（覆盖 {bank_matched}/{bank_candidates}，最新监管期 {bank_date}）；"
        f"Real Estate 的 FFO 为公开财报推导 proxy，P/NAV 如无可靠数据则留空。"
    )

    with st.expander("方法与数据质量说明"):
        st.markdown(
            f"""
    - **数据源**：{source_note}。
    - **Universe**：当前 S&P 500 成分股及其 GICS Sector；历史部分为 current-constituent backcast，存在 survivorship bias。
    - **完整财年门控**：年度历史与 5Y 区间仅纳入市值权重覆盖 ≥ 70% 且成分股覆盖 ≥ 50% 的完整财年，自动剔除尚未出完年报的半年度/少数非自然年样本。
    - **P/E (TTM)**：现值 = 当前板块总市值 / 板块 TTM 总净利润；5Y 区间与均值为最近最多 5 个完整财年的板块年度 P/E（若现值低于 5Y 最低或高于 5Y 最高，图上会以蓝色虚线向区间外延伸）。
    - **EV/EBITDA**：EV = Market Cap + Total Debt - Cash。
    - **FCF**：Operating Cash Flow - Capex；Capex 按现金流出绝对值处理。
    - **ROIC**：NOPAT / Invested Capital（Total Debt + Equity - Cash 口径）。
    - **Financials 专属指标**：P/B、P/TBV、ROE、ROA、Net Margin、ROTCE、Equity/Assets、Assets/Equity，以及来自 FDIC 20 季度监管序列的 NIM / NPL Ratio / CET1 Ratio。
    - **Real Estate 专属指标**：P/B、P/FFO Proxy、FFO Yield Proxy、Debt/Assets、Interest Coverage；FFO Proxy = Net Income + D&A，不等同于正式 NAREIT FFO/AFFO。
            """
        )
