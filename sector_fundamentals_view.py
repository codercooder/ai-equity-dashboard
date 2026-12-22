from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SUMMARY_PATH = DATA_DIR / "sp500_sector_fundamentals.csv"
HISTORY_PATH = DATA_DIR / "sp500_sector_fundamentals_history.csv"
SNAPSHOTS_PATH = DATA_DIR / "sp500_sector_fundamentals_snapshots.csv"
FORWARD_PE_SEED_PATH = DATA_DIR / "sp500_sector_forward_pe_seed.csv"
LONG_HISTORY_PATH = DATA_DIR / "sp500_sector_10y_history.csv"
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
        ("P/E (TTM)", "pe_ttm", "x", "all"),
        ("Forward P/E", "forward_pe", "x", "all"),
        ("PEG", "peg_ratio", "x", "all"),
        ("ERP (vs 10Y)", "erp_10y", "%", "all"),
        ("EV / Sales", "ev_sales", "x", "standard"),
        ("EV / EBIT", "ev_ebit", "x", "standard"),
        ("EV / EBITDA", "ev_ebitda", "x", "standard"),
        ("EV / FCF", "ev_fcf", "x", "standard"),
        ("FCF Yield", "fcf_yield", "%", "standard"),
        ("P/B", "p_book", "x", "all"),
        ("P/TBV", "p_tbv", "x", "financials"),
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
        ("Net Buyback Yield", "net_buyback_yield", "%", "all"),
        ("Shareholder Yield", "shareholder_yield", "%", "all"),
        ("FFO Yield", "ffo_proxy_yield", "%", "real_estate"),
    ]),
]


def _data_stamp() -> tuple[int, ...]:
    """Return mtime_ns tuple of local data files so Streamlit cache auto-invalidates on CSV updates."""
    return tuple(
        p.stat().st_mtime_ns if p.exists() else 0
        for p in (
            SUMMARY_PATH,
            HISTORY_PATH,
            SNAPSHOTS_PATH,
            FORWARD_PE_SEED_PATH,
            LONG_HISTORY_PATH,
            BANK_HISTORY_PATH,
            META_PATH,
        )
    )


@st.cache_data(ttl=300, show_spinner=False)
def _load_data_cached(_stamp: tuple[int, ...]):
    if not SUMMARY_PATH.exists():
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {}
    summary = pd.read_csv(SUMMARY_PATH)
    history = pd.read_csv(HISTORY_PATH) if HISTORY_PATH.exists() else pd.DataFrame()
    bank_history = pd.read_csv(BANK_HISTORY_PATH) if BANK_HISTORY_PATH.exists() else pd.DataFrame()
    long_history = pd.read_csv(LONG_HISTORY_PATH) if LONG_HISTORY_PATH.exists() else pd.DataFrame()
    snapshots = pd.read_csv(SNAPSHOTS_PATH) if SNAPSHOTS_PATH.exists() else pd.DataFrame()
    if FORWARD_PE_SEED_PATH.exists():
        try:
            seed = pd.read_csv(FORWARD_PE_SEED_PATH)
            if not seed.empty and {"as_of", "sector"}.issubset(seed.columns):
                seed = seed.drop_duplicates(subset=["as_of", "sector"], keep="last")
                if snapshots.empty or not {"as_of", "sector"}.issubset(snapshots.columns):
                    snapshots = seed.sort_values(["as_of", "sector"]).reset_index(drop=True)
                else:
                    snapshots = snapshots.drop_duplicates(subset=["as_of", "sector"], keep="last")
                    snapshots = (
                        snapshots.set_index(["as_of", "sector"])
                        .combine_first(seed.set_index(["as_of", "sector"]))
                        .reset_index()
                        .sort_values(["as_of", "sector"])
                        .reset_index(drop=True)
                    )
        except Exception:
            pass
    meta = {}
    if META_PATH.exists():
        try:
            meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    return summary, history, bank_history, snapshots, long_history, meta


def load_data():
    return _load_data_cached(_data_stamp())


def _detect_theme_class() -> str:
    """Detect active Streamlit theme ('dark' / 'light') with safe OS-preference fallback."""
    try:
        ctx_theme = getattr(getattr(st, "context", None), "theme", None)
        t_type = getattr(ctx_theme, "type", None)
        if isinstance(t_type, str):
            low = t_type.strip().lower()
            if low == "dark":
                return "sf-theme-dark"
            if low == "light":
                return "sf-theme-light"
    except Exception:
        pass
    try:
        base = st.get_option("theme.base")
        if isinstance(base, str):
            low = base.strip().lower()
            if low == "dark":
                return "sf-theme-dark"
            if low == "light":
                return "sf-theme-light"
    except Exception:
        pass
    return "sf-theme-auto"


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


def _history_range(
    history: pd.DataFrame,
    bank_history: pd.DataFrame,
    sector: str,
    field: str,
    snapshots: pd.DataFrame | None = None,
):
    if field in {"forward_pe", "peg_ratio"}:
        if snapshots is None or snapshots.empty or field not in snapshots.columns or "sector" not in snapshots.columns:
            return None
        work = snapshots.loc[snapshots["sector"].astype(str) == sector].copy()
        if "as_of" in work.columns:
            work["_date"] = pd.to_datetime(work["as_of"], errors="coerce")
            work = work.dropna(subset=["_date"]).sort_values("_date").drop_duplicates(subset=["_date"], keep="last")
            if not work.empty:
                cutoff = work["_date"].max() - pd.DateOffset(years=5)
                work = work.loc[work["_date"] >= cutoff]
        values = pd.to_numeric(work[field], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if len(values) < 2:
            return None
        return float(values.min()), float(values.max()), float(values.mean()), int(values.count())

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


def _box_for_label(cx: float, width: float, lo: float = 1.5, hi: float = 158.5) -> tuple[float, float, float]:
    """Clamp a centered label box of given width within [lo, hi] and return (left, right, center_x)."""
    half = width / 2.0
    if cx - half < lo:
        cx = lo + half
    elif cx + half > hi:
        cx = hi - half
    return cx - half, cx + half, cx


def _range_cell(current, history_range, kind: str, extra_tip: str = "") -> str:
    if current is None or pd.isna(current):
        return '<div class="sf-cell-empty">—</div>'
    current = float(current)
    current_text = fmt_metric(current, kind)
    if history_range is None:
        tip = f"当前现值: {current_text}{extra_tip} · 历史区间随定期快照自动积累"
        return (
            f'<div class="sf-cell sf-cell-single" title="{tip}">'
            f'<span class="sf-current">{current_text}</span>'
            '</div>'
        )

    low, high, avg, count = history_range
    scale_low = min(low, current)
    scale_high = max(high, current)
    span = scale_high - scale_low

    x_min, x_max = 8.0, 152.0
    if not np.isfinite(span) or span <= 1e-12:
        x_low, x_high, x_avg, x_cur = 20.0, 140.0, 80.0, 80.0
    else:
        x_low = x_min + (x_max - x_min) * (low - scale_low) / span
        x_high = x_min + (x_max - x_min) * (high - scale_low) / span
        x_avg = x_min + (x_max - x_min) * (avg - scale_low) / span
        x_cur = x_min + (x_max - x_min) * (current - scale_low) / span

    # Dashed extension line whenever current breaks below 5Y low or above 5Y high
    ext_line = ""
    pos_note = "位于5Y区间内"
    if current < low - 1e-12:
        ext_line = (
            f'<line x1="{x_cur:.1f}" y1="31.5" x2="{x_low:.1f}" y2="31.5" '
            'stroke="var(--sf-cur)" stroke-width="2.1" stroke-dasharray="3.0,2.0" opacity="0.9"/>'
        )
        pos_note = "低于5Y最低"
    elif current > high + 1e-12:
        ext_line = (
            f'<line x1="{x_high:.1f}" y1="31.5" x2="{x_cur:.1f}" y2="31.5" '
            'stroke="var(--sf-cur)" stroke-width="2.1" stroke-dasharray="3.0,2.0" opacity="0.9"/>'
        )
        pos_note = "高于5Y最高"

    low_text, avg_text, high_text = (fmt_metric(v, kind) for v in (low, avg, high))

    diff_tip = ""
    if np.isfinite(avg) and abs(avg) > 1e-6:
        if kind == "%":
            delta_pp = (current - avg) * 100.0
            diff_tip = f"（较5Y均值 {delta_pp:+.1f}pp）"
        else:
            rel = current / abs(avg) - 1.0
            diff_tip = f"（较5Y均值 {rel:+.1%}）"

    # Geometrically aligned SVG labels in tall 160x60 (2.67:1) canvas for maximum legibility:
    # - Current (top lane, 18.0): flush start/end near edges, centered over x_cur in middle
    # - Low (bottom lane, 14.6): flush start near left edge, centered directly at x_low otherwise
    # - High (bottom lane, 14.6): right-aligned (text-anchor="end") directly to x_high
    # - Avg (amber, 14.8): bottom lane at x_avg if clear, else top lane at/beside x_avg
    w_cur = len(current_text) * 10.6 + 2.6
    w_low = len(low_text) * 8.6 + 2.2
    w_high = len(high_text) * 8.6 + 2.2
    w_avg = len(avg_text) * 8.8 + 2.2

    if x_cur <= 22.0:
        cur_anchor = "start"
        cur_tx = max(1.5, x_cur - 5.0)
        cur_l, cur_r = cur_tx, cur_tx + w_cur
    elif x_cur >= 138.0:
        cur_anchor = "end"
        cur_tx = min(158.5, x_cur + 5.0)
        cur_l, cur_r = cur_tx - w_cur, cur_tx
    else:
        cur_anchor = "middle"
        cur_l, cur_r, cur_tx = _box_for_label(x_cur, w_cur)

    # Low label anchored tightly to x_low
    if x_low <= 20.0:
        low_anchor = "start"
        low_tx = max(1.5, x_low - 5.0)
        low_l, low_r = low_tx, low_tx + w_low
    else:
        low_anchor = "middle"
        low_l, low_r, low_tx = _box_for_label(x_low, w_low)

    # High label always right-aligned to x_high (or flush right at the right edge)
    high_anchor = "end"
    high_pad = 5.0 if x_high >= 140.0 else 2.0
    high_tx = min(158.5, max(1.5 + w_high, x_high + high_pad))
    high_l, high_r = high_tx - w_high, high_tx

    # If [x_low..x_high] is super tight, resolve cleanly without ever overlapping
    if low_r + 2.0 > high_l:
        if high_l - 2.0 - w_low >= 1.5:
            low_anchor = "end"
            low_tx = high_l - 2.0
            low_l, low_r = low_tx - w_low, low_tx
        else:
            low_anchor = "start"
            low_tx = 1.5
            low_l, low_r = low_tx, low_tx + w_low
            high_anchor = "start"
            high_tx = min(158.5 - w_high, low_r + 2.5)
            high_l, high_r = high_tx, high_tx + w_high

    # Avg label tightly centered at x_avg: bottom lane first, then top lane (nudged if next to cur)
    avg_l, avg_r, avg_tx = _box_for_label(x_avg, w_avg)
    avg_svg_text = ""
    if avg_l >= low_r + 1.8 and avg_r <= high_l - 1.8:
        avg_svg_text = (
            f'<text x="{avg_tx:.1f}" y="56.5" text-anchor="middle" '
            f'fill="var(--sf-avg-lbl)" font-size="14.8" font-weight="750" letter-spacing="-0.25">{avg_text}</text>'
        )
    elif (avg_r <= cur_l - 2.5) or (avg_l >= cur_r + 2.5):
        avg_svg_text = (
            f'<text x="{avg_tx:.1f}" y="16.0" text-anchor="middle" '
            f'fill="var(--sf-avg-lbl)" font-size="14.8" font-weight="750" letter-spacing="-0.25">{avg_text}</text>'
        )
    else:
        right_l = cur_r + 2.5
        left_r = cur_l - 2.5
        can_right = right_l + w_avg <= 158.5
        can_left = left_r - w_avg >= 1.5
        if can_right and (not can_left or x_avg >= x_cur):
            avg_svg_text = (
                f'<text x="{right_l:.1f}" y="16.0" text-anchor="start" '
                f'fill="var(--sf-avg-lbl)" font-size="14.8" font-weight="750" letter-spacing="-0.25">{avg_text}</text>'
            )
        elif can_left:
            avg_svg_text = (
                f'<text x="{left_r:.1f}" y="16.0" text-anchor="end" '
                f'fill="var(--sf-avg-lbl)" font-size="14.8" font-weight="750" letter-spacing="-0.25">{avg_text}</text>'
            )

    diamond = f"{x_avg:.1f},26.7 {x_avg + 4.8:.1f},31.5 {x_avg:.1f},36.3 {x_avg - 4.8:.1f},31.5"

    svg = (
        '<svg class="sf-range" viewBox="0 0 160 60" role="img" '
        'aria-label="Current value vs 5-year range">'
        # Top lane: bold blue current value directly above blue dot
        f'<text x="{cur_tx:.1f}" y="16.0" text-anchor="{cur_anchor}" '
        f'fill="var(--sf-cur)" font-size="18.0" font-weight="800" letter-spacing="-0.3">{current_text}</text>'
        # Track rail, optional dashed out-of-range extension, solid 5Y range bar
        '<line x1="5" y1="31.5" x2="155" y2="31.5" stroke="var(--sf-rail)" stroke-width="2.1" stroke-linecap="round"/>'
        f'{ext_line}'
        f'<line x1="{x_low:.1f}" y1="31.5" x2="{x_high:.1f}" y2="31.5" stroke="var(--sf-rng-bar)" stroke-width="3.6" stroke-linecap="round"/>'
        f'<line x1="{x_low:.1f}" y1="26.8" x2="{x_low:.1f}" y2="36.2" stroke="var(--sf-rng-tick)" stroke-width="2.0" stroke-linecap="round"/>'
        f'<line x1="{x_high:.1f}" y1="26.8" x2="{x_high:.1f}" y2="36.2" stroke="var(--sf-rng-tick)" stroke-width="2.0" stroke-linecap="round"/>'
        # Orange 5Y avg diamond
        f'<polygon points="{diamond}" fill="var(--sf-avg)" stroke="var(--sf-halo)" stroke-width="1.0"/>'
        # Sky-blue current marker
        f'<line x1="{x_cur:.1f}" y1="22.5" x2="{x_cur:.1f}" y2="40.5" stroke="var(--sf-cur)" stroke-width="2.2" stroke-linecap="round"/>'
        f'<circle cx="{x_cur:.1f}" cy="31.5" r="4.2" fill="var(--sf-cur)" stroke="var(--sf-halo)" stroke-width="1.1"/>'
        # Bottom lane: low snugly at x_low, high right-aligned to x_high
        f'<text x="{low_tx:.1f}" y="56.5" text-anchor="{low_anchor}" '
        f'fill="var(--sf-lbl)" font-size="14.6" font-weight="700" letter-spacing="-0.25">{low_text}</text>'
        f'<text x="{high_tx:.1f}" y="56.5" text-anchor="{high_anchor}" '
        f'fill="var(--sf-lbl)" font-size="14.6" font-weight="700" letter-spacing="-0.25">{high_text}</text>'
        f'{avg_svg_text}'
        '</svg>'
    )

    title = (
        f"当前现值: {current_text}{diff_tip}{extra_tip} · {pos_note} | "
        f"5Y低: {low_text} | 5Y均: {avg_text} | 5Y高: {high_text} | 观测期数: {count}"
    )
    return f'<div class="sf-cell" title="{html.escape(title, quote=True)}">{svg}</div>'


def _fmt_usd_b(val_b) -> str:
    if val_b is None or pd.isna(val_b):
        return "—"
    v = float(val_b)
    if not np.isfinite(v):
        return "—"
    if abs(v) >= 1000.0:
        return f"${v / 1000.0:.2f}T"
    return f"${v:.0f}B"


def _parse_year_history(raw_json) -> list[tuple[str, float]]:
    if raw_json is None or (isinstance(raw_json, float) and pd.isna(raw_json)):
        return []
    try:
        obj = json.loads(str(raw_json)) if not isinstance(raw_json, dict) else raw_json
    except Exception:
        return []
    if not isinstance(obj, dict):
        return []
    out = []
    for k, v in obj.items():
        try:
            vf = float(v)
        except Exception:
            continue
        if np.isfinite(vf):
            out.append((str(k), vf))
    out.sort(key=lambda kv: int(kv[0]) if kv[0].isdigit() else kv[0])
    return out


def _merge_year_history(
    long_map: dict[str, float] | None,
    raw_json,
) -> list[tuple[str, float]]:
    """Merge authoritative 10Y backfill history with any newer years from summary JSON."""
    merged: dict[int, float] = {}
    max_long_yr = -1
    if isinstance(long_map, dict):
        for k, v in long_map.items():
            try:
                yr = int(str(k))
                vf = float(v)
            except Exception:
                continue
            if np.isfinite(vf):
                merged[yr] = vf
                if yr > max_long_yr:
                    max_long_yr = yr

    for k, vf in _parse_year_history(raw_json):
        if not k.isdigit():
            continue
        yr = int(k)
        # Keep authoritative 10Y backfill for covered years; layer any newer complete years (2026+) on top
        if yr > max_long_yr or yr not in merged:
            merged[yr] = vf

    return [(str(yr), merged[yr]) for yr in sorted(merged.keys())]


def _overview_pill_cell(
    value,
    pill_cls: str,
    *,
    signed: bool = False,
    hist_avg=None,
    hist_low=None,
    hist_high=None,
    hist_years=None,
    hist_json=None,
    long_year_map: dict[str, float] | None = None,
    header_tip_lines: list[str] | None = None,
    hist_title: str = "历史区间",
) -> str:
    if value is None or pd.isna(value):
        return '<div class="sf-cell-empty">—</div>'
    v = float(value)
    if not np.isfinite(v):
        return '<div class="sf-cell-empty">—</div>'

    fmt_pct = (lambda x: f"{x:+.1%}") if signed else (lambda x: f"{x:.1%}")
    val_text = fmt_pct(v)

    def _opt_f(x):
        if x is None or (isinstance(x, float) and pd.isna(x)):
            return None
        try:
            f = float(x)
            return f if np.isfinite(f) else None
        except Exception:
            return None

    yr_pairs = _merge_year_history(long_year_map, hist_json)
    sub_lines: list[str] = []
    tip_lines = list(header_tip_lines or [])

    if yr_pairs:
        # 5Y window (latest up to 5 years)
        p5 = yr_pairs[-5:]
        vals5 = [x for _, x in p5]
        avg5, lo5, hi5, n5 = float(np.mean(vals5)), float(np.min(vals5)), float(np.max(vals5)), len(vals5)
        span5 = f"{p5[0][0]}–{p5[-1][0]}" if n5 > 1 else p5[0][0]
        sub_lines.append(f'<div class="sf-pill-sub">{n5}Y均 {fmt_pct(avg5)}</div>')
        tip_lines.append(
            f"{hist_title} {n5}Y ({span5}): 低 {fmt_pct(lo5)} | 均 {fmt_pct(avg5)} | 高 {fmt_pct(hi5)}（较均值 {(v - avg5) * 100.0:+.1f}pp）"
        )

        # 10Y window (when > 5 years available, latest up to 10 years)
        if len(yr_pairs) > 5:
            p10 = yr_pairs[-10:]
            vals10 = [x for _, x in p10]
            avg10, lo10, hi10, n10 = float(np.mean(vals10)), float(np.min(vals10)), float(np.max(vals10)), len(vals10)
            span10 = f"{p10[0][0]}–{p10[-1][0]}"
            sub_lines.append(f'<div class="sf-pill-sub sf-pill-sub-10y">{n10}Y均 {fmt_pct(avg10)}</div>')
            tip_lines.append(
                f"{hist_title} {n10}Y ({span10}): 低 {fmt_pct(lo10)} | 均 {fmt_pct(avg10)} | 高 {fmt_pct(hi10)}（较均值 {(v - avg10) * 100.0:+.1f}pp）"
            )

        # Format year-by-year detail neatly in chunks of 5 years
        recent_all = yr_pairs[-10:]
        for start_i in range(0, len(recent_all), 5):
            chunk = recent_all[start_i : start_i + 5]
            prefix = "逐年明细: " if start_i == 0 else "          "
            tip_lines.append(prefix + " | ".join(f"{yr}: {fmt_pct(val)}" for yr, val in chunk))
    else:
        avg_f = _opt_f(hist_avg)
        lo_f = _opt_f(hist_low)
        hi_f = _opt_f(hist_high)
        try:
            n_yrs = int(float(hist_years)) if hist_years is not None and not pd.isna(hist_years) else 0
        except Exception:
            n_yrs = 0
        if avg_f is not None and n_yrs > 0:
            sub_lines.append(f'<div class="sf-pill-sub">{n_yrs}Y均 {fmt_pct(avg_f)}</div>')
            delta_pp = (v - avg_f) * 100.0
            if lo_f is not None and hi_f is not None:
                tip_lines.append(
                    f"{hist_title} ({n_yrs}年): 低 {fmt_pct(lo_f)} | 均 {fmt_pct(avg_f)} | 高 {fmt_pct(hi_f)}（较均值 {delta_pp:+.1f}pp）"
                )
            else:
                tip_lines.append(f"{hist_title} ({n_yrs}年): 均 {fmt_pct(avg_f)}（较均值 {delta_pp:+.1f}pp）")

    safe_tip = "&#10;".join(html.escape(line, quote=True) for line in tip_lines) if tip_lines else html.escape(val_text, quote=True)
    return (
        f'<div class="sf-cell sf-ov-cell" title="{safe_tip}">'
        f'<span class="sf-ov-pill {pill_cls}">{val_text}</span>'
        f'{"".join(sub_lines)}'
        '</div>'
    )


def _ranked_ytd_cell(raw_json, header_title: str) -> str:
    if raw_json is None or (isinstance(raw_json, float) and pd.isna(raw_json)):
        return '<div class="sf-cell-empty">—</div>'
    try:
        items = json.loads(str(raw_json)) if not isinstance(raw_json, list) else raw_json
    except Exception:
        return '<div class="sf-cell-empty">—</div>'
    if not isinstance(items, list) or not items:
        return '<div class="sf-cell-empty">—</div>'

    rows_html = []
    tip_lines = [header_title]
    for idx, item in enumerate(items[:3], start=1):
        if not isinstance(item, dict):
            continue
        tkr = str(item.get("ticker") or "").strip()
        name = str(item.get("name") or tkr).strip()
        ytd = item.get("ytd")
        try:
            ytd_f = float(ytd)
        except Exception:
            continue
        if not tkr or not np.isfinite(ytd_f):
            continue
        cls = "sf-ret-pos" if ytd_f > 0.0005 else ("sf-ret-neg" if ytd_f < -0.0005 else "sf-ret-flat")
        ret_str = f"{ytd_f:+.1%}"
        rows_html.append(
            '<div class="sf-top3-row">'
            f'<span class="sf-top3-tkr">{html.escape(tkr)}</span>'
            f'<span class="sf-top3-ret {cls}">{ret_str}</span>'
            '</div>'
        )
        tip_lines.append(f"{idx}. {tkr} ({name}): {ret_str}")

    if not rows_html:
        return '<div class="sf-cell-empty">—</div>'

    safe_tip = "&#10;".join(html.escape(line, quote=True) for line in tip_lines)
    return f'<div class="sf-cell sf-top3-list" title="{safe_tip}">{"".join(rows_html)}</div>'


def render_fundamentals_matrix(
    summary: pd.DataFrame,
    history: pd.DataFrame,
    bank_history: pd.DataFrame,
    snapshots: pd.DataFrame | None = None,
    long_history: pd.DataFrame | None = None,
    meta_pills: list[str] | None = None,
    tnx_10y: float | None = None,
    overview_meta: dict | None = None,
) -> None:
    sector_rows = {str(row["sector"]): row for _, row in summary.iterrows()}
    sectors = [s for s in SECTOR_ORDER if s in sector_rows]
    theme_cls = _detect_theme_class()

    css = """
    <style>
    /* Theme tokens: clean Light defaults, seamlessly overridden for Dark theme or OS dark preference */
    .sf-theme-root{
      --sf-surface:#FFFFFF;
      --sf-surface-alt:#F8FAFC;
      --sf-surface-hover:rgba(2,132,199,0.06);
      --sf-legend-bg:#F8FAFC;
      --sf-legend-fg:#334155;
      --sf-border:rgba(15,23,42,0.12);
      --sf-grid-h:rgba(15,23,42,0.08);
      --sf-grid-v:rgba(15,23,42,0.06);
      --sf-shadow:0 2px 12px rgba(15,23,42,0.06);
      --sf-hdr-bg:#F1F5F9;
      --sf-hdr-fg:#0F172A;
      --sf-hdr-border:rgba(15,23,42,0.14);
      --sf-metric-bg:#F8FAFC;
      --sf-metric-fg:#0F172A;
      --sf-metric-hover-bg:#E2E8F0;
      --sf-group-bg:linear-gradient(90deg, rgba(37,99,235,0.11) 0%, rgba(241,245,249,0.92) 60%, #F8FAFC 100%);
      --sf-group-fg:#1D4ED8;
      --sf-group-accent:#2563EB;
      --sf-group-border:rgba(37,99,235,0.18);
      --sf-cur:#0284C7;
      --sf-cur-ring:rgba(2,132,199,0.22);
      --sf-avg:#D97706;
      --sf-avg-lbl:#B45309;
      --sf-avg-bg:rgba(217,119,6,0.11);
      --sf-rail:rgba(15,23,42,0.10);
      --sf-rng-bar:#94A3B8;
      --sf-rng-tick:#475569;
      --sf-halo:#FFFFFF;
      --sf-lbl:#64748B;
      --sf-empty:#94A3B8;
      --sf-badge-fg:#475569;
      --sf-badge-bg:rgba(15,23,42,0.06);
      --sf-badge-out-fg:#0369A1;
      --sf-badge-out-bg:rgba(2,132,199,0.10);
      --sf-badge-out-border:rgba(2,132,199,0.28);
      --sf-pos:#15803D;
      --sf-pos-bg:rgba(22,163,74,0.11);
      --sf-neg:#DC2626;
      --sf-neg-bg:rgba(220,38,38,0.10);
    }
    .sf-theme-root.sf-theme-dark{
      --sf-surface:#0B1220;
      --sf-surface-alt:#0E1627;
      --sf-surface-hover:rgba(56,189,248,0.08);
      --sf-legend-bg:#0F172A;
      --sf-legend-fg:#CBD5E1;
      --sf-border:rgba(148,163,184,0.24);
      --sf-grid-h:rgba(148,163,184,0.14);
      --sf-grid-v:rgba(148,163,184,0.10);
      --sf-shadow:0 6px 20px rgba(2,6,23,0.28);
      --sf-hdr-bg:#162032;
      --sf-hdr-fg:#F8FAFC;
      --sf-hdr-border:rgba(148,163,184,0.28);
      --sf-metric-bg:#111B2E;
      --sf-metric-fg:#E2E8F0;
      --sf-metric-hover-bg:#16243D;
      --sf-group-bg:linear-gradient(90deg, rgba(59,130,246,0.26) 0%, rgba(30,41,59,0.85) 55%, rgba(15,23,42,0.95) 100%);
      --sf-group-fg:#93C5FD;
      --sf-group-accent:#3B82F6;
      --sf-group-border:rgba(59,130,246,0.28);
      --sf-cur:#38BDF8;
      --sf-cur-ring:rgba(56,189,248,0.25);
      --sf-avg:#F59E0B;
      --sf-avg-lbl:#FBBF24;
      --sf-avg-bg:rgba(245,158,11,0.16);
      --sf-rail:rgba(148,163,184,0.16);
      --sf-rng-bar:#94A3B8;
      --sf-rng-tick:#CBD5E1;
      --sf-halo:#0B1220;
      --sf-lbl:#94A3B8;
      --sf-empty:#475569;
      --sf-badge-fg:#94A3B8;
      --sf-badge-bg:rgba(148,163,184,0.14);
      --sf-badge-out-fg:#7DD3FC;
      --sf-badge-out-bg:rgba(56,189,248,0.16);
      --sf-badge-out-border:rgba(56,189,248,0.32);
      --sf-pos:#4ADE80;
      --sf-pos-bg:rgba(34,197,94,0.15);
      --sf-neg:#F87171;
      --sf-neg-bg:rgba(248,113,113,0.15);
    }
    @media (prefers-color-scheme: dark){
      .sf-theme-root.sf-theme-auto{
        --sf-surface:#0B1220;
        --sf-surface-alt:#0E1627;
        --sf-surface-hover:rgba(56,189,248,0.08);
        --sf-legend-bg:#0F172A;
        --sf-legend-fg:#CBD5E1;
        --sf-border:rgba(148,163,184,0.24);
        --sf-grid-h:rgba(148,163,184,0.14);
        --sf-grid-v:rgba(148,163,184,0.10);
        --sf-shadow:0 6px 20px rgba(2,6,23,0.28);
        --sf-hdr-bg:#162032;
        --sf-hdr-fg:#F8FAFC;
        --sf-hdr-border:rgba(148,163,184,0.28);
        --sf-metric-bg:#111B2E;
        --sf-metric-fg:#E2E8F0;
        --sf-metric-hover-bg:#16243D;
        --sf-group-bg:linear-gradient(90deg, rgba(59,130,246,0.26) 0%, rgba(30,41,59,0.85) 55%, rgba(15,23,42,0.95) 100%);
        --sf-group-fg:#93C5FD;
        --sf-group-accent:#3B82F6;
        --sf-group-border:rgba(59,130,246,0.28);
        --sf-cur:#38BDF8;
        --sf-cur-ring:rgba(56,189,248,0.25);
        --sf-avg:#F59E0B;
        --sf-avg-lbl:#FBBF24;
        --sf-avg-bg:rgba(245,158,11,0.16);
        --sf-rail:rgba(148,163,184,0.16);
        --sf-rng-bar:#94A3B8;
        --sf-rng-tick:#CBD5E1;
        --sf-halo:#0B1220;
        --sf-lbl:#94A3B8;
        --sf-empty:#475569;
        --sf-badge-fg:#94A3B8;
        --sf-badge-bg:rgba(148,163,184,0.14);
        --sf-badge-out-fg:#7DD3FC;
        --sf-badge-out-bg:rgba(56,189,248,0.16);
        --sf-badge-out-border:rgba(56,189,248,0.32);
        --sf-pos:#4ADE80;
        --sf-pos-bg:rgba(34,197,94,0.15);
        --sf-neg:#F87171;
        --sf-neg-bg:rgba(248,113,113,0.15);
      }
    }

    /* Reclaim Streamlit's default 5rem side padding on this full-matrix page so all 11 sectors fit comfortably */
    section.main .block-container,
    [data-testid="stAppViewContainer"] .block-container,
    [data-testid="stMainBlockContainer"]{
      padding-top:0.55rem !important;
      padding-bottom:0.6rem !important;
      padding-left:0.6rem !important;
      padding-right:0.6rem !important;
      max-width:100% !important;
    }
    .sf-theme-root{width:100%;max-width:100%}

    .sf-legend-bar{
      display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:6px 12px;
      padding:8px 12px;margin:0 0 8px 0;
      background:var(--sf-legend-bg);border:1px solid var(--sf-border);border-radius:8px;
      color:var(--sf-legend-fg);font-size:12.5px;line-height:1.3;
    }
    .sf-title-inline{font-size:16px;font-weight:800;color:var(--sf-hdr-fg);letter-spacing:-0.01em;white-space:nowrap}
    .sf-legend-group{display:flex;flex-wrap:wrap;align-items:center;gap:6px 14px}
    .sf-legend-item{display:inline-flex;align-items:center;gap:5px;white-space:nowrap}
    .sf-meta-pills{display:inline-flex;flex-wrap:wrap;align-items:center;gap:6px;font-size:12px;color:var(--sf-lbl)}
    .sf-meta-pill{
      padding:2px 8px;border-radius:999px;
      background:var(--sf-badge-bg);color:var(--sf-metric-fg);font-weight:600;
      font-variant-numeric:tabular-nums;white-space:nowrap;
    }
    .sf-dot-cur{width:8.5px;height:8.5px;border-radius:50%;background:var(--sf-cur);display:inline-block;box-shadow:0 0 0 2px var(--sf-cur-ring)}
    .sf-dot-avg{width:8px;height:8px;background:var(--sf-avg);display:inline-block;transform:rotate(45deg)}
    .sf-bar-rng{width:16px;height:3px;border-radius:2px;background:var(--sf-rng-bar);display:inline-block}
    .sf-bar-ext{width:16px;height:0;border-top:2px dashed var(--sf-cur);display:inline-block}

    .sf-matrix-wrap{
      overflow-x:auto;max-width:100%;width:100%;
      background:var(--sf-surface);
      border:1px solid var(--sf-border);
      border-radius:8px;
      box-shadow:var(--sf-shadow);
    }
    table.sf-matrix{
      border-collapse:separate;border-spacing:0;
      width:100% !important;min-width:0 !important;max-width:100% !important;
      table-layout:fixed !important;margin:0 !important;
      font-size:13px;color:var(--sf-metric-fg);background:var(--sf-surface);
    }
    .sf-matrix th,.sf-matrix td{
      padding:6px 3px;
      border-bottom:1px solid var(--sf-grid-h);
      border-right:1px solid var(--sf-grid-v);
      text-align:center;vertical-align:middle;
    }
    .sf-matrix thead th{
      position:sticky;top:0;z-index:2;
      background:var(--sf-hdr-bg);color:var(--sf-hdr-fg);
      font-weight:700;font-size:13px;line-height:1.22;
      padding:9px 3px;
      border-bottom:1px solid var(--sf-hdr-border);
      word-break:normal;overflow-wrap:break-word;
    }
    .sf-matrix th.sf-metric{
      position:sticky;left:0;z-index:3;text-align:left;
      width:102px;min-width:98px;max-width:108px;
      padding:9px 5px 9px 10px;
      background:var(--sf-hdr-bg);color:var(--sf-hdr-fg);
      border-right:1px solid var(--sf-hdr-border);
      white-space:nowrap;font-size:13px;
    }
    .sf-matrix td.sf-metric{
      position:sticky;left:0;z-index:1;text-align:left;
      width:102px;min-width:98px;max-width:108px;
      padding:6px 5px 6px 10px;
      font-weight:650;font-size:12.5px;line-height:1.25;
      color:var(--sf-metric-fg);
      background:var(--sf-metric-bg);
      white-space:normal;word-break:break-word;
      border-right:1px solid var(--sf-border);
    }
    .sf-matrix tbody tr.sf-data-row:nth-child(even) td:not(.sf-metric){background:var(--sf-surface-alt)}
    .sf-matrix tbody tr.sf-data-row:nth-child(odd) td:not(.sf-metric){background:var(--sf-surface)}
    .sf-matrix tbody tr.sf-data-row:hover td:not(.sf-metric){background:var(--sf-surface-hover)}
    .sf-matrix tbody tr.sf-data-row:hover td.sf-metric{background:var(--sf-metric-hover-bg)}

    .sf-matrix tr.sf-group td{
      background:var(--sf-group-bg);
      color:var(--sf-group-fg);font-weight:750;font-size:13.5px;line-height:1.3;letter-spacing:0.02em;
      text-align:left;padding:7px 10px;
      border-left:3px solid var(--sf-group-accent);
      border-bottom:1px solid var(--sf-group-border);
    }
    .sf-cell{min-width:0;padding:0;line-height:1}
    .sf-cell-single{display:flex;align-items:center;justify-content:center;min-height:60px;padding:0}
    .sf-head{display:flex;align-items:baseline;justify-content:center;gap:3px;margin-bottom:0}
    .sf-current{font-size:16px;font-weight:800;color:var(--sf-cur);font-variant-numeric:tabular-nums;letter-spacing:-0.01em}
    .sf-range{display:block;width:100%;height:60px;overflow:visible}
    .sf-cell-empty{color:var(--sf-empty);font-size:13px;line-height:1.2;padding:6px 0}
    .sf-no-history{font-size:10px;color:var(--sf-lbl);margin-top:1px}

    .sf-ov-cell{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:3px;min-height:58px;padding:2px 2px}
    .sf-ov-pill{
      display:inline-block;padding:3px 9px;border-radius:6px;
      font-size:15.5px;font-weight:800;font-variant-numeric:tabular-nums;letter-spacing:-0.01em;line-height:1.15;
      white-space:nowrap;
    }
    .sf-pill-weight{color:var(--sf-cur);background:var(--sf-badge-out-bg)}
    .sf-pill-earn{color:var(--sf-avg-lbl);background:var(--sf-avg-bg)}
    .sf-ytd-pos{color:var(--sf-pos);background:var(--sf-pos-bg)}
    .sf-ytd-neg{color:var(--sf-neg);background:var(--sf-neg-bg)}
    .sf-ytd-flat{color:var(--sf-metric-fg);background:var(--sf-badge-bg)}
    .sf-pill-sub{
      font-size:11px;font-weight:650;color:var(--sf-lbl);
      font-variant-numeric:tabular-nums;letter-spacing:-0.01em;line-height:1.12;white-space:nowrap;
    }
    .sf-pill-sub-10y{opacity:0.84}

    .sf-top3-list{display:flex;flex-direction:column;gap:3px;padding:3px 5px}
    .sf-top3-row{display:flex;align-items:baseline;justify-content:space-between;gap:4px;line-height:1.28;white-space:nowrap}
    .sf-top3-tkr{font-size:12px;font-weight:750;color:var(--sf-hdr-fg);letter-spacing:-0.01em}
    .sf-top3-ret{font-size:12px;font-weight:750;font-variant-numeric:tabular-nums;letter-spacing:-0.02em}
    .sf-ret-pos{color:var(--sf-pos)}
    .sf-ret-neg{color:var(--sf-neg)}
    .sf-ret-flat{color:var(--sf-lbl)}
    </style>
    """

    meta_pills_html = ""
    if meta_pills:
        meta_pills_html = (
            '<div class="sf-meta-pills">'
            + "".join(f'<span class="sf-meta-pill">{p}</span>' for p in meta_pills)
            + "</div>"
        )

    legend_html = (
        '<div class="sf-legend-bar">'
        '<div class="sf-legend-group">'
        '<span class="sf-title-inline">S&amp;P 500 Sector Fundamentals</span>'
        '<span class="sf-legend-item"><span class="sf-dot-cur"></span><b style="color:var(--sf-cur)">蓝点&amp;蓝字</b>=现值</span>'
        '<span class="sf-legend-item"><span class="sf-dot-avg"></span><b style="color:var(--sf-avg-lbl)">橙菱&amp;橙字</b>=5Y均值</span>'
        '<span class="sf-legend-item"><span class="sf-bar-rng"></span><span>灰线&amp;灰字=5Y低~高</span></span>'
        '<span class="sf-legend-item"><span class="sf-bar-ext"></span><span>蓝虚线=超5Y区间</span></span>'
        '</div>'
        f'{meta_pills_html}'
        '</div>'
    )

    parts = [
        css,
        f'<div class="sf-theme-root {theme_cls}">',
        legend_html,
        '<div class="sf-matrix-wrap"><table class="sf-matrix"><thead><tr><th class="sf-metric">指标 / 行业</th>',
    ]
    parts.extend(f"<th>{sector}</th>" for sector in sectors)
    parts.append("</tr></thead><tbody>")

    # Build per-sector 10Y year maps from sp500_sector_10y_history.csv (2016..2025 SEC + ETF backfill)
    long_maps: dict[str, dict[str, dict[str, float]]] = {
        "sp500_weight": {},
        "earnings_share": {},
        "annual_return": {},
    }
    if long_history is not None and not long_history.empty and {"year", "sector"}.issubset(long_history.columns):
        for _, lr in long_history.iterrows():
            sec_k = str(lr.get("sector") or "")
            yr_v = lr.get("year")
            if not sec_k or pd.isna(yr_v):
                continue
            try:
                yr_k = str(int(float(yr_v)))
            except Exception:
                continue
            for col in ("sp500_weight", "earnings_share", "annual_return"):
                if col in long_history.columns:
                    val = lr.get(col)
                    if val is not None and not pd.isna(val):
                        try:
                            vf = float(val)
                            if np.isfinite(vf):
                                long_maps[col].setdefault(sec_k, {})[yr_k] = vf
                        except Exception:
                            pass

    # Top overview section (above Valuation): Weight, Earnings Share, YTD Return (capsule + 5Y/10Y avg), Top 3 & Bottom 3
    ov_meta = overview_meta if isinstance(overview_meta, dict) else {}
    ytd_year = ov_meta.get("ytd_year")
    sp_total_cap_b = ov_meta.get("sp500_total_market_cap_b")
    sp_total_ni_b = ov_meta.get("sp500_total_net_income_b")

    ytd_label = f"{ytd_year} 年内涨跌幅" if ytd_year else "年内涨跌幅"
    top3_label = f"{ytd_year} 领涨 Top 3" if ytd_year else "年内领涨 Top 3"
    bot3_label = f"{ytd_year} 最差 Top 3" if ytd_year else "年内最差 Top 3"

    parts.append(f'<tr class="sf-group"><td colspan="{len(sectors) + 1}">市场权重与表现</td></tr>')

    # Row 1: S&P 500 Weight (capsule + 5Y/10Y avg)
    parts.append('<tr class="sf-data-row"><td class="sf-metric">标普权重</td>')
    for sector in sectors:
        row = sector_rows[sector]
        w_val = pd.to_numeric(pd.Series([row.get("sp500_weight")]), errors="coerce").iloc[0]
        e_val = pd.to_numeric(pd.Series([row.get("earnings_share")]), errors="coerce").iloc[0]
        cap_b = pd.to_numeric(pd.Series([row.get("sector_market_cap_b")]), errors="coerce").iloc[0]
        hdr_lines = []
        if pd.notna(w_val) and np.isfinite(float(w_val)):
            line1 = f"标普500市值权重: {float(w_val):.2%}"
            if pd.notna(e_val) and np.isfinite(float(e_val)):
                line1 += f"（权重 − 盈利贡献 {(float(w_val) - float(e_val)) * 100.0:+.1f}pp）"
            hdr_lines.append(line1)
        if pd.notna(cap_b) and np.isfinite(float(cap_b)):
            tot_str = f" / 标普合计 {_fmt_usd_b(sp_total_cap_b)}" if sp_total_cap_b else ""
            hdr_lines.append(f"板块总市值: {_fmt_usd_b(cap_b)}{tot_str}")
        parts.append(
            "<td>"
            + _overview_pill_cell(
                w_val,
                "sf-pill-weight",
                signed=False,
                hist_avg=row.get("sp500_weight_5y_avg"),
                hist_low=row.get("sp500_weight_5y_low"),
                hist_high=row.get("sp500_weight_5y_high"),
                hist_years=row.get("sp500_weight_history_years"),
                hist_json=row.get("sp500_weight_history_json"),
                long_year_map=long_maps["sp500_weight"].get(sector),
                header_tip_lines=hdr_lines,
                hist_title="年末权重区间",
            )
            + "</td>"
        )
    parts.append("</tr>")

    # Row 2: Earnings Share (capsule + 5Y/10Y avg)
    parts.append('<tr class="sf-data-row"><td class="sf-metric">盈利贡献</td>')
    for sector in sectors:
        row = sector_rows[sector]
        e_val = pd.to_numeric(pd.Series([row.get("earnings_share")]), errors="coerce").iloc[0]
        w_val = pd.to_numeric(pd.Series([row.get("sp500_weight")]), errors="coerce").iloc[0]
        ni_b = pd.to_numeric(pd.Series([row.get("sector_net_income_b")]), errors="coerce").iloc[0]
        hdr_lines = []
        if pd.notna(e_val) and np.isfinite(float(e_val)):
            line1 = f"标普500盈利贡献 (TTM): {float(e_val):.2%}"
            if pd.notna(w_val) and np.isfinite(float(w_val)):
                line1 += f"（盈利贡献 − 市值权重 {(float(e_val) - float(w_val)) * 100.0:+.1f}pp）"
            hdr_lines.append(line1)
        if pd.notna(ni_b) and np.isfinite(float(ni_b)):
            tot_str = f" / 标普合计 {_fmt_usd_b(sp_total_ni_b)}" if sp_total_ni_b else ""
            hdr_lines.append(f"板块TTM净利润: {_fmt_usd_b(ni_b)}{tot_str}")
        parts.append(
            "<td>"
            + _overview_pill_cell(
                e_val,
                "sf-pill-earn",
                signed=False,
                hist_avg=row.get("earnings_share_5y_avg"),
                hist_low=row.get("earnings_share_5y_low"),
                hist_high=row.get("earnings_share_5y_high"),
                hist_years=row.get("earnings_share_history_years"),
                hist_json=row.get("earnings_share_history_json"),
                long_year_map=long_maps["earnings_share"].get(sector),
                header_tip_lines=hdr_lines,
                hist_title="年度盈利贡献区间",
            )
            + "</td>"
        )
    parts.append("</tr>")

    # Row 3: Sector YTD Return (green/red capsule + 5Y/10Y avg annual return)
    parts.append(f'<tr class="sf-data-row"><td class="sf-metric">{ytd_label}</td>')
    for sector in sectors:
        row = sector_rows[sector]
        ytd_val = pd.to_numeric(pd.Series([row.get("sector_ytd_return")]), errors="coerce").iloc[0]
        etf_tkr = row.get("sector_etf_ticker")
        etf_ytd = pd.to_numeric(pd.Series([row.get("sector_etf_ytd_return")]), errors="coerce").iloc[0]
        pill_cls = "sf-ytd-flat"
        if pd.notna(ytd_val) and np.isfinite(float(ytd_val)):
            pill_cls = "sf-ytd-pos" if float(ytd_val) > 0.0005 else ("sf-ytd-neg" if float(ytd_val) < -0.0005 else "sf-ytd-flat")
        hdr_lines = []
        if pd.notna(ytd_val) and np.isfinite(float(ytd_val)):
            line1 = f"{ytd_year or ''}年内涨跌幅（成分股市值加权）: {float(ytd_val):+.2%}".strip()
            if etf_tkr and not pd.isna(etf_tkr) and pd.notna(etf_ytd) and np.isfinite(float(etf_ytd)):
                line1 += f" | 参考ETF ({etf_tkr}) YTD: {float(etf_ytd):+.2%}"
            hdr_lines.append(line1)
        hist_title = f"年度涨幅区间 ({etf_tkr})" if etf_tkr and not pd.isna(etf_tkr) else "年度涨幅区间"
        parts.append(
            "<td>"
            + _overview_pill_cell(
                ytd_val,
                pill_cls,
                signed=True,
                hist_avg=row.get("sector_ytd_5y_avg"),
                hist_low=row.get("sector_ytd_5y_low"),
                hist_high=row.get("sector_ytd_5y_high"),
                hist_years=row.get("sector_ytd_history_years"),
                hist_json=row.get("sector_ytd_history_json"),
                long_year_map=long_maps["annual_return"].get(sector),
                header_tip_lines=hdr_lines,
                hist_title=hist_title,
            )
            + "</td>"
        )
    parts.append("</tr>")

    # Row 4: Top 3 YTD Stocks in Sector
    top3_tip_hdr = f"{ytd_year or ''}年内板块领涨 Top 3：".strip()
    parts.append(f'<tr class="sf-data-row"><td class="sf-metric">{top3_label}</td>')
    for sector in sectors:
        row = sector_rows[sector]
        parts.append(f'<td>{_ranked_ytd_cell(row.get("top3_ytd_json"), top3_tip_hdr)}</td>')
    parts.append("</tr>")

    # Row 5: Bottom 3 YTD Stocks in Sector
    bot3_tip_hdr = f"{ytd_year or ''}年内板块最差 Top 3：".strip()
    parts.append(f'<tr class="sf-data-row"><td class="sf-metric">{bot3_label}</td>')
    for sector in sectors:
        row = sector_rows[sector]
        parts.append(f'<td>{_ranked_ytd_cell(row.get("bottom3_ytd_json"), bot3_tip_hdr)}</td>')
    parts.append("</tr>")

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
                hist_range = _history_range(history, bank_history, sector, field, snapshots=snapshots)
                extra_tip = ""
                if field in {"forward_pe", "peg_ratio"}:
                    fwd_g = pd.to_numeric(pd.Series([row.get("forward_eps_growth")]), errors="coerce").iloc[0]
                    if pd.notna(fwd_g) and np.isfinite(float(fwd_g)):
                        extra_tip = f" · FY1→FY2 一致预期增速: {float(fwd_g):+.1%}"
                elif field == "erp_10y" and tnx_10y is not None and np.isfinite(tnx_10y):
                    extra_tip = f" · 基准10Y美债: {tnx_10y:.2%}"
                parts.append(f"<td>{_range_cell(current, hist_range, kind, extra_tip=extra_tip)}</td>")
            parts.append("</tr>")

    parts.append("</tbody></table></div></div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def render_sector_fundamentals() -> None:
    summary, history, bank_history, snapshots, long_history, meta = load_data()

    if summary.empty:
        st.markdown("### S&P 500 Sector Fundamentals")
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

    constituent_total = int(pd.to_numeric(summary.get("constituents"), errors="coerce").fillna(0).sum())
    coverage = pd.to_numeric(summary.get("coverage_pct"), errors="coerce")
    cov_text = "—" if coverage is None or coverage.dropna().empty else f"{coverage.median():.0%}"
    tnx_val = meta.get("tnx_10y_yield") if isinstance(meta, dict) else None
    try:
        tnx_10y = float(tnx_val) if tnx_val is not None and np.isfinite(float(tnx_val)) else None
    except Exception:
        tnx_10y = None

    meta_pills = [
        f"日期 {as_of}",
        f"板块 {summary['sector'].notna().sum()}/11",
        f"成分股 {constituent_total}",
        f"覆盖 {cov_text}",
    ]
    if tnx_10y is not None:
        meta_pills.append(f"10Y美债 {tnx_10y:.2%}")

    overview_meta = meta.get("overview", {}) if isinstance(meta, dict) else {}

    render_fundamentals_matrix(
        summary,
        history,
        bank_history,
        snapshots=snapshots,
        long_history=long_history,
        meta_pills=meta_pills,
        tnx_10y=tnx_10y,
        overview_meta=overview_meta,
    )

    bank_reg = meta.get("financials_bank_regulatory", {}) if isinstance(meta, dict) else {}
    bank_date = bank_reg.get("report_date") or "—"
    bank_matched = bank_reg.get("matched_count", 0)
    bank_candidates = bank_reg.get("candidate_count", 0)
    st.caption(
        f"悬停任意单元格可查看精确现值、5Y / 10Y 历史低均高及逐年明细、参考 ETF 涨跌幅、领涨/最差 Top 3 公司全称与 5Y 偏离度。"
        f"Forward P/E 与 PEG 的历史区间随定期快照自动沉淀；"
        f"Financials 的 NIM / NPL / CET1 来自 FDIC BankFind Suite（覆盖 {bank_matched}/{bank_candidates}，最新监管期 {bank_date}）；"
        f"Real Estate 的 FFO 为公开财报推导 proxy。"
    )

    with st.expander("方法与数据质量说明"):
        st.markdown(
            f"""
    - **数据源**：{source_note}；顶部三项 10 年历史回溯序列（`sp500_sector_10y_history.csv`，2016–2025）结合 SEC EDGAR 10-K/20-F XBRL 年报、Yahoo 12 年年末收盘价与 SPDR 板块 ETF 构建。
    - **Universe**：当前 S&P 500 成分股及其 GICS Sector；历史部分为 current-constituent backcast，存在 survivorship bias。
    - **市场权重与表现（顶部五行）**：`标普权重` 为各板块总市值占标普 500 合计总市值比例，`盈利贡献` 为板块 TTM 总净利润占标普 500 合计 TTM 总净利润比例（均已对 `GOOGL/GOOG`、`FOXA/FOX`、`NWSA/NWS` 等双类股去重）；`年内涨跌幅` 采用板块成分股年初市值加权价格涨幅。三行胶囊下方同时展示 **5Y 均值（2021–2025）** 与 **10Y 均值（2016–2025）**，悬停查看 5Y / 10Y 低均高及 10 年逐年明细（其中年度涨跌幅历史取自对应 SPDR 板块 ETF `XLK–XLF`；`Communication Services` 因 2018 年 GICS 行业设立，2016–2018 年采用现行成分股市值加权回溯拼接）。`领涨 Top 3` 与 `最差 Top 3` 展示各板块年内涨幅居前与垫底的 3 只成分股。
    - **完整财年门控**：年度历史与 5Y 区间仅纳入市值权重覆盖 ≥ 70% 且成分股覆盖 ≥ 50% 的完整财年，自动剔除尚未出完年报的半年度/少数非自然年样本。
    - **P/E (TTM) / Forward P/E / PEG**：覆盖全部 11 个板块。P/E (TTM) 为板块总市值 / TTM 总净利润；Forward P/E 为总市值 / 市场一致预期远期总净利润；PEG 优先取市值加权 5Y 一致预期 PEG，缺失时采用同口径 **Forward P/E ÷ Non-GAAP FY1→FY2 一致预期盈利增速(%)**（负增长板块留空）。Forward P/E 与 PEG 历史区间由 `sp500_sector_fundamentals_snapshots.csv` 定期快照自动积累；其中 `Information Technology` 与 `Communication Services` 的 Forward P/E 已补充 5Y 历史基准序列（`sp500_sector_forward_pe_seed.csv`，来源 MacroMicro 历史图表）并与后续快照自动合并。
    - **ERP (vs 10Y)**：股权风险溢价 = 盈利收益率 `(1 / P/E TTM)` − 10 年期美债收益率（`^TNX`）；5Y 历史区间对应各财年年末 10Y 美债利率。
    - **EV / Sales、EV / EBIT、EV / EBITDA、EV / FCF**：EV = Market Cap + Total Debt - Cash；FCF = Operating Cash Flow - Capex（Capex 按现金流出绝对值处理）。
    - **ROIC**：NOPAT / Invested Capital（Total Debt + Equity - Cash 口径）。
    - **股东回报三项**：Dividend Yield = 现金分红 / 市值；Net Buyback Yield = (股票回购 − 股票增发) / 市值（负值代表净增发稀释）；Shareholder Yield = Dividend Yield + Net Buyback Yield。
    - **Financials 专属指标**：P/B、P/TBV、ROE、ROA、Net Margin、ROTCE、Equity/Assets、Assets/Equity，以及来自 FDIC 20 季度监管序列的 NIM / NPL Ratio / CET1 Ratio。
    - **Real Estate 专属指标**：P/B、P/FFO Proxy、FFO Yield Proxy、Debt/Assets、Interest Coverage；FFO Proxy = Net Income + D&A，不等同于正式 NAREIT FFO/AFFO。
            """
        )
