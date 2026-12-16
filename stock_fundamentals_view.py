"""Level 4 Single-Stock Fundamentals, Valuation Percentiles, Revenue/Margins & Peer Overlay."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from data_layer import (
    build_sector_index,
    cashflow_leverage_history,
    company_event_snapshot,
    eps_consensus_context,
    eps_history,
    eps_revision_trend,
    fundamentals_for,
    next_earnings_info,
    revenue_profitability_history,
    sector_growth_valuation_table,
    stock_return_decomposition_horizons,
    valuation_history,
)
from stock_technicals_view import _daily_rangebreaks, _snap_to_trading_day


# -----------------------------------------------------------------------------
# Shared visual & math helpers for Level 4 charts
# -----------------------------------------------------------------------------

def style_level4_chart(
    fig: go.Figure,
    *,
    height: int,
    yaxis_title: str,
    showlegend: bool = False,
    legend_y: float = 1.055,
) -> go.Figure:
    """Apply one consistent visual system to every Level-4 fundamental chart."""
    fig.update_layout(
        height=height,
        margin=dict(l=18, r=18, t=48 if showlegend else 22, b=38),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        yaxis_title=yaxis_title,
        xaxis_title=None,
        showlegend=showlegend,
        font=dict(size=12),
        legend=(
            dict(
                orientation="h",
                yanchor="bottom",
                y=legend_y,
                xanchor="left",
                x=0,
                bgcolor="rgba(0,0,0,0)",
                borderwidth=0,
                itemclick="toggle",
                itemdoubleclick="toggleothers",
            )
            if showlegend
            else None
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        showline=True,
        linecolor="rgba(127,127,127,.22)",
        ticks="outside",
        ticklen=4,
        rangeslider_visible=False,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(127,127,127,.14)",
        zeroline=False,
        showline=False,
    )
    return fig


def level4_heading(number: int, text: str) -> None:
    st.markdown(f'<div class="level3-chart-title">{number}. {text}</div>', unsafe_allow_html=True)


def level4_divider() -> None:
    st.markdown('<div class="level3-divider"></div>', unsafe_allow_html=True)


def range_start(end_date: pd.Timestamp, label: str) -> pd.Timestamp | None:
    if label == "YTD":
        return pd.Timestamp(year=end_date.year, month=1, day=1)
    if label == "1M":
        return end_date - pd.DateOffset(months=1)
    if label == "3M":
        return end_date - pd.DateOffset(months=3)
    if label == "6M":
        return end_date - pd.DateOffset(months=6)
    if label == "1Y":
        return end_date - pd.DateOffset(years=1)
    if label == "3Y":
        return end_date - pd.DateOffset(years=3)
    if label == "5Y":
        return end_date - pd.DateOffset(years=5)
    return None


def clip_to_range(obj: pd.DataFrame | pd.Series, label: str):
    if obj is None or obj.empty:
        return obj
    idx = obj.index
    if not isinstance(idx, pd.DatetimeIndex):
        return obj
    start = range_start(idx.max(), label)
    if start is None:
        return obj
    if idx.tz is not None and start.tzinfo is None:
        start = start.tz_localize(idx.tz)
    return obj.loc[idx >= start]


def five_year_slice(series: pd.Series, *, positive_only: bool = False) -> pd.Series:
    if series is None or series.empty:
        return pd.Series(dtype=float)
    s = pd.to_numeric(series, errors="coerce").dropna()
    if positive_only:
        s = s[s > 0]
    if s.empty:
        return pd.Series(dtype=float)
    if isinstance(s.index, pd.DatetimeIndex):
        last_dt = pd.Timestamp(s.index.max())
        s5 = s.loc[s.index >= (last_dt - pd.DateOffset(years=5))]
        if not s5.empty:
            s = s5
    else:
        s = s.tail(5)
    return s


def five_year_mean(series: pd.Series, *, positive_only: bool = False) -> float | None:
    s = five_year_slice(series, positive_only=positive_only)
    if s.empty:
        return None
    val = float(s.mean())
    return val if np.isfinite(val) else None


def five_year_percentile(series: pd.Series, current_val: float | None, *, positive_only: bool = True) -> float | None:
    if current_val is None or not np.isfinite(float(current_val)):
        return None
    s = five_year_slice(series, positive_only=positive_only)
    if len(s) < 20:
        return None
    pct = float((s <= float(current_val)).mean()) * 100.0
    return pct if np.isfinite(pct) else None


def _safe_yoy(curr, prev, *, require_positive_base: bool = True) -> float | None:
    try:
        c = float(curr)
        p = float(prev)
    except Exception:
        return None
    if not (np.isfinite(c) and np.isfinite(p)):
        return None
    if require_positive_base and p <= 0:
        return None
    if abs(p) < 1e-6:
        return None
    g = (c - p) / abs(p)
    return g if np.isfinite(g) else None


def _fmt_growth_tag(g: float | None, *, decimals: int = 1) -> str:
    if g is None or not np.isfinite(g):
        return "—"
    return f"{g * 100.0:+.{decimals}f}%"


def _annual_yoy_mean(series: pd.Series, *, require_positive_base: bool = True) -> float | None:
    """Compute average annual YoY growth across fiscal-year rows (excluding partial TTM)."""
    if series is None or series.empty:
        return None
    annual_s = series[[str(idx).upper() != "TTM" for idx in series.index]]
    vals = pd.to_numeric(annual_s, errors="coerce").dropna()
    if len(vals) < 2:
        return None
    rates = []
    for i in range(1, len(vals)):
        g = _safe_yoy(vals.iloc[i], vals.iloc[i - 1], require_positive_base=require_positive_base)
        if g is not None and abs(g) <= 20.0:
            rates.append(g)
    return float(np.mean(rates)) if rates else None


def _series_yoy_list(s: pd.Series, *, lag: int = 1, require_positive_base: bool = True) -> list[float | None]:
    vals = pd.to_numeric(s, errors="coerce").tolist()
    out_g: list[float | None] = [None] * min(lag, len(vals))
    for i in range(lag, len(vals)):
        out_g.append(_safe_yoy(vals[i], vals[i - lag], require_positive_base=require_positive_base))
    return out_g


def _add_right_end_labels(
    fig: go.Figure,
    items: list[tuple[float, str, str]],
    y_min: float,
    y_max: float,
    *,
    min_gap_frac: float = 0.085,
) -> None:
    """Place color-matched value labels immediately to the right of line endpoints without overlap."""
    clean = [(float(y), lbl, col) for y, lbl, col in items if y is not None and np.isfinite(float(y))]
    if not clean:
        return
    clean.sort(key=lambda x: x[0])
    span = max(float(y_max) - float(y_min), abs(clean[-1][0]) * 0.1, 1e-4)
    min_gap = span * min_gap_frac

    ys = [x[0] for x in clean]
    for i in range(1, len(ys)):
        if ys[i] - ys[i - 1] < min_gap:
            ys[i] = ys[i - 1] + min_gap
    overshoot = ys[-1] - float(y_max)
    if overshoot > 0 and len(ys) > 1:
        shift = min(overshoot * 0.5, max(0.0, ys[0] - float(y_min) + span * 0.06))
        ys = [y - shift for y in ys]

    for adj_y, (_, lbl, col) in zip(ys, clean):
        fig.add_annotation(
            x=1.008,
            xref="paper",
            y=adj_y,
            yref="y",
            text=f"<b>{lbl}</b>",
            showarrow=False,
            xanchor="left",
            yanchor="middle",
            font=dict(color=col, size=11),
        )


def _add_5y_mean_hline(
    fig: go.Figure,
    mean_val: float | None,
    *,
    show_5y_mean: bool,
    label: str,
    color: str = "rgba(148, 163, 184, 0.85)",
    position: str = "top left",
    row: int | None = None,
    col: int | None = None,
    secondary_y: bool | None = None,
) -> None:
    if not show_5y_mean or mean_val is None or not np.isfinite(mean_val):
        return
    kwargs: dict = dict(
        y=float(mean_val),
        line_width=1.25,
        line_dash="dash",
        line_color=color,
        annotation_text=label,
        annotation_position=position,
        annotation_font=dict(size=10.5, color=color),
    )
    if row is not None and col is not None:
        kwargs["row"] = row
        kwargs["col"] = col
    if secondary_y is not None:
        kwargs["secondary_y"] = secondary_y
    fig.add_hline(**kwargs)


def _add_earnings_vlines(
    fig: go.Figure,
    earnings_df: pd.DataFrame | None,
    x_index: pd.Index,
    *,
    show_earnings_vlines: bool,
    y_top: float | None = None,
) -> None:
    """Overlay subtle vertical dashed lines at historical earnings release dates (snapped to trading days)."""
    if not show_earnings_vlines or earnings_df is None or earnings_df.empty or len(x_index) == 0:
        return
    if not isinstance(x_index, pd.DatetimeIndex):
        return
    norm_idx = pd.DatetimeIndex(x_index).tz_localize(None).normalize()
    x_min = norm_idx.min()
    x_max = norm_idx.max()
    marker_x: list[pd.Timestamp] = []
    marker_y: list[float] = []
    marker_tips: list[str] = []

    for dt_raw, row in earnings_df.iterrows():
        ed = pd.to_datetime(dt_raw, errors="coerce")
        if pd.isna(ed):
            continue
        ed = pd.Timestamp(ed).tz_localize(None).normalize()
        if x_min <= ed <= x_max:
            snapped = _snap_to_trading_day(ed, norm_idx)
            if snapped is None:
                continue
            fig.add_vline(
                x=snapped.strftime("%Y-%m-%d"),
                line_width=1.0,
                line_dash="dash",
                line_color="rgba(59, 130, 246, 0.36)",
            )
            if y_top is not None and np.isfinite(y_top):
                q_eps = row["Quarterly EPS"] if "Quarterly EPS" in row.index else np.nan
                eps_txt = f" · EPS ${float(q_eps):.2f}" if pd.notna(q_eps) else ""
                marker_x.append(snapped)
                marker_y.append(float(y_top))
                marker_tips.append(f"财报发布日 {ed.strftime('%Y-%m-%d')}{eps_txt}")

    if marker_x:
        fig.add_trace(
            go.Scatter(
                x=marker_x,
                y=marker_y,
                mode="markers",
                name="财报发布日",
                marker=dict(symbol="diamond", size=5.5, color="rgba(96, 165, 250, 0.78)"),
                text=marker_tips,
                hovertemplate="%{text}<extra></extra>",
                showlegend=False,
            )
        )


def _fmt_pe(v) -> str:
    try:
        fv = float(v)
        return f"{fv:.1f}x" if np.isfinite(fv) and fv > 0 else "—"
    except Exception:
        return "—"


def _fmt_mcap(v) -> str:
    try:
        fv = float(v)
        if not np.isfinite(fv) or fv <= 0:
            return "—"
        if fv >= 1e12:
            return f"${fv / 1e12:.2f}T"
        if fv >= 1e9:
            return f"${fv / 1e9:.1f}B"
        return f"${fv / 1e6:.0f}M"
    except Exception:
        return "—"


# -----------------------------------------------------------------------------
# Level 4 Header: Valuation 5Y Percentile + Next Earnings Countdown Cards
# -----------------------------------------------------------------------------

def render_level4_header_kpis(
    *,
    ticker: str,
    valuations: pd.DataFrame,
    single_fund: dict,
) -> None:
    """Display 4 compact KPI cards: TTM P/E 5Y percentile, Forward P/E vs 5Y mean, TTM P/S 5Y percentile, Next Earnings."""
    tpe_full = valuations["Trailing P/E"].dropna() if (valuations is not None and "Trailing P/E" in valuations.columns) else pd.Series(dtype=float)
    fpe_full = valuations["Forward P/E"].dropna() if (valuations is not None and "Forward P/E" in valuations.columns) else pd.Series(dtype=float)
    tps_full = valuations["Trailing P/S"].dropna() if (valuations is not None and "Trailing P/S" in valuations.columns) else pd.Series(dtype=float)

    cur_tpe = float(tpe_full.iloc[-1]) if not tpe_full.empty else single_fund.get("trailingPE")
    cur_fpe = float(fpe_full.iloc[-1]) if not fpe_full.empty else single_fund.get("forwardPE")
    cur_tps = float(tps_full.iloc[-1]) if not tps_full.empty else single_fund.get("trailingPS")

    pe_5y_mean = five_year_mean(tpe_full, positive_only=True)
    fpe_5y_mean = five_year_mean(fpe_full, positive_only=True) if len(fpe_full) >= 40 else None
    ps_5y_mean = five_year_mean(tps_full, positive_only=True)

    pe_5y_pct = five_year_percentile(tpe_full, cur_tpe, positive_only=True)
    ps_5y_pct = five_year_percentile(tps_full, cur_tps, positive_only=True)

    earn = next_earnings_info(ticker)

    c1, c2, c3, c4 = st.columns(4)

    # 1. TTM P/E 5Y Percentile
    with c1:
        pe_pct_lbl = f"{pe_5y_pct:.0f}%" if pe_5y_pct is not None else "—"
        pe_delta = None
        if cur_tpe is not None and np.isfinite(float(cur_tpe)):
            mean_note = f"5Y均值 {pe_5y_mean:.1f}x" if pe_5y_mean is not None else "5Y样本积累中"
            pe_delta = f"当前 {float(cur_tpe):.1f}x · {mean_note}"
        st.metric("TTM P/E 5Y 分位", pe_pct_lbl, delta=pe_delta, delta_color="off")

    # 2. Forward P/E vs 5Y Mean deviation
    with c2:
        ref_mean = fpe_5y_mean if fpe_5y_mean is not None else pe_5y_mean
        ref_tag = "Fwd 5Y均值" if fpe_5y_mean is not None else "TTM 5Y均值"
        if cur_fpe is not None and np.isfinite(float(cur_fpe)) and ref_mean is not None and ref_mean > 0:
            dev = float(cur_fpe) / ref_mean - 1.0
            dev_lbl = f"{dev:+.1%}"
            fpe_delta = f"当前 {float(cur_fpe):.1f}x vs {ref_tag} {ref_mean:.1f}x"
        elif cur_fpe is not None and np.isfinite(float(cur_fpe)):
            dev_lbl = f"{float(cur_fpe):.1f}x"
            fpe_delta = "历史均值积累中"
        else:
            dev_lbl = "—"
            fpe_delta = None
        st.metric("Forward P/E 较 5Y 均值", dev_lbl, delta=fpe_delta, delta_color="off")

    # 3. TTM P/S 5Y Percentile
    with c3:
        ps_pct_lbl = f"{ps_5y_pct:.0f}%" if ps_5y_pct is not None else "—"
        ps_delta = None
        if cur_tps is not None and np.isfinite(float(cur_tps)):
            mean_note = f"5Y均值 {ps_5y_mean:.1f}x" if ps_5y_mean is not None else "5Y样本积累中"
            ps_delta = f"当前 {float(cur_tps):.1f}x · {mean_note}"
        st.metric("TTM P/S 5Y 分位", ps_pct_lbl, delta=ps_delta, delta_color="off")

    # 4. Next Earnings Countdown
    with c4:
        days_u = earn.get("days_until")
        e_date = earn.get("date")
        e_est = earn.get("eps_estimate")
        if days_u is not None and e_date:
            cd_lbl = "今日发布" if days_u == 0 else f"还有 {days_u} 天"
            est_s = f" · 预期 ${e_est:.2f}" if e_est is not None else ""
            cd_delta = f"{e_date}{est_s}"
        else:
            cd_lbl = "待公布"
            cd_delta = "暂无已公告财报日"
        st.metric("下次财报倒计时", cd_lbl, delta=cd_delta, delta_color="off")


# -----------------------------------------------------------------------------
# Level 4 Peer Dual-Stock Overlay Comparison
# -----------------------------------------------------------------------------

def render_peer_comparison_panel(
    *,
    primary_ticker: str,
    peer_ticker: str,
    selected_range: str,
    prices: pd.DataFrame,
    primary_valuations: pd.DataFrame,
    primary_eps_rev: pd.DataFrame,
) -> None:
    """Overlay primary stock vs a chosen peer on Relative Performance, Valuation, EPS Revision, and KPIs."""
    st.markdown(f"#### 同板块双股叠加对比：{primary_ticker} vs {peer_ticker}")

    with st.spinner(f"正在加载对比标的 {peer_ticker} 的估值与预期数据..."):
        peer_valuations = valuation_history(peer_ticker)
        peer_eps_rev = eps_revision_trend(peer_ticker)

    c_primary, c_peer = "#3b82f6", "#f59e0b"

    col_a, col_b, col_c = st.columns(3, gap="medium")

    # 1) Relative Performance Overlay
    with col_a:
        st.markdown("**相对表现叠加（Base = 100）**")
        if primary_ticker in prices.columns and peer_ticker in prices.columns:
            pair_px = pd.concat(
                [
                    pd.to_numeric(prices[primary_ticker], errors="coerce").rename(primary_ticker),
                    pd.to_numeric(prices[peer_ticker], errors="coerce").rename(peer_ticker),
                ],
                axis=1,
            ).dropna()
            if not pair_px.empty:
                pair_px.index = pd.to_datetime(pair_px.index).tz_localize(None).normalize()
                pair_px = pair_px[~pair_px.index.duplicated(keep="last")].sort_index()
                st_dt = range_start(pair_px.index.max(), selected_range)
                if st_dt is not None:
                    pair_px = pair_px.loc[pair_px.index >= st_dt]
            if len(pair_px) >= 2:
                norm_pair = pair_px.div(pair_px.iloc[0]).mul(100.0)
                f_rel = go.Figure()
                r_items: list[tuple[float, str, str]] = []
                for sym, col_hex in ((primary_ticker, c_primary), (peer_ticker, c_peer)):
                    s = norm_pair[sym].dropna()
                    f_rel.add_trace(
                        go.Scatter(
                            x=s.index,
                            y=s.values,
                            mode="lines",
                            name=sym,
                            line=dict(color=col_hex, width=2.2),
                            customdata=s.values - 100.0,
                            hovertemplate="%{y:.1f} (%{customdata:+.1f}%)<extra>" + sym + "</extra>",
                        )
                    )
                    if not s.empty:
                        lv = float(s.iloc[-1])
                        r_items.append((lv, f"{lv - 100.0:+.1f}%", col_hex))
                f_rel.add_hline(y=100, line_width=1, line_dash="dot", line_color="rgba(148,163,184,0.4)")
                _add_right_end_labels(f_rel, r_items, float(norm_pair.min().min()), float(norm_pair.max().max()))
                style_level4_chart(f_rel, height=270, yaxis_title="Base = 100", showlegend=True)
                f_rel.update_layout(margin=dict(l=14, r=74, t=42, b=30))
                brks = _daily_rangebreaks(norm_pair.index)
                if brks:
                    f_rel.update_xaxes(rangebreaks=brks)
                st.plotly_chart(f_rel, use_container_width=True, config={"displaylogo": False})
            else:
                st.caption("所选区间共同价格数据不足。")
        else:
            st.caption("缺少价格序列。")

    # 2) Forward P/E (fallback TTM P/E) Overlay
    with col_b:
        p1_vis = clip_to_range(primary_valuations, selected_range) if primary_valuations is not None and not primary_valuations.empty else pd.DataFrame()
        p2_vis = clip_to_range(peer_valuations, selected_range) if peer_valuations is not None and not peer_valuations.empty else pd.DataFrame()

        # Prefer Forward P/E when both have >=2 points, else Trailing P/E
        p1_fpe = p1_vis["Forward P/E"].dropna() if "Forward P/E" in p1_vis.columns else pd.Series(dtype=float)
        p2_fpe = p2_vis["Forward P/E"].dropna() if "Forward P/E" in p2_vis.columns else pd.Series(dtype=float)
        use_fwd = len(p1_fpe) >= 2 and len(p2_fpe) >= 2
        val_col = "Forward P/E" if use_fwd else "Trailing P/E"
        st.markdown(f"**{val_col} 走势叠加**")

        s1 = p1_vis[val_col].dropna() if val_col in p1_vis.columns else pd.Series(dtype=float)
        s2 = p2_vis[val_col].dropna() if val_col in p2_vis.columns else pd.Series(dtype=float)
        if not s1.empty or not s2.empty:
            f_val = go.Figure()
            y_all: list[float] = []
            r_items_v: list[tuple[float, str, str]] = []
            for sym, ser, col_hex in ((primary_ticker, s1, c_primary), (peer_ticker, s2, c_peer)):
                if ser.empty:
                    continue
                f_val.add_trace(
                    go.Scatter(
                        x=ser.index,
                        y=ser.values,
                        mode="lines",
                        name=sym,
                        line=dict(color=col_hex, width=2.2),
                        hovertemplate="%{y:.1f}x<extra>" + sym + "</extra>",
                    )
                )
                y_all.extend(ser.values.tolist())
                r_items_v.append((float(ser.iloc[-1]), f"{float(ser.iloc[-1]):.1f}x", col_hex))
            if y_all:
                _add_right_end_labels(f_val, r_items_v, min(y_all), max(y_all))
            style_level4_chart(f_val, height=270, yaxis_title=f"{val_col} (x)", showlegend=True)
            f_val.update_layout(margin=dict(l=14, r=72, t=42, b=30))
            ref_idx = s1.index if not s1.empty else s2.index
            brks_v = _daily_rangebreaks(ref_idx)
            if brks_v:
                f_val.update_xaxes(rangebreaks=brks_v)
            st.plotly_chart(f_val, use_container_width=True, config={"displaylogo": False})
        else:
            st.caption("暂无可对比的 P/E 历史序列。")

    # 3) FY1 EPS Consensus Revision Overlay (% change from window start so scales are comparable)
    with col_c:
        st.markdown("**FY1 EPS 预期修订对比（较起点 %）**")
        r1 = pd.to_numeric(primary_eps_rev["FY1 EPS"], errors="coerce").dropna() if (primary_eps_rev is not None and "FY1 EPS" in primary_eps_rev.columns) else pd.Series(dtype=float)
        r2 = pd.to_numeric(peer_eps_rev["FY1 EPS"], errors="coerce").dropna() if (peer_eps_rev is not None and "FY1 EPS" in peer_eps_rev.columns) else pd.Series(dtype=float)
        if len(r1) >= 2 or len(r2) >= 2:
            f_rev = go.Figure()
            y_rev_all: list[float] = []
            r_items_e: list[tuple[float, str, str]] = []
            for sym, ser, col_hex in ((primary_ticker, r1, c_primary), (peer_ticker, r2, c_peer)):
                if len(ser) < 2 or abs(float(ser.iloc[0])) < 1e-6:
                    continue
                base_e = abs(float(ser.iloc[0]))
                chg_pct = (ser - float(ser.iloc[0])) / base_e * 100.0
                f_rev.add_trace(
                    go.Scatter(
                        x=ser.index,
                        y=chg_pct.values,
                        mode="lines+markers",
                        name=sym,
                        line=dict(color=col_hex, width=2.2),
                        marker=dict(size=5.5, color=col_hex),
                        customdata=ser.values,
                        hovertemplate="%{y:+.1f}% ($%{customdata:.2f})<extra>" + sym + "</extra>",
                    )
                )
                y_rev_all.extend(chg_pct.values.tolist())
                r_items_e.append((float(chg_pct.iloc[-1]), f"{float(chg_pct.iloc[-1]):+.1f}%", col_hex))
            f_rev.add_hline(y=0, line_width=1, line_dash="dot", line_color="rgba(148,163,184,0.4)")
            if y_rev_all:
                _add_right_end_labels(f_rev, r_items_e, min(y_rev_all), max(y_rev_all))
            style_level4_chart(f_rev, height=270, yaxis_title="FY1 EPS 修订 (%)", showlegend=True)
            f_rev.update_layout(margin=dict(l=14, r=74, t=42, b=30))
            st.plotly_chart(f_rev, use_container_width=True, config={"displaylogo": False})
        else:
            st.caption("暂无可对比的 EPS 修订历史。")

    # Compact side-by-side KPI comparison table
    gv_df = sector_growth_valuation_table((primary_ticker, peer_ticker))
    if not gv_df.empty:
        disp = pd.DataFrame(
            {
                "Ticker": gv_df["Ticker"],
                "市值": [_fmt_mcap(v) for v in gv_df["Market Cap"]],
                "Forward P/E": [_fmt_pe(v) for v in gv_df["Forward P/E"]],
                "Trailing P/E": [_fmt_pe(v) for v in gv_df["Trailing P/E"]],
                "Forward P/S": [_fmt_pe(v) for v in gv_df["Forward P/S"]],
                "FY1 EPS YoY": [_fmt_growth_tag(v if pd.notna(v) else None) for v in gv_df["FY1 EPS YoY"]],
                "PEG (Fwd)": [f"{float(v):.2f}x" if pd.notna(v) and np.isfinite(v) else "—" for v in gv_df["PEG (Fwd)"]],
                "Revenue YoY": [_fmt_growth_tag(v if pd.notna(v) else None) for v in gv_df["Revenue YoY"]],
                "Gross Margin": [f"{float(v)*100:.1f}%" if pd.notna(v) and np.isfinite(v) else "—" for v in gv_df["Gross Margin"]],
                "Operating Margin": [f"{float(v)*100:.1f}%" if pd.notna(v) and np.isfinite(v) else "—" for v in gv_df["Operating Margin"]],
                "FCF Margin": [f"{float(v)*100:.1f}%" if pd.notna(v) and np.isfinite(v) else "—" for v in gv_df["FCF Margin"]],
            }
        )
        st.dataframe(disp, use_container_width=True, hide_index=True)

    level4_divider()


# -----------------------------------------------------------------------------
# Main Level 4 Fundamentals Renderer (Charts 2 .. 11)
# -----------------------------------------------------------------------------

def render_level4_fundamentals(
    *,
    ticker: str,
    sector_name: str,
    selected_range: str,
    show_5y_mean: bool,
    show_earnings_vlines: bool,
    prices: pd.DataFrame,
    benchmarks: pd.DataFrame,
    caps: dict[str, float],
    sectors: dict[str, list[tuple[str, str]]],
    valuations: pd.DataFrame,
    eps_df: pd.DataFrame,
    eps_revision_df: pd.DataFrame,
    eps_ctx: dict,
    event_snapshot: dict,
    cashflow_df: pd.DataFrame,
    single_fund: dict,
) -> None:
    """Render Level 4 Charts 2..11 (Relative Perf, P/E, P/S, Revenue/Margins, EPS, Revisions, Events, Cash/Debt)."""

    # 2. Relative Performance
    level4_heading(2, f"{ticker} 相对表现")
    stock_rel = prices[ticker].dropna().rename(ticker) if ticker in prices.columns else pd.Series(dtype=float)
    spx_rel = benchmarks["^GSPC"].dropna().rename("S&P 500") if "^GSPC" in benchmarks.columns else pd.Series(dtype=float)
    ndx_rel = benchmarks["^NDX"].dropna().rename("Nasdaq 100") if "^NDX" in benchmarks.columns else pd.Series(dtype=float)

    sector_members = [t for t, _ in sectors[sector_name]]
    sector_rel = build_sector_index(prices, sector_members, caps).rename("所属AI板块")

    rel_parts = [x for x in [stock_rel, spx_rel, ndx_rel, sector_rel] if x is not None and not x.empty]
    if len(rel_parts) >= 2:
        rel_df = pd.concat(rel_parts, axis=1).sort_index()
        rel_df.index = pd.to_datetime(rel_df.index).tz_localize(None).normalize()
        rel_df = rel_df[~rel_df.index.duplicated(keep="last")]
        last_date = rel_df.index.max()
        rel_start = range_start(last_date, selected_range)
        if rel_start is not None:
            rel_df = rel_df.loc[rel_df.index >= rel_start]
        rel_df = rel_df.dropna()
        if not rel_df.empty:
            base_vals = rel_df.iloc[0].replace(0, np.nan)
            rel_norm = rel_df.div(base_vals).mul(100.0).dropna(how="all")
            rel_colors = {
                ticker: "#3b82f6",
                "所属AI板块": "#a855f7",
                "Nasdaq 100": "#10b981",
                "S&P 500": "#f59e0b",
            }
            rel_fig = go.Figure()
            right_rel_items: list[tuple[float, str, str]] = []
            for col in rel_norm.columns:
                c = rel_colors.get(col, "#94a3b8")
                width = 2.6 if col == ticker else 1.8
                delta_pct = rel_norm[col] - 100.0
                rel_fig.add_trace(
                    go.Scatter(
                        x=rel_norm.index,
                        y=rel_norm[col],
                        mode="lines",
                        name=col,
                        line=dict(color=c, width=width),
                        customdata=delta_pct,
                        hovertemplate="%{y:.1f} (%{customdata:+.1f}%)<extra>" + col + "</extra>",
                    )
                )
                col_clean = rel_norm[col].dropna()
                if not col_clean.empty:
                    last_v = float(col_clean.iloc[-1])
                    right_rel_items.append((last_v, f"{last_v - 100.0:+.1f}%", c))

            rel_fig.add_hline(y=100, line_width=1, line_dash="dot", line_color="rgba(148,163,184,0.45)")
            y_min_rel = float(rel_norm.min().min())
            y_max_rel = float(rel_norm.max().max())
            _add_earnings_vlines(rel_fig, eps_df, rel_norm.index, show_earnings_vlines=show_earnings_vlines, y_top=y_max_rel)
            _add_right_end_labels(rel_fig, right_rel_items, y_min_rel, y_max_rel)
            style_level4_chart(rel_fig, height=340, yaxis_title="Normalized = 100", showlegend=True)
            rel_fig.update_layout(margin=dict(l=18, r=84, t=48, b=38))
            rel_breaks = _daily_rangebreaks(rel_norm.index)
            if rel_breaks:
                rel_fig.update_xaxes(rangebreaks=rel_breaks)
            st.plotly_chart(rel_fig, use_container_width=True, config={"displaylogo": False})
            st.caption("所有序列在所选期间首个共同交易日归一化为 100（已隐藏非交易日）；右侧同色数字为相对基准点位的累计涨跌幅，蓝色竖虚线为历史财报发布日。")
        else:
            st.caption("所选区间没有足够的共同历史数据用于相对表现比较。")
    else:
        st.caption("缺少足够的价格历史序列，无法绘制相对表现图。")
    level4_divider()

    # 3 & 4. Multi-year Valuation History: P/E & Forward P/E, P/S & Forward P/S
    visible_val = clip_to_range(valuations, selected_range) if valuations is not None and not valuations.empty else valuations

    level4_heading(3, f"{ticker} P/E & Forward P/E")
    tpe_full = valuations["Trailing P/E"].dropna() if (valuations is not None and "Trailing P/E" in valuations.columns) else pd.Series(dtype=float)
    fpe_full = valuations["Forward P/E"].dropna() if (valuations is not None and "Forward P/E" in valuations.columns) else pd.Series(dtype=float)
    tpe_vis = visible_val["Trailing P/E"].dropna() if (visible_val is not None and "Trailing P/E" in visible_val.columns) else pd.Series(dtype=float)
    fpe_vis = visible_val["Forward P/E"].dropna() if (visible_val is not None and "Forward P/E" in visible_val.columns) else pd.Series(dtype=float)
    cur_tpe = float(tpe_full.iloc[-1]) if not tpe_full.empty else single_fund.get("trailingPE")
    cur_fpe = float(fpe_full.iloc[-1]) if not fpe_full.empty else single_fund.get("forwardPE")

    if not tpe_vis.empty or len(fpe_vis) >= 2:
        pe_fig = go.Figure()
        y_vals_pe: list[float] = []
        right_pe_items: list[tuple[float, str, str]] = []
        x_idx_pe = tpe_vis.index if not tpe_vis.empty else fpe_vis.index

        if not tpe_vis.empty:
            pe_fig.add_trace(
                go.Scatter(
                    x=tpe_vis.index,
                    y=tpe_vis.values,
                    mode="lines",
                    name="P/E (TTM)",
                    line=dict(color="#3b82f6", width=2.1),
                    hovertemplate="%{y:.1f}x<extra>P/E (TTM)</extra>",
                )
            )
            y_vals_pe.extend(tpe_vis.values.tolist())
            right_pe_items.append((float(tpe_vis.iloc[-1]), f"{float(tpe_vis.iloc[-1]):.1f}x", "#3b82f6"))

        if len(fpe_vis) >= 2:
            pe_fig.add_trace(
                go.Scatter(
                    x=fpe_vis.index,
                    y=fpe_vis.values,
                    mode="lines",
                    name="Forward P/E",
                    line=dict(color="#f59e0b", width=1.9),
                    hovertemplate="%{y:.1f}x<extra>Forward P/E</extra>",
                )
            )
            y_vals_pe.extend(fpe_vis.values.tolist())
            right_pe_items.append((float(fpe_vis.iloc[-1]), f"{float(fpe_vis.iloc[-1]):.1f}x", "#f59e0b"))
        elif cur_fpe is not None and np.isfinite(float(cur_fpe)):
            pe_fig.add_hline(
                y=float(cur_fpe),
                line_width=1.4,
                line_dash="dot",
                line_color="#f59e0b",
                annotation_text="Forward P/E",
                annotation_position="bottom left",
                annotation_font=dict(size=10.5, color="#f59e0b"),
            )
            y_vals_pe.append(float(cur_fpe))
            right_pe_items.append((float(cur_fpe), f"{float(cur_fpe):.1f}x", "#f59e0b"))

        pe_5y = five_year_mean(tpe_full, positive_only=True)
        fpe_5y = five_year_mean(fpe_full, positive_only=True) if len(fpe_full) >= 40 else None
        if pe_5y is not None:
            _add_5y_mean_hline(pe_fig, pe_5y, show_5y_mean=show_5y_mean, label=f"5Y 均值 (TTM P/E): {pe_5y:.1f}x", color="rgba(148, 163, 184, 0.90)", position="top left")
            y_vals_pe.append(pe_5y)
        if fpe_5y is not None:
            _add_5y_mean_hline(pe_fig, fpe_5y, show_5y_mean=show_5y_mean, label=f"5Y 均值 (Fwd P/E): {fpe_5y:.1f}x", color="rgba(245, 158, 11, 0.80)", position="bottom left")
            y_vals_pe.append(fpe_5y)

        y_min_pe = min(y_vals_pe) if y_vals_pe else 0.0
        y_max_pe = max(y_vals_pe) if y_vals_pe else 1.0
        _add_earnings_vlines(pe_fig, eps_df, x_idx_pe, show_earnings_vlines=show_earnings_vlines, y_top=y_max_pe)
        _add_right_end_labels(pe_fig, right_pe_items, y_min_pe, y_max_pe)
        style_level4_chart(pe_fig, height=320, yaxis_title="P/E (x)", showlegend=True)
        pe_fig.update_layout(margin=dict(l=18, r=82, t=48, b=38))
        pe_breaks = _daily_rangebreaks(x_idx_pe)
        if pe_breaks:
            pe_fig.update_xaxes(rangebreaks=pe_breaks)
        st.plotly_chart(pe_fig, use_container_width=True, config={"displaylogo": False})

        pe_summary = []
        if cur_tpe is not None and np.isfinite(float(cur_tpe)):
            pe_summary.append(f"当前 P/E (TTM)：**{float(cur_tpe):.1f}x**")
        if cur_fpe is not None and np.isfinite(float(cur_fpe)):
            pe_summary.append(f"当前 Forward P/E：**{float(cur_fpe):.1f}x**")
        if pe_5y is not None:
            diff_note = (
                f"（较5年均值 {(float(cur_tpe)/pe_5y - 1.0):+.1%}）"
                if (cur_tpe is not None and np.isfinite(float(cur_tpe)) and pe_5y > 0)
                else ""
            )
            pe_summary.append(f"5年均值 (TTM)：**{pe_5y:.1f}x**{diff_note}")
        st.caption(" · ".join(pe_summary) + "（已隐藏非交易日；右侧同色数字为最新值）。")
    else:
        st.caption(
            f"{ticker}：暂无可用的 P/E 历史序列"
            + (f"（当前 Forward P/E: {_fmt_pe(cur_fpe)}）" if cur_fpe else "。")
        )
    level4_divider()

    level4_heading(4, f"{ticker} P/S & Forward P/S")
    tps_full = valuations["Trailing P/S"].dropna() if (valuations is not None and "Trailing P/S" in valuations.columns) else pd.Series(dtype=float)
    fps_full = valuations["Forward P/S"].dropna() if (valuations is not None and "Forward P/S" in valuations.columns) else pd.Series(dtype=float)
    tps_vis = visible_val["Trailing P/S"].dropna() if (visible_val is not None and "Trailing P/S" in visible_val.columns) else pd.Series(dtype=float)
    fps_vis = visible_val["Forward P/S"].dropna() if (visible_val is not None and "Forward P/S" in visible_val.columns) else pd.Series(dtype=float)
    cur_tps = float(tps_full.iloc[-1]) if not tps_full.empty else single_fund.get("trailingPS")
    cur_fps = float(fps_full.iloc[-1]) if not fps_full.empty else single_fund.get("forwardPS")

    if not tps_vis.empty or len(fps_vis) >= 2:
        ps_fig = go.Figure()
        y_vals_ps: list[float] = []
        right_ps_items: list[tuple[float, str, str]] = []
        x_idx_ps = tps_vis.index if not tps_vis.empty else fps_vis.index

        if not tps_vis.empty:
            ps_fig.add_trace(
                go.Scatter(
                    x=tps_vis.index,
                    y=tps_vis.values,
                    mode="lines",
                    name="P/S (TTM)",
                    line=dict(color="#3b82f6", width=2.1),
                    hovertemplate="%{y:.1f}x<extra>P/S (TTM)</extra>",
                )
            )
            y_vals_ps.extend(tps_vis.values.tolist())
            right_ps_items.append((float(tps_vis.iloc[-1]), f"{float(tps_vis.iloc[-1]):.1f}x", "#3b82f6"))

        if len(fps_vis) >= 2:
            ps_fig.add_trace(
                go.Scatter(
                    x=fps_vis.index,
                    y=fps_vis.values,
                    mode="lines",
                    name="Forward P/S",
                    line=dict(color="#f59e0b", width=1.9),
                    hovertemplate="%{y:.1f}x<extra>Forward P/S</extra>",
                )
            )
            y_vals_ps.extend(fps_vis.values.tolist())
            right_ps_items.append((float(fps_vis.iloc[-1]), f"{float(fps_vis.iloc[-1]):.1f}x", "#f59e0b"))
        elif cur_fps is not None and np.isfinite(float(cur_fps)):
            ps_fig.add_hline(
                y=float(cur_fps),
                line_width=1.4,
                line_dash="dot",
                line_color="#f59e0b",
                annotation_text="Forward P/S",
                annotation_position="bottom left",
                annotation_font=dict(size=10.5, color="#f59e0b"),
            )
            y_vals_ps.append(float(cur_fps))
            right_ps_items.append((float(cur_fps), f"{float(cur_fps):.1f}x", "#f59e0b"))

        ps_5y = five_year_mean(tps_full, positive_only=True)
        if ps_5y is not None:
            _add_5y_mean_hline(ps_fig, ps_5y, show_5y_mean=show_5y_mean, label=f"5Y 均值 (TTM P/S): {ps_5y:.1f}x", color="rgba(148, 163, 184, 0.90)", position="top left")
            y_vals_ps.append(ps_5y)

        y_min_ps = min(y_vals_ps) if y_vals_ps else 0.0
        y_max_ps = max(y_vals_ps) if y_vals_ps else 1.0
        _add_earnings_vlines(ps_fig, eps_df, x_idx_ps, show_earnings_vlines=show_earnings_vlines, y_top=y_max_ps)
        _add_right_end_labels(ps_fig, right_ps_items, y_min_ps, y_max_ps)
        style_level4_chart(ps_fig, height=320, yaxis_title="P/S (x)", showlegend=True)
        ps_fig.update_layout(margin=dict(l=18, r=82, t=48, b=38))
        ps_breaks = _daily_rangebreaks(x_idx_ps)
        if ps_breaks:
            ps_fig.update_xaxes(rangebreaks=ps_breaks)
        st.plotly_chart(ps_fig, use_container_width=True, config={"displaylogo": False})

        ps_summary = []
        if cur_tps is not None and np.isfinite(float(cur_tps)):
            ps_summary.append(f"当前 P/S (TTM)：**{float(cur_tps):.1f}x**")
        if cur_fps is not None and np.isfinite(float(cur_fps)):
            ps_summary.append(f"当前 Forward P/S：**{float(cur_fps):.1f}x**")
        if ps_5y is not None:
            diff_note = (
                f"（较5年均值 {(float(cur_tps)/ps_5y - 1.0):+.1%}）"
                if (cur_tps is not None and np.isfinite(float(cur_tps)) and ps_5y > 0)
                else ""
            )
            ps_summary.append(f"5年均值 (TTM)：**{ps_5y:.1f}x**{diff_note}")
        st.caption(" · ".join(ps_summary) + "（已隐藏非交易日；右侧同色数字为最新值）。")
    else:
        st.caption(
            f"{ticker}：暂无可用的 P/S 历史序列"
            + (f"（当前 Forward P/S: {_fmt_pe(cur_fps)}）" if cur_fps else "。")
        )
    level4_divider()

    # 4b. Price Return Decomposition (EPS Growth vs P/E Multiple Expansion) across multiple horizons
    st.markdown(f'<div class="level3-chart-title">4b. {ticker} 股价涨幅拆解（EPS 增长贡献 vs P/E 估值扩张贡献）</div>', unsafe_allow_html=True)
    decomp_horizons: list[str] = []
    if selected_range in {"3M", "6M"}:
        decomp_horizons.append(selected_range)
    for h_lbl in ("YTD", "1Y", "3Y", "5Y"):
        if h_lbl not in decomp_horizons:
            decomp_horizons.append(h_lbl)
    stock_px_s = prices[ticker].dropna() if (prices is not None and ticker in prices.columns) else None
    decomp_df = stock_return_decomposition_horizons(
        ticker,
        tuple(decomp_horizons),
        price_series=stock_px_s,
        valuations=valuations,
    )
    if decomp_df is not None and not decomp_df.empty:
        d_eps = decomp_df["EPS Contrib"] * 100.0
        d_pe = decomp_df["PE Contrib"] * 100.0
        d_tot = decomp_df["Total Return"] * 100.0
        d_custom = [
            [
                str(r["Horizon"]),
                f"{r['Start Date']} → {r['End Date']}",
                f"{r['Total Return']*100:+.1f}%",
                f"{r['EPS Contrib']*100:+.1f}%",
                f"{r['EPS Change']*100:+.1f}%",
                f"{r['PE Contrib']*100:+.1f}%",
                f"{r['PE Start']:.1f}x → {r['PE End']:.1f}x ({r['PE Change']*100:+.1f}%)",
                str(r["Driver"]),
            ]
            for _, r in decomp_df.iterrows()
        ]
        dec_fig = go.Figure()
        dec_fig.add_trace(
            go.Bar(
                x=decomp_df["Horizon"],
                y=d_eps,
                name="EPS 增长贡献（盈利驱动）",
                marker_color="rgba(59, 130, 246, 0.80)",
                text=[f"<b>{v:+.1f}%</b>" if abs(v) >= 4.0 else "" for v in d_eps],
                textposition="inside",
                textfont=dict(color="#eff6ff", size=10.5),
                customdata=d_custom,
                hovertemplate=(
                    "<b>%{customdata[0]}</b>（%{customdata[1]}）· %{customdata[7]}<br>"
                    "EPS 增长贡献: <b>%{customdata[3]}</b>（实际 EPS 变动 %{customdata[4]}）<extra></extra>"
                ),
            )
        )
        dec_fig.add_trace(
            go.Bar(
                x=decomp_df["Horizon"],
                y=d_pe,
                name="P/E 估值贡献（倍数扩张/压缩）",
                marker_color="rgba(245, 158, 11, 0.82)",
                text=[f"<b>{v:+.1f}%</b>" if abs(v) >= 4.0 else "" for v in d_pe],
                textposition="inside",
                textfont=dict(color="#111827", size=10.5),
                customdata=d_custom,
                hovertemplate=(
                    "<b>%{customdata[0]}</b>（%{customdata[1]}）· %{customdata[7]}<br>"
                    "P/E 估值贡献: <b>%{customdata[5]}</b>（P/E %{customdata[6]}）<extra></extra>"
                ),
            )
        )
        dec_fig.add_trace(
            go.Scatter(
                x=decomp_df["Horizon"],
                y=d_tot,
                mode="markers+text",
                name="股价总涨幅",
                marker=dict(symbol="diamond", size=9.5, color="#f8fafc", line=dict(color="#0f172a", width=1.4)),
                text=[f"<b>{v:+.1f}%</b>" for v in d_tot],
                textposition=["top center" if v >= 0 else "bottom center" for v in d_tot],
                textfont=dict(color="#f8fafc", size=11),
                cliponaxis=False,
                customdata=d_custom,
                hovertemplate=(
                    "<b>%{customdata[0]}</b> 总涨幅: <b>%{customdata[2]}</b>（%{customdata[7]}）<br>"
                    "EPS 贡献 %{customdata[3]} + P/E 贡献 %{customdata[5]}<extra></extra>"
                ),
            )
        )
        dec_fig.add_hline(y=0, line_width=1, line_dash="dot", line_color="rgba(148,163,184,0.5)")
        style_level4_chart(dec_fig, height=340, yaxis_title="Return Contribution (%)", showlegend=True)
        dec_fig.update_layout(barmode="relative", margin=dict(l=22, r=22, t=58, b=36))
        dec_fig.update_yaxes(ticksuffix="%")
        st.plotly_chart(dec_fig, use_container_width=True, config={"displaylogo": False})

        dec_table = pd.DataFrame(
            {
                "区间": decomp_df["Horizon"],
                "日期范围": [f"{s} → {e}" for s, e in zip(decomp_df["Start Date"], decomp_df["End Date"])],
                "股价总涨幅": [f"{v*100:+.1f}%" for v in decomp_df["Total Return"]],
                "EPS 增长贡献": [f"{v*100:+.1f}%" for v in decomp_df["EPS Contrib"]],
                "实际 EPS 变动": [f"{v*100:+.1f}%" for v in decomp_df["EPS Change"]],
                "P/E 估值贡献": [f"{v*100:+.1f}%" for v in decomp_df["PE Contrib"]],
                "P/E 倍数变化": [f"{a:.1f}x → {b:.1f}x" for a, b in zip(decomp_df["PE Start"], decomp_df["PE End"])],
                "驱动归因": decomp_df["Driver"],
            }
        )
        st.dataframe(dec_table, use_container_width=True, hide_index=True)
        st.caption("基于复权股价与 TTM P/E 的对数比例归因（EPS 增长贡献 + P/E 估值贡献 = 股价总涨幅，自动免疫拆股影响）。")
    else:
        st.caption(f"{ticker}：当前暂无足够的正盈利 TTM P/E 历史用于股价涨幅拆解。")
    level4_divider()

    # 5. Revenue, Net Profit & Profitability (Gross / Operating / Net Profit Margin)
    level4_heading(5, f"{ticker} Revenue, Net Profit & 盈利能力（Gross / Operating / Net Margin）")
    rev_freq_choice = st.radio(
        "财报口径",
        ["季度（看增速拐点）", "年度 + TTM（看5年趋势）"],
        horizontal=True,
        key="l4_rev_freq",
        label_visibility="collapsed",
    )
    is_quarterly = rev_freq_choice.startswith("季度")
    rev_df = revenue_profitability_history(ticker, freq="quarterly" if is_quarterly else "annual")
    if rev_df is None or rev_df.empty or not rev_df["Revenue"].notna().any():
        alt_freq = "annual" if is_quarterly else "quarterly"
        rev_df = revenue_profitability_history(ticker, freq=alt_freq)
        is_quarterly = (alt_freq == "quarterly")

    if rev_df is not None and not rev_df.empty and rev_df["Revenue"].notna().any():
        rev_b = pd.to_numeric(rev_df["Revenue"], errors="coerce") / 1e9
        ni_b = pd.to_numeric(rev_df["Net Income"], errors="coerce") / 1e9
        gm_pct = pd.to_numeric(rev_df["Gross Margin"], errors="coerce") * 100.0
        om_pct = pd.to_numeric(rev_df["Operating Margin"], errors="coerce") * 100.0
        nm_pct = pd.to_numeric(rev_df["Net Margin"], errors="coerce") * 100.0

        yoy_lag = 4 if is_quarterly else 1
        rev_yoy = _series_yoy_list(rev_b, lag=yoy_lag)
        rev_qoq = _series_yoy_list(rev_b, lag=1) if is_quarterly else [None] * len(rev_b)
        ni_yoy = _series_yoy_list(ni_b, lag=yoy_lag, require_positive_base=False)
        ni_qoq = _series_yoy_list(ni_b, lag=1, require_positive_base=False) if is_quarterly else [None] * len(ni_b)

        # Compute 5Y annual YoY & 5Y mean margins from annual+TTM data for stable legend anchors
        rev_ann_df = revenue_profitability_history(ticker, freq="annual")
        rev_5y_yoy = _annual_yoy_mean(pd.to_numeric(rev_ann_df["Revenue"], errors="coerce")) if not rev_ann_df.empty else None
        ni_5y_yoy = _annual_yoy_mean(pd.to_numeric(rev_ann_df["Net Income"], errors="coerce"), require_positive_base=False) if not rev_ann_df.empty else None
        gm_5y_avg = five_year_mean(pd.to_numeric(rev_ann_df["Gross Margin"], errors="coerce") * 100.0) if not rev_ann_df.empty else five_year_mean(gm_pct)
        om_5y_avg = five_year_mean(pd.to_numeric(rev_ann_df["Operating Margin"], errors="coerce") * 100.0) if not rev_ann_df.empty else five_year_mean(om_pct)
        nm_5y_avg = five_year_mean(pd.to_numeric(rev_ann_df["Net Margin"], errors="coerce") * 100.0) if not rev_ann_df.empty else five_year_mean(nm_pct)

        rev_leg = f"Revenue (5Y YoY均值 {_fmt_growth_tag(rev_5y_yoy)})" if rev_5y_yoy is not None else "Revenue"
        ni_leg = f"Net Profit (5Y YoY均值 {_fmt_growth_tag(ni_5y_yoy)})" if ni_5y_yoy is not None else "Net Profit"
        gm_leg = f"Gross Margin (5Y均值 {gm_5y_avg:.1f}%)" if gm_5y_avg is not None else "Gross Margin"
        om_leg = f"Operating Margin (5Y均值 {om_5y_avg:.1f}%)" if om_5y_avg is not None else "Operating Margin"
        nm_leg = f"Net Profit Margin (5Y均值 {nm_5y_avg:.1f}%)" if nm_5y_avg is not None else "Net Profit Margin"

        def _bar_growth_labels(series_b: pd.Series, yoy_list: list, qoq_list: list) -> tuple[list[str], list[list[str]]]:
            txts: list[str] = []
            cust: list[list[str]] = []
            for v, gy, gq in zip(series_b, yoy_list, qoq_list):
                cust.append([_fmt_growth_tag(gy), _fmt_growth_tag(gq)])
                if pd.notna(v):
                    if is_quarterly:
                        if gy is not None and gq is not None:
                            txts.append(f"<b>{v:.2f}</b><br><b>({_fmt_growth_tag(gy, decimals=0)}, {_fmt_growth_tag(gq, decimals=0)})</b>")
                        elif gq is not None:
                            txts.append(f"<b>{v:.2f}</b><br><b>(QoQ {_fmt_growth_tag(gq, decimals=0)})</b>")
                        else:
                            txts.append(f"<b>{v:.2f}</b>")
                    else:
                        if gy is not None:
                            txts.append(f"<b>{v:.1f}</b><br><b>({_fmt_growth_tag(gy, decimals=0)})</b>")
                        else:
                            txts.append(f"<b>{v:.1f}</b>")
                else:
                    txts.append("")
            return txts, cust

        rev_texts, rev_custom = _bar_growth_labels(rev_b, rev_yoy, rev_qoq)
        ni_texts, ni_custom = _bar_growth_labels(ni_b, ni_yoy, ni_qoq)

        rp_fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.16,
            row_heights=[0.52, 0.48],
        )
        rp_fig.add_trace(
            go.Bar(
                x=rev_df.index,
                y=rev_b,
                name=rev_leg,
                marker_color="rgba(59, 130, 246, 0.78)",
                text=rev_texts,
                textposition="outside",
                textfont=dict(color="#60a5fa", size=10),
                cliponaxis=False,
                customdata=rev_custom,
                hovertemplate=(
                    "<b>$%{y:.2f}B</b> (YoY %{customdata[0]}, QoQ %{customdata[1]})<extra>Revenue</extra>"
                    if is_quarterly
                    else "<b>$%{y:.2f}B</b> (YoY %{customdata[0]})<extra>Revenue</extra>"
                ),
            ),
            row=1,
            col=1,
        )
        if ni_b.notna().any():
            rp_fig.add_trace(
                go.Bar(
                    x=rev_df.index,
                    y=ni_b,
                    name=ni_leg,
                    marker_color="rgba(16, 185, 129, 0.78)",
                    text=ni_texts,
                    textposition="outside",
                    textfont=dict(color="#34d399", size=10),
                    cliponaxis=False,
                    customdata=ni_custom,
                    hovertemplate=(
                        "<b>$%{y:.2f}B</b> (YoY %{customdata[0]}, QoQ %{customdata[1]})<extra>Net Profit</extra>"
                        if is_quarterly
                        else "<b>$%{y:.2f}B</b> (YoY %{customdata[0]})<extra>Net Profit</extra>"
                    ),
                ),
                row=1,
                col=1,
            )
        rp_fig.add_hline(y=0, line_width=1, line_dash="dot", line_color="rgba(148,163,184,0.4)", row=1, col=1)

        gm_yoy = _series_yoy_list(gm_pct, lag=yoy_lag, require_positive_base=False)
        om_yoy = _series_yoy_list(om_pct, lag=yoy_lag, require_positive_base=False)
        nm_yoy = _series_yoy_list(nm_pct, lag=yoy_lag, require_positive_base=False)

        margin_specs = [
            ("Gross Margin", gm_leg, gm_pct, gm_yoy, "#3b82f6", "#60a5fa", "top left"),
            ("Operating Margin", om_leg, om_pct, om_yoy, "#f59e0b", "#fbbf24", "top right"),
            ("Net Profit Margin", nm_leg, nm_pct, nm_yoy, "#10b981", "#34d399", "bottom left"),
        ]
        for m_short, m_leg, m_vals, m_yoy, l_col, t_col, t_pos in margin_specs:
            if not m_vals.notna().any():
                continue
            rp_fig.add_trace(
                go.Scatter(
                    x=rev_df.index,
                    y=m_vals,
                    mode="lines+markers+text",
                    name=m_leg,
                    line=dict(color=l_col, width=2.3),
                    marker=dict(color=l_col, size=6.5),
                    text=[f"<b>{v:.1f}%</b>" if pd.notna(v) else "" for v in m_vals],
                    textposition=t_pos,
                    textfont=dict(color=t_col, size=10.5),
                    cliponaxis=False,
                    customdata=[_fmt_growth_tag(g) for g in m_yoy],
                    hovertemplate="<b>%{y:.2f}%</b> (YoY %{customdata})<extra>" + m_short + "</extra>",
                ),
                row=2,
                col=1,
            )
        rp_fig.add_hline(y=0, line_width=1, line_dash="dot", line_color="rgba(148,163,184,0.4)", row=2, col=1)
        rp_fig.update_layout(
            height=580,
            barmode="group",
            bargap=0.22,
            bargroupgap=0.06,
            margin=dict(l=30, r=36, t=82, b=42),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            hovermode="x unified",
            font=dict(size=12),
            legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)"),
        )
        rp_fig.update_xaxes(showgrid=False, zeroline=False, showline=True, linecolor="rgba(127,127,127,.22)", ticks="outside", ticklen=4)
        rp_fig.update_yaxes(title_text="Revenue & Net Profit (USD bn)", showgrid=True, gridcolor="rgba(127,127,127,.14)", zeroline=False, row=1, col=1)
        rp_fig.update_yaxes(title_text="Margin (%)", ticksuffix="%", showgrid=True, gridcolor="rgba(127,127,127,.14)", zeroline=False, row=2, col=1)
        st.plotly_chart(rp_fig, use_container_width=True, config={"displaylogo": False})
        st.caption(
            "上半图并列对比 Revenue（蓝柱）与 Net Profit（绿柱）及其增长率；下半图叠加 Gross Margin（左上）、Operating Margin（右上）与 Net Profit Margin（左下），图例括号为近 5 年年均增速/均值。"
        )
    else:
        st.caption(f"{ticker}：暂未获取到营收与利润率历史数据。")
    level4_divider()

    # 6. EPS: Reported Quarterly & TTM (bold labels)
    level4_heading(6, f"{ticker} EPS — Reported Quarterly / TTM")
    if eps_df is not None and not eps_df.empty and eps_df["Quarterly EPS"].notna().any():
        eps_full = eps_df.copy().sort_index()
        if isinstance(eps_full.index, pd.DatetimeIndex):
            eps_full.index = eps_full.index.tz_localize(None)
        eps_full["Q_YoY"] = [
            _safe_yoy(eps_full["Quarterly EPS"].iloc[i], eps_full["Quarterly EPS"].iloc[i - 4]) if i >= 4 else None
            for i in range(len(eps_full))
        ]
        eps_full["Q_QoQ"] = [
            _safe_yoy(eps_full["Quarterly EPS"].iloc[i], eps_full["Quarterly EPS"].iloc[i - 1]) if i >= 1 else None
            for i in range(len(eps_full))
        ]
        eps_full["TTM_YoY"] = [
            _safe_yoy(eps_full["TTM EPS"].iloc[i], eps_full["TTM EPS"].iloc[i - 4]) if i >= 4 else None
            for i in range(len(eps_full))
        ]
        eps_full["TTM_QoQ"] = [
            _safe_yoy(eps_full["TTM EPS"].iloc[i], eps_full["TTM EPS"].iloc[i - 1]) if i >= 1 else None
            for i in range(len(eps_full))
        ]

        ttm_yoy_series = pd.Series(eps_full["TTM_YoY"].values, index=eps_full.index, dtype=float).dropna()
        if not ttm_yoy_series.empty:
            cutoff_5y = pd.Timestamp(ttm_yoy_series.index.max()).tz_localize(None) - pd.DateOffset(years=5)
            ttm_yoy_5y_vals = ttm_yoy_series.loc[ttm_yoy_series.index >= cutoff_5y]
            eps_5y_annual_yoy = float(ttm_yoy_5y_vals.mean()) if not ttm_yoy_5y_vals.empty else None
        else:
            eps_5y_annual_yoy = None

        q_yoy_series = pd.Series(eps_full["Q_YoY"].values, index=eps_full.index, dtype=float).dropna()
        if not q_yoy_series.empty:
            cutoff_5y_q = pd.Timestamp(q_yoy_series.index.max()).tz_localize(None) - pd.DateOffset(years=5)
            q_yoy_5y_vals = q_yoy_series.loc[q_yoy_series.index >= cutoff_5y_q]
            q_5y_yoy = float(q_yoy_5y_vals.mean()) if not q_yoy_5y_vals.empty else None
        else:
            q_5y_yoy = None

        visible_eps = clip_to_range(eps_full, selected_range)
        if visible_eps is not None and not visible_eps.empty and visible_eps["Quarterly EPS"].notna().any():
            eps_fig = go.Figure()
            q_name = f"Quarterly EPS (5Y YoY均值 {_fmt_growth_tag(q_5y_yoy)})" if q_5y_yoy is not None else "Quarterly EPS"
            ttm_name = f"TTM EPS (5Y Annual YoY均值 {_fmt_growth_tag(eps_5y_annual_yoy)})" if eps_5y_annual_yoy is not None else "TTM EPS"
            compact_mode = len(visible_eps) > 10

            q_texts = []
            q_custom = []
            for _, r in visible_eps.iterrows():
                v = r["Quarterly EPS"]
                yoy_s = _fmt_growth_tag(r["Q_YoY"], decimals=0 if compact_mode else 1)
                qoq_s = _fmt_growth_tag(r["Q_QoQ"], decimals=0 if compact_mode else 1)
                q_custom.append([_fmt_growth_tag(r["Q_YoY"]), _fmt_growth_tag(r["Q_QoQ"])])
                if pd.notna(v):
                    q_texts.append(f"<b>{v:.2f}</b>" if compact_mode else f"<b>{v:.2f}</b><br><b>({yoy_s}, {qoq_s})</b>")
                else:
                    q_texts.append("")

            eps_fig.add_trace(
                go.Bar(
                    x=visible_eps.index,
                    y=visible_eps["Quarterly EPS"],
                    name=q_name,
                    marker_color="rgba(59, 130, 246, 0.55)",
                    text=q_texts,
                    textposition="outside",
                    textfont=dict(color="#60a5fa", size=10),
                    cliponaxis=False,
                    customdata=q_custom,
                    hovertemplate="<b>$%{y:.2f}</b> (YoY %{customdata[0]}, QoQ %{customdata[1]})<extra>Quarterly EPS</extra>",
                )
            )
            if visible_eps["TTM EPS"].notna().any():
                ttm_texts = []
                ttm_custom = []
                for _, r in visible_eps.iterrows():
                    v = r["TTM EPS"]
                    yoy_s = _fmt_growth_tag(r["TTM_YoY"], decimals=0 if compact_mode else 1)
                    qoq_s = _fmt_growth_tag(r["TTM_QoQ"], decimals=0 if compact_mode else 1)
                    ttm_custom.append([_fmt_growth_tag(r["TTM_YoY"]), _fmt_growth_tag(r["TTM_QoQ"])])
                    if pd.notna(v):
                        ttm_texts.append(f"<b>{v:.2f} ({yoy_s})</b>" if compact_mode else f"<b>{v:.2f} ({yoy_s}, {qoq_s})</b>")
                    else:
                        ttm_texts.append("")
                eps_fig.add_trace(
                    go.Scatter(
                        x=visible_eps.index,
                        y=visible_eps["TTM EPS"],
                        mode="lines+markers+text",
                        text=ttm_texts,
                        textposition="top center",
                        textfont=dict(color="#fbbf24", size=10.5),
                        line=dict(color="#f59e0b", width=2.3),
                        marker=dict(color="#f59e0b", size=6),
                        cliponaxis=False,
                        name=ttm_name,
                        customdata=ttm_custom,
                        hovertemplate="<b>$%{y:.2f}</b> (YoY %{customdata[0]}, QoQ %{customdata[1]})<extra>TTM EPS</extra>",
                    )
                )
            eps_fig.add_hline(y=0, line_width=1, line_dash="dot", line_color="rgba(148,163,184,0.45)")
            style_level4_chart(eps_fig, height=360, yaxis_title="EPS ($)", showlegend=True)
            eps_fig.update_layout(margin=dict(l=18, r=18, t=60, b=38))
            st.plotly_chart(eps_fig, use_container_width=True, config={"displaylogo": False})
            yoy_note = f" · 近5年 TTM EPS 年均 YoY 增长：**{_fmt_growth_tag(eps_5y_annual_yoy)}**" if eps_5y_annual_yoy is not None else ""
            st.caption(f"括号内为 (YoY 同比, QoQ 环比) 增长率{yoy_note}。数据来源：Yahoo + 离线沉淀 reported quarterly EPS。")
        else:
            st.caption(f"{ticker}：所选时间范围内暂无可用的 EPS 历史数据。")
    else:
        st.caption(f"{ticker}：所选时间范围内暂无可用的 EPS 历史数据。")
    level4_divider()

    # 7. EPS Consensus Revision (bold labels)
    level4_heading(7, f"{ticker} EPS Consensus Revision")
    if eps_revision_df is not None and not eps_revision_df.empty and eps_revision_df.notna().any().any():
        rev_fig = go.Figure()
        fy0_base = eps_ctx.get("fy0_eps")
        if fy0_base is None and eps_df is not None and not eps_df.empty and "TTM EPS" in eps_df.columns:
            valid_ttm = pd.to_numeric(eps_df["TTM EPS"], errors="coerce").dropna()
            if not valid_ttm.empty:
                fy0_base = float(valid_ttm.iloc[-1])

        rev_specs = [
            ("FY1 EPS", "#3b82f6", "#60a5fa", "bottom center"),
            ("FY2 EPS", "#10b981", "#34d399", "top center"),
        ]
        n_rev = len(eps_revision_df)
        label_indices = set(range(n_rev)) if n_rev <= 8 else {0, n_rev // 2, n_rev - 1}

        for col, line_col, txt_col, txt_pos in rev_specs:
            if col not in eps_revision_df.columns or not eps_revision_df[col].notna().any():
                continue
            vals = pd.to_numeric(eps_revision_df[col], errors="coerce")
            yoy_tags: list[str] = []
            point_texts: list[str] = []
            for idx_i, (dt_k, v) in enumerate(vals.items()):
                if col == "FY1 EPS":
                    g = _safe_yoy(v, fy0_base)
                else:
                    fy1_same = eps_revision_df.loc[dt_k, "FY1 EPS"] if "FY1 EPS" in eps_revision_df.columns else np.nan
                    g = _safe_yoy(v, fy1_same)
                g_str = _fmt_growth_tag(g)
                yoy_tags.append(g_str)
                if pd.notna(v) and idx_i in label_indices:
                    point_texts.append(f"<b>{v:.2f} ({g_str})</b>" if g is not None else f"<b>{v:.2f}</b>")
                else:
                    point_texts.append("")

            rev_fig.add_trace(
                go.Scatter(
                    x=eps_revision_df.index,
                    y=vals,
                    mode="lines+markers+text",
                    text=point_texts,
                    textposition=txt_pos,
                    textfont=dict(color=txt_col, size=10.5),
                    line=dict(color=line_col, width=2.4),
                    marker=dict(color=line_col, size=6.5),
                    cliponaxis=False,
                    name=col,
                    customdata=yoy_tags,
                    hovertemplate="<b>$%{y:.2f}</b> (YoY %{customdata})<extra>" + col + "</extra>",
                )
            )
        style_level4_chart(rev_fig, height=345, yaxis_title="Consensus EPS ($)", showlegend=True)
        rev_fig.update_layout(margin=dict(l=18, r=28, t=56, b=40))
        st.plotly_chart(rev_fig, use_container_width=True, config={"displaylogo": False})

        extra_bits = [
            f"括号内为 YoY 预期增速（FY1 对比 FY0 基准 ${fy0_base:.2f}，FY2 对比同日 FY1）"
            if fy0_base is not None
            else "括号内为 YoY 预期增速（FY2 对比同日 FY1）"
        ]
        if eps_ctx.get("fy1_up30") is not None or eps_ctx.get("fy1_down30") is not None:
            extra_bits.append(
                f"近30天预期调整（Yahoo）：FY1 ↑{eps_ctx.get('fy1_up30', 0)} / ↓{eps_ctx.get('fy1_down30', 0)}"
                + (
                    f" · FY2 ↑{eps_ctx.get('fy2_up30', 0)} / ↓{eps_ctx.get('fy2_down30', 0)}"
                    if eps_ctx.get("fy2_up30") is not None or eps_ctx.get("fy2_down30") is not None
                    else ""
                )
            )
        fh_rec = eps_ctx.get("finnhub_rec")
        if isinstance(fh_rec, dict):
            extra_bits.append(
                f"机构评级（Finnhub {fh_rec.get('period') or ''}）：Buy {fh_rec['buy']} / Hold {fh_rec['hold']} / Sell {fh_rec['sell']}"
            )
        extra_bits.append("已开启盘后 Action 每日沉淀 `ai_eps_revision_snapshots.csv`，历史快照逐日自动累积")
        st.caption(" · ".join(extra_bits) + "。")
    else:
        st.caption(f"{ticker}：暂未获取到可用的分析师 EPS revision 数据。")
    level4_divider()

    # 8. Recent Activities / Upcoming Events (enriched with flagship company events & key conferences)
    level4_heading(8, f"{ticker} 近期活动 / 下一阶段重要事件")
    recent_col, upcoming_col = st.columns(2, gap="large")
    with recent_col:
        st.markdown("**近期活动 / 公司动态**")
        recent_items = event_snapshot.get("recent", []) if event_snapshot else []
        if recent_items:
            for item in recent_items[:5]:
                date_txt = item.get("date") or "—"
                title = item.get("title") or "Untitled"
                source = item.get("source") or "Yahoo Finance"
                url = item.get("url")
                if url:
                    st.markdown(f"- **{date_txt}** — [{title}]({url})  \n  <span class='small-note'>{source}</span>", unsafe_allow_html=True)
                else:
                    st.markdown(f"- **{date_txt}** — {title}  \n  <span class='small-note'>{source}</span>", unsafe_allow_html=True)
        else:
            st.caption("暂未获取到可用的近期活动 / 公司动态。")

    with upcoming_col:
        st.markdown("**下一阶段重要事件（财报 · 公司主场大会 · 核心行业会议）**")
        upcoming_items = event_snapshot.get("upcoming", []) if event_snapshot else []
        if upcoming_items:
            for item in upcoming_items[:8]:
                date_txt = item.get("date") or "待定"
                title = item.get("title") or "重要事件"
                detail = item.get("detail")
                url = item.get("url")
                line = f"- **{date_txt}** — [{title}]({url})" if url else f"- **{date_txt}** — {title}"
                if detail:
                    line += f"  \n  <span class='small-note'>{detail}</span>"
                st.markdown(line, unsafe_allow_html=True)
        else:
            st.caption("暂未获取到已公布的下一阶段重要事件。")
    st.caption(
        "下一阶段重要事件综合展示：① 官方财报/除息日历；② 近期媒体公告的投资者日/演讲活动；③ 该公司主场旗舰大会（如 GTC / Build / re:Invent / WWDC 等【公司主场】）及扮演重要角色的顶级行业峰会（【核心参会】，年度常规窗口清晰标注）。"
    )
    level4_divider()

    # 9..11. Cash Flow & Balance Sheet Leverage
    st.markdown("### 财务现金流与杠杆")
    st.caption("最近5个财年 + 最新TTM（来自每周滚动沉淀的离线财报库，若四个季度数据齐全自动合成 TTM）。")

    if cashflow_df is None or cashflow_df.empty:
        st.caption(f"{ticker}：暂未获取到足够的现金流 / 资产负债表历史数据。")
        return

    finance_view = cashflow_df.copy()
    finance_view["CFO $B"] = pd.to_numeric(finance_view["CFO"], errors="coerce") / 1e9
    finance_view["Capex $B"] = pd.to_numeric(finance_view["Capex"], errors="coerce") / 1e9
    finance_view["FCF $B"] = pd.to_numeric(finance_view["FCF"], errors="coerce") / 1e9
    finance_view["Gross Debt $B"] = pd.to_numeric(finance_view["Gross Debt"], errors="coerce") / 1e9
    finance_view["Net Debt $B"] = (
        pd.to_numeric(finance_view["Net Debt"], errors="coerce") / 1e9
        if "Net Debt" in finance_view.columns
        else np.nan
    )
    financial_asof = pd.to_datetime(finance_view["As Of"], errors="coerce").dropna()
    if not financial_asof.empty:
        st.caption(f"最新财务观测截至：{financial_asof.iloc[-1].strftime('%Y-%m-%d')}")

    # 9. Cash Generation & Reinvestment: CFO above bar, Capex below bar, FCF bottom-right of line (all bold)
    level4_heading(9, f"{ticker} Cash Generation & Reinvestment")
    cfo_s = finance_view["CFO $B"]
    capex_s = finance_view["Capex $B"]
    fcf_s = finance_view["FCF $B"]
    cfo_yoy = _series_yoy_list(cfo_s)
    capex_yoy = _series_yoy_list(capex_s)
    fcf_yoy = _series_yoy_list(fcf_s)

    cfo_5y_yoy = _annual_yoy_mean(cfo_s)
    capex_5y_yoy = _annual_yoy_mean(capex_s)
    fcf_5y_yoy = _annual_yoy_mean(fcf_s)

    cfo_name = f"CFO (5Y YoY均值 {_fmt_growth_tag(cfo_5y_yoy)})" if cfo_5y_yoy is not None else "CFO"
    capex_name = f"Capex (5Y YoY均值 {_fmt_growth_tag(capex_5y_yoy)})" if capex_5y_yoy is not None else "Capex"
    fcf_name = f"FCF (5Y YoY均值 {_fmt_growth_tag(fcf_5y_yoy)})" if fcf_5y_yoy is not None else "FCF"

    cash_fig = go.Figure()
    cash_fig.add_trace(
        go.Bar(
            x=finance_view.index,
            y=cfo_s,
            name=cfo_name,
            marker_color="rgba(59, 130, 246, 0.74)",
            text=[
                f"<b>{v:.1f}</b><br><b>({_fmt_growth_tag(g, decimals=0)})</b>" if (pd.notna(v) and g is not None) else (f"<b>{v:.1f}</b>" if pd.notna(v) else "")
                for v, g in zip(cfo_s, cfo_yoy)
            ],
            textposition="outside",
            textfont=dict(color="#60a5fa", size=10.5),
            cliponaxis=False,
            customdata=[_fmt_growth_tag(g) for g in cfo_yoy],
            hovertemplate="<b>$%{y:.2f}B</b> (YoY %{customdata})<extra>CFO</extra>",
        )
    )
    cash_fig.add_trace(
        go.Bar(
            x=finance_view.index,
            y=-capex_s,
            name=capex_name,
            marker_color="rgba(245, 158, 11, 0.78)",
            text=[
                f"<b>-{v:.1f}</b><br><b>({_fmt_growth_tag(g, decimals=0)})</b>" if (pd.notna(v) and g is not None) else (f"<b>-{v:.1f}</b>" if pd.notna(v) else "")
                for v, g in zip(capex_s, capex_yoy)
            ],
            textposition="outside",
            textfont=dict(color="#fbbf24", size=10.5),
            cliponaxis=False,
            customdata=[_fmt_growth_tag(g) for g in capex_yoy],
            hovertemplate="<b>$%{y:.2f}B</b> (YoY %{customdata})<extra>Capex (outflow)</extra>",
        )
    )
    cash_fig.add_trace(
        go.Scatter(
            x=finance_view.index,
            y=fcf_s,
            mode="lines+markers+text",
            name=fcf_name,
            line=dict(color="#10b981", width=2.5),
            marker=dict(color="#10b981", size=7),
            text=[
                f"<b>{v:.1f} ({_fmt_growth_tag(g, decimals=0)})</b>" if (pd.notna(v) and g is not None) else (f"<b>{v:.1f}</b>" if pd.notna(v) else "")
                for v, g in zip(fcf_s, fcf_yoy)
            ],
            textposition="bottom right",
            textfont=dict(color="#34d399", size=10.5),
            cliponaxis=False,
            customdata=[_fmt_growth_tag(g) for g in fcf_yoy],
            hovertemplate="<b>$%{y:.2f}B</b> (YoY %{customdata})<extra>FCF</extra>",
        )
    )
    cash_fig.add_hline(y=0, line_width=1, line_dash="dot", line_color="rgba(148,163,184,0.45)")
    style_level4_chart(cash_fig, height=400, yaxis_title="USD bn", showlegend=True)
    cash_fig.update_layout(barmode="relative", margin=dict(l=22, r=52, t=68, b=46))
    st.plotly_chart(cash_fig, use_container_width=True, config={"displaylogo": False})
    st.caption("Capex 以现金流出绘制在零轴下方；FCF = CFO - Capex。CFO 数字置于柱上方、Capex 置于柱下方、FCF 置于折线右下方，括号内为 YoY 同比增速。")
    level4_divider()

    # 10. Cash Flow Conversion: CFO Margin top-left, Capex/CFO bottom-right, FCF Margin bottom-left (all bold)
    level4_heading(10, f"{ticker} Cash Flow Conversion")
    conversion_fig = go.Figure()
    cfo_m_vals = pd.to_numeric(finance_view["CFO Margin"], errors="coerce") * 100.0
    capex_cfo_vals = pd.to_numeric(finance_view["Capex/CFO"], errors="coerce") * 100.0
    fcf_m_vals = pd.to_numeric(finance_view["FCF Margin"], errors="coerce") * 100.0

    conv_specs = [
        ("CFO Margin", cfo_m_vals, "#3b82f6", "#60a5fa", "top left"),
        ("Capex / CFO", capex_cfo_vals, "#f59e0b", "#fbbf24", "bottom right"),
        ("FCF Margin", fcf_m_vals, "#10b981", "#34d399", "bottom left"),
    ]
    for label, vals, line_col, txt_col, pos in conv_specs:
        yoy_mean_c = _annual_yoy_mean(vals)
        yoy_list_c = _series_yoy_list(vals)
        leg_name = f"{label} (5Y YoY均值 {_fmt_growth_tag(yoy_mean_c)})" if yoy_mean_c is not None else label
        conversion_fig.add_trace(
            go.Scatter(
                x=finance_view.index,
                y=vals,
                mode="lines+markers+text",
                name=leg_name,
                line=dict(color=line_col, width=2.2),
                marker=dict(color=line_col, size=6.5),
                text=[f"<b>{v:.1f}%</b>" if pd.notna(v) else "" for v in vals],
                textposition=pos,
                textfont=dict(color=txt_col, size=10.5),
                cliponaxis=False,
                customdata=[_fmt_growth_tag(g) for g in yoy_list_c],
                hovertemplate="<b>%{y:.1f}%</b> (YoY %{customdata})<extra>" + label + "</extra>",
            )
        )
    conversion_fig.add_hline(y=0, line_width=1, line_dash="dot", line_color="rgba(148,163,184,0.45)")
    conversion_fig.add_hline(
        y=100,
        line_width=1,
        line_dash="dot",
        line_color="rgba(245,158,11,0.45)",
        annotation_text="Capex = 100% of CFO",
        annotation_position="top left",
        annotation_font=dict(size=10, color="#fbbf24"),
    )
    style_level4_chart(conversion_fig, height=370, yaxis_title="Percent (%)", showlegend=True)
    conversion_fig.update_layout(margin=dict(l=34, r=42, t=62, b=42))
    st.plotly_chart(conversion_fig, use_container_width=True, config={"displaylogo": False})
    st.caption("蓝线 CFO Margin 标签置左上方、橙线 Capex / CFO 置右下方、绿线 FCF Margin 置左下方；图例括号为近 5 年年均 YoY 变动。")
    level4_divider()

    # 11. Debt & Leverage: grouped Gross Debt & Net Debt bars on Row 1; Debt/Assets top-left & Net Debt/EBITDA bottom-right on Row 2 (all bold)
    level4_heading(11, f"{ticker} Debt & Leverage")
    leverage_fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.16,
        specs=[[{}], [{"secondary_y": True}]],
        row_heights=[0.50, 0.50],
    )
    debt_b = finance_view["Gross Debt $B"]
    net_debt_b = finance_view["Net Debt $B"]
    debt_yoy = _series_yoy_list(debt_b)
    net_debt_yoy = _series_yoy_list(net_debt_b, require_positive_base=False)

    debt_b_5y = five_year_mean(debt_b[[str(i).upper() != "TTM" for i in debt_b.index]])
    net_debt_5y = five_year_mean(net_debt_b[[str(i).upper() != "TTM" for i in net_debt_b.index]])
    debt_leg = f"Gross Debt (5Y均值 ${debt_b_5y:.1f}B)" if debt_b_5y is not None else "Gross Debt"
    ndebt_leg = f"Net Debt (5Y均值 ${net_debt_5y:.1f}B)" if net_debt_5y is not None else "Net Debt"

    leverage_fig.add_trace(
        go.Bar(
            x=finance_view.index,
            y=debt_b,
            name=debt_leg,
            marker_color="rgba(59, 130, 246, 0.78)",
            text=[
                f"<b>{v:.1f}</b><br><b>({_fmt_growth_tag(g, decimals=0)})</b>" if (pd.notna(v) and g is not None) else (f"<b>{v:.1f}</b>" if pd.notna(v) else "")
                for v, g in zip(debt_b, debt_yoy)
            ],
            textposition="outside",
            textfont=dict(color="#60a5fa", size=10),
            cliponaxis=False,
            customdata=[_fmt_growth_tag(g) for g in debt_yoy],
            hovertemplate="<b>$%{y:.2f}B</b> (YoY %{customdata})<extra>Gross Debt</extra>",
        ),
        row=1,
        col=1,
    )
    if net_debt_b.notna().any():
        leverage_fig.add_trace(
            go.Bar(
                x=finance_view.index,
                y=net_debt_b,
                name=ndebt_leg,
                marker_color="rgba(245, 158, 11, 0.80)",
                text=[
                    f"<b>{v:.1f}</b><br><b>({_fmt_growth_tag(g, decimals=0)})</b>" if (pd.notna(v) and g is not None) else (f"<b>{v:.1f}</b>" if pd.notna(v) else "")
                    for v, g in zip(net_debt_b, net_debt_yoy)
                ],
                textposition="outside",
                textfont=dict(color="#fbbf24", size=10),
                cliponaxis=False,
                customdata=[_fmt_growth_tag(g) for g in net_debt_yoy],
                hovertemplate="<b>$%{y:.2f}B</b> (YoY %{customdata})<extra>Net Debt</extra>",
            ),
            row=1,
            col=1,
        )
    leverage_fig.add_hline(y=0, line_width=1, line_dash="dot", line_color="rgba(148,163,184,0.45)", row=1, col=1)

    debt_assets = pd.to_numeric(finance_view["Gross Debt/Assets"], errors="coerce") * 100.0
    net_debt_ebitda = pd.to_numeric(finance_view["Net Debt/EBITDA"], errors="coerce")
    da_yoy = _series_yoy_list(debt_assets)
    nde_yoy = _series_yoy_list(net_debt_ebitda, require_positive_base=False)

    da_5y = five_year_mean(debt_assets[[str(i).upper() != "TTM" for i in debt_assets.index]])
    nde_5y = five_year_mean(net_debt_ebitda[[str(i).upper() != "TTM" for i in net_debt_ebitda.index]])
    da_leg = f"Gross Debt / Assets (5Y均值 {da_5y:.1f}%)" if da_5y is not None else "Gross Debt / Assets"
    nde_leg = f"Net Debt / EBITDA (5Y均值 {nde_5y:.2f}x)" if nde_5y is not None else "Net Debt / EBITDA"

    leverage_fig.add_trace(
        go.Scatter(
            x=finance_view.index,
            y=debt_assets,
            mode="lines+markers+text",
            name=da_leg,
            line=dict(color="#a855f7", width=2.2),
            marker=dict(color="#a855f7", size=6.5),
            text=[
                f"<b>{v:.1f}% ({_fmt_growth_tag(g, decimals=0)})</b>" if (pd.notna(v) and g is not None) else (f"<b>{v:.1f}%</b>" if pd.notna(v) else "")
                for v, g in zip(debt_assets, da_yoy)
            ],
            textposition="top left",
            textfont=dict(color="#c084fc", size=10.5),
            cliponaxis=False,
            customdata=[_fmt_growth_tag(g) for g in da_yoy],
            hovertemplate="<b>%{y:.1f}%</b> (YoY %{customdata})<extra>Gross Debt / Assets</extra>",
        ),
        row=2,
        col=1,
        secondary_y=False,
    )
    leverage_fig.add_trace(
        go.Scatter(
            x=finance_view.index,
            y=net_debt_ebitda,
            mode="lines+markers+text",
            name=nde_leg,
            line=dict(color="#10b981", width=2.4),
            marker=dict(color="#10b981", size=6.5),
            text=[
                f"<b>{v:.2f}x ({_fmt_growth_tag(g, decimals=0)})</b>" if (pd.notna(v) and g is not None) else (f"<b>{v:.2f}x</b>" if pd.notna(v) else "")
                for v, g in zip(net_debt_ebitda, nde_yoy)
            ],
            textposition="bottom right",
            textfont=dict(color="#34d399", size=10.5),
            cliponaxis=False,
            customdata=[_fmt_growth_tag(g) for g in nde_yoy],
            hovertemplate="<b>%{y:.2f}x</b> (YoY %{customdata})<extra>Net Debt / EBITDA</extra>",
        ),
        row=2,
        col=1,
        secondary_y=True,
    )
    leverage_fig.add_hline(y=0, line_width=1, line_dash="dot", line_color="rgba(148,163,184,0.45)", row=2, col=1)
    leverage_fig.update_layout(
        height=600,
        barmode="group",
        bargap=0.22,
        bargroupgap=0.06,
        margin=dict(l=34, r=48, t=78, b=46),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        font=dict(size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
            borderwidth=0,
            itemclick="toggle",
            itemdoubleclick="toggleothers",
        ),
    )
    leverage_fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        showline=True,
        linecolor="rgba(127,127,127,.22)",
        ticks="outside",
        ticklen=4,
    )
    leverage_fig.update_yaxes(
        title_text="Gross & Net Debt (USD bn)",
        showgrid=True,
        gridcolor="rgba(127,127,127,.14)",
        zeroline=False,
        row=1,
        col=1,
    )
    leverage_fig.update_yaxes(
        title_text="Gross Debt / Assets (%)",
        showgrid=True,
        gridcolor="rgba(127,127,127,.14)",
        zeroline=False,
        row=2,
        col=1,
        secondary_y=False,
    )
    leverage_fig.update_yaxes(
        title_text="Net Debt / EBITDA (x)",
        showgrid=False,
        zeroline=False,
        row=2,
        col=1,
        secondary_y=True,
    )
    st.plotly_chart(leverage_fig, use_container_width=True, config={"displaylogo": False})
    st.caption(
        "上半图并列柱状展示 Gross Debt（蓝柱）与 Net Debt（橙柱）及 YoY 增长；下半图 Gross Debt / Assets 置左上方、Net Debt / EBITDA 置右下方，负值表示净现金状态，图例括号为近 5 年均值。"
    )
