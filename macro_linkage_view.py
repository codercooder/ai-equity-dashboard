"""Level 1 Macro Rates, Volatility & Style Factor Linkage Panel."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from stock_technicals_view import _daily_rangebreaks


def _vix_regime(v: float | None) -> str:
    if v is None or not np.isfinite(v):
        return "—"
    if v < 15.0:
        return "低波动偏好"
    if v < 22.0:
        return "常态波动"
    if v < 30.0:
        return "避险升温"
    return "高恐慌区间"


def _corr_regime(corr_tnx: float | None, corr_style: float | None) -> str:
    if corr_tnx is not None and np.isfinite(corr_tnx):
        if corr_tnx <= -0.35:
            return "利率敏感（利率上行压制估值）"
        if corr_tnx >= 0.35:
            return "同向增长交易（脱敏利率压制）"
    if corr_style is not None and np.isfinite(corr_style) and corr_style >= 0.65:
        return "高度跟随成长风格"
    return "利率中性 · 基本面主导"


def _clip_macro_window(df: pd.DataFrame, window_label: str) -> pd.DataFrame:
    if df.empty:
        return df
    end_dt = df.index.max()
    if window_label == "6M":
        start_dt = end_dt - pd.DateOffset(months=6)
    elif window_label == "1Y":
        start_dt = end_dt - pd.DateOffset(years=1)
    elif window_label == "3Y":
        start_dt = end_dt - pd.DateOffset(years=3)
    elif window_label == "5Y":
        start_dt = end_dt - pd.DateOffset(years=5)
    else:
        return df
    return df.loc[df.index >= start_dt]


def render_macro_style_linkage(
    *,
    benchmark_prices: pd.DataFrame,
    ai_index_series: pd.Series,
) -> None:
    """Render Level 1 Macro Rates (^TNX), Volatility (^VIX) & Growth/Value Style (IWF/IWD) linkage."""
    st.markdown("#### 宏观利率、波动率与风格因子联动")

    if benchmark_prices is None or benchmark_prices.empty:
        st.caption("暂无宏观基准历史数据用于联动分析。")
        return

    bp = benchmark_prices.copy()
    bp.index = pd.to_datetime(bp.index, errors="coerce").tz_localize(None).normalize()
    bp = bp[~bp.index.isna()]
    bp = bp[~bp.index.duplicated(keep="last")].sort_index()

    ai_s = pd.to_numeric(ai_index_series, errors="coerce").dropna() if ai_index_series is not None else pd.Series(dtype=float)
    if not ai_s.empty:
        ai_s.index = pd.to_datetime(ai_s.index, errors="coerce").tz_localize(None).normalize()
        ai_s = ai_s[~ai_s.index.duplicated(keep="last")].sort_index()

    tnx_s = pd.to_numeric(bp["^TNX"], errors="coerce").dropna() if "^TNX" in bp.columns else pd.Series(dtype=float)
    vix_s = pd.to_numeric(bp["^VIX"], errors="coerce").dropna() if "^VIX" in bp.columns else pd.Series(dtype=float)
    iwf_s = pd.to_numeric(bp["IWF"], errors="coerce").dropna() if "IWF" in bp.columns else pd.Series(dtype=float)
    iwd_s = pd.to_numeric(bp["IWD"], errors="coerce").dropna() if "IWD" in bp.columns else pd.Series(dtype=float)
    style_s = (iwf_s / iwd_s).replace([np.inf, -np.inf], np.nan).dropna() if (not iwf_s.empty and not iwd_s.empty) else pd.Series(dtype=float)

    if ai_s.empty and tnx_s.empty and style_s.empty:
        st.caption("正在等待宏观利率（^TNX）、波动率（^VIX）与风格序列同步完成。")
        return

    # Build aligned full-history frame for rolling 60D correlations (daily % returns for AI & Style; daily bps diff for TNX)
    parts = {}
    if not ai_s.empty:
        parts["AI"] = ai_s
    if not tnx_s.empty:
        parts["TNX"] = tnx_s
    if not vix_s.empty:
        parts["VIX"] = vix_s
    if not style_s.empty:
        parts["STYLE"] = style_s

    full_df = pd.DataFrame(parts).sort_index().ffill(limit=2)
    corr_tnx_s = pd.Series(dtype=float)
    corr_style_s = pd.Series(dtype=float)
    if "AI" in full_df.columns:
        ai_ret = full_df["AI"].pct_change(fill_method=None)
        if "TNX" in full_df.columns:
            tnx_chg = full_df["TNX"].diff()
            corr_tnx_s = ai_ret.rolling(60, min_periods=30).corr(tnx_chg).dropna()
        if "STYLE" in full_df.columns:
            style_ret = full_df["STYLE"].pct_change(fill_method=None)
            corr_style_s = ai_ret.rolling(60, min_periods=30).corr(style_ret).dropna()

    # 4 compact KPI cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        if not tnx_s.empty:
            cur_tnx = float(tnx_s.iloc[-1])
            d_bps = (cur_tnx - float(tnx_s.iloc[-2])) * 100.0 if len(tnx_s) >= 2 else None
            m1_sub = tnx_s.loc[tnx_s.index <= (tnx_s.index[-1] - pd.DateOffset(months=1))]
            m1_bps = (cur_tnx - float(m1_sub.iloc[-1])) * 100.0 if not m1_sub.empty else None
            bits = []
            if d_bps is not None:
                bits.append(f"日 {d_bps:+.0f} bps")
            if m1_bps is not None:
                bits.append(f"1M {m1_bps:+.0f} bps")
            st.metric("10Y 美债收益率 (^TNX)", f"{cur_tnx:.2f}%", delta=" · ".join(bits) if bits else None, delta_color="off")
        else:
            st.metric("10Y 美债收益率 (^TNX)", "—")

    with k2:
        if not vix_s.empty:
            cur_vix = float(vix_s.iloc[-1])
            d_vix = (cur_vix - float(vix_s.iloc[-2])) if len(vix_s) >= 2 else None
            v_delta = f"{d_vix:+.2f} · {_vix_regime(cur_vix)}" if d_vix is not None else _vix_regime(cur_vix)
            st.metric("VIX 恐慌指数 (^VIX)", f"{cur_vix:.2f}", delta=v_delta, delta_color="off")
        else:
            st.metric("VIX 恐慌指数 (^VIX)", "—")

    with k3:
        if not style_s.empty:
            cur_st = float(style_s.iloc[-1])
            m1_st = style_s.loc[style_s.index <= (style_s.index[-1] - pd.DateOffset(months=1))]
            ytd_st = style_s.loc[style_s.index <= pd.Timestamp(year=style_s.index[-1].year - 1, month=12, day=31)]
            st_bits = []
            if not m1_st.empty and float(m1_st.iloc[-1]) > 0:
                st_bits.append(f"1M {(cur_st / float(m1_st.iloc[-1]) - 1.0):+.1%}")
            if not ytd_st.empty and float(ytd_st.iloc[-1]) > 0:
                st_bits.append(f"YTD {(cur_st / float(ytd_st.iloc[-1]) - 1.0):+.1%}")
            st.metric("成长/价值比 (IWF÷IWD)", f"{cur_st:.3f}", delta=" · ".join(st_bits) if st_bits else None, delta_color="off")
        else:
            st.metric("成长/价值比 (IWF÷IWD)", "—")

    with k4:
        last_corr_tnx = float(corr_tnx_s.iloc[-1]) if not corr_tnx_s.empty else None
        last_corr_style = float(corr_style_s.iloc[-1]) if not corr_style_s.empty else None
        c_val = f"{last_corr_tnx:+.2f}" if last_corr_tnx is not None else "—"
        c_delta_bits = []
        if last_corr_style is not None:
            c_delta_bits.append(f"vs 风格 {last_corr_style:+.2f}")
        c_delta_bits.append(_corr_regime(last_corr_tnx, last_corr_style))
        st.metric("AI vs 10Y 利率 (60D相关)", c_val, delta=" · ".join(c_delta_bits), delta_color="off")

    win_choice = st.radio(
        "联动区间",
        ["6M", "1Y", "3Y", "5Y"],
        index=1,
        horizontal=True,
        key="l1_macro_linkage_window",
        label_visibility="collapsed",
    )

    vis = _clip_macro_window(full_df, win_choice)
    if vis.empty or len(vis) < 10:
        st.caption("所选区间宏观联动数据不足。")
        return

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.11,
        specs=[[{"secondary_y": True}], [{"secondary_y": True}]],
        row_heights=[0.56, 0.44],
    )

    # Row 1: Normalized AI Total Index & Growth/Value Style Ratio (left) vs 10Y Yield % (right)
    if "AI" in vis.columns and not vis["AI"].dropna().empty:
        s_ai = vis["AI"].dropna()
        ai_norm = s_ai / float(s_ai.iloc[0]) * 100.0
        fig.add_trace(
            go.Scatter(
                x=ai_norm.index,
                y=ai_norm.values,
                mode="lines",
                name=f"AI 产业链总指数 ({ai_norm.iloc[-1] - 100.0:+.1f}%)",
                line=dict(color="#3b82f6", width=2.3),
                customdata=ai_norm.values - 100.0,
                hovertemplate="%{y:.1f} (%{customdata:+.1f}%)<extra>AI 产业链总指数</extra>",
            ),
            row=1,
            col=1,
            secondary_y=False,
        )

    if "STYLE" in vis.columns and not vis["STYLE"].dropna().empty:
        s_st = vis["STYLE"].dropna()
        st_norm = s_st / float(s_st.iloc[0]) * 100.0
        fig.add_trace(
            go.Scatter(
                x=st_norm.index,
                y=st_norm.values,
                mode="lines",
                name=f"成长/价值 IWF÷IWD ({st_norm.iloc[-1] - 100.0:+.1f}%)",
                line=dict(color="#10b981", width=1.9),
                customdata=st_norm.values - 100.0,
                hovertemplate="%{y:.1f} (%{customdata:+.1f}%)<extra>IWF ÷ IWD</extra>",
            ),
            row=1,
            col=1,
            secondary_y=False,
        )

    if "TNX" in vis.columns and not vis["TNX"].dropna().empty:
        s_tnx = vis["TNX"].dropna()
        fig.add_trace(
            go.Scatter(
                x=s_tnx.index,
                y=s_tnx.values,
                mode="lines",
                name=f"10Y 美债收益率 ({s_tnx.iloc[-1]:.2f}%)",
                line=dict(color="#f59e0b", width=2.0),
                hovertemplate="%{y:.2f}%<extra>10Y 美债 (^TNX)</extra>",
            ),
            row=1,
            col=1,
            secondary_y=True,
        )

    # Row 2: 60D Rolling Correlations (left) & VIX (right)
    c_tnx_vis = corr_tnx_s.loc[corr_tnx_s.index >= vis.index.min()] if not corr_tnx_s.empty else pd.Series(dtype=float)
    c_st_vis = corr_style_s.loc[corr_style_s.index >= vis.index.min()] if not corr_style_s.empty else pd.Series(dtype=float)

    if not c_tnx_vis.empty:
        fig.add_trace(
            go.Scatter(
                x=c_tnx_vis.index,
                y=c_tnx_vis.values,
                mode="lines",
                name="60D相关: AI vs 10Y利率",
                line=dict(color="#f59e0b", width=2.0),
                hovertemplate="%{y:+.2f}<extra>AI vs 10Y 利率</extra>",
            ),
            row=2,
            col=1,
            secondary_y=False,
        )
    if not c_st_vis.empty:
        fig.add_trace(
            go.Scatter(
                x=c_st_vis.index,
                y=c_st_vis.values,
                mode="lines",
                name="60D相关: AI vs 成长风格",
                line=dict(color="#a855f7", width=1.9),
                hovertemplate="%{y:+.2f}<extra>AI vs IWF÷IWD</extra>",
            ),
            row=2,
            col=1,
            secondary_y=False,
        )
    if "VIX" in vis.columns and not vis["VIX"].dropna().empty:
        s_vix = vis["VIX"].dropna()
        fig.add_trace(
            go.Bar(
                x=s_vix.index,
                y=s_vix.values,
                name="VIX 恐慌指数",
                marker_color="rgba(244, 63, 94, 0.24)",
                hovertemplate="%{y:.2f}<extra>VIX</extra>",
            ),
            row=2,
            col=1,
            secondary_y=True,
        )

    fig.add_hline(y=0, line_width=1, line_dash="dot", line_color="rgba(148,163,184,0.45)", row=2, col=1, secondary_y=False)
    fig.add_hline(y=-0.5, line_width=0.9, line_dash="dash", line_color="rgba(245,158,11,0.35)", row=2, col=1, secondary_y=False)
    fig.add_hline(y=0.5, line_width=0.9, line_dash="dash", line_color="rgba(168,85,247,0.35)", row=2, col=1, secondary_y=False)

    fig.update_layout(
        height=490,
        margin=dict(l=18, r=24, t=64, b=36),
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
        ),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, showline=True, linecolor="rgba(127,127,127,.22)", ticks="outside", ticklen=4)
    brks = _daily_rangebreaks(vis.index)
    if brks:
        fig.update_xaxes(rangebreaks=brks)

    fig.update_yaxes(title_text="Normalized = 100", showgrid=True, gridcolor="rgba(127,127,127,.14)", zeroline=False, row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="10Y Yield (%)", ticksuffix="%", showgrid=False, zeroline=False, row=1, col=1, secondary_y=True)
    fig.update_yaxes(title_text="60D Rolling Corr", range=[-1.0, 1.0], showgrid=True, gridcolor="rgba(127,127,127,.14)", zeroline=False, row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="VIX", showgrid=False, zeroline=False, row=2, col=1, secondary_y=True)

    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})
    st.caption(
        "上图对比 AI 产业链总指数、成长/价值比（IWF÷IWD，起点归一化=100）与 10Y 美债收益率（右轴）；下图追踪 AI 总指数与 10Y 利率变动及成长风格的 60 日滚动相关性，并叠加 VIX 恐慌指数（右轴背景柱）辅助区分“宏观利率/风险杀估值”与“AI 基本面独立行情”。"
    )
