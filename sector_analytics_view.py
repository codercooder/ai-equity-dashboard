"""Level 3 Sector Comparative Analytics (Growth vs Valuation Scatter)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_layer import sector_growth_valuation_table, sector_return_decomposition


def _fmt_mcap(v: float) -> str:
    if v is None or not np.isfinite(v) or v <= 0:
        return "—"
    if v >= 1e12:
        return f"${v / 1e12:.2f}T"
    if v >= 1e9:
        return f"${v / 1e9:.1f}B"
    return f"${v / 1e6:.0f}M"


def _fmt_pct_opt(v: float) -> str:
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v * 100.0:+.1f}%"


def _fmt_margin_opt(v: float) -> str:
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v * 100.0:.1f}%"


def _bubble_sizes(mcap_series: pd.Series) -> list[float]:
    sizes: list[float] = []
    for v in mcap_series:
        try:
            fv = float(v)
        except Exception:
            fv = np.nan
        if np.isfinite(fv) and fv > 0:
            # Map $5B .. $4T smoothly into 12px .. 34px
            s = 12.0 + 7.2 * max(0.0, np.log10(fv / 5e9))
            sizes.append(float(min(36.0, max(11.0, s))))
        else:
            sizes.append(13.0)
    return sizes


def render_sector_growth_valuation_scatter(
    *,
    selected_sector: str,
    sector_tickers: list[str],
    all_tickers: list[str],
    sector_map: dict[str, str],
) -> None:
    """Render Level 3 Growth vs Valuation scatter plot with PEG & quadrant guides."""
    st.markdown("**板块估值 vs 增长散点图（Growth vs Valuation）**")

    ctrl1, ctrl2 = st.columns([2.6, 2.0])
    with ctrl1:
        mode = st.radio(
            "对比维度",
            ["Forward P/E vs FY1 EPS YoY%（PEG）", "Forward P/S vs Revenue YoY%"],
            horizontal=True,
            key="l3_gv_mode",
            label_visibility="collapsed",
        )
    with ctrl2:
        scope = st.radio(
            "展示范围",
            ["当前板块", "全 AI 产业链（高亮本板块）"],
            horizontal=True,
            key="l3_gv_scope",
            label_visibility="collapsed",
        )

    is_pe_mode = mode.startswith("Forward P/E")
    target_tickers = tuple(sector_tickers) if scope == "当前板块" else tuple(all_tickers)
    raw_df = sector_growth_valuation_table(target_tickers)

    if raw_df.empty:
        st.caption("暂无可用的估值与增长数据用于散点对比。")
        return

    df = raw_df.copy()
    df["Sector"] = df["Ticker"].map(sector_map).fillna("Other")
    df["InSector"] = df["Ticker"].isin(set(sector_tickers))

    if is_pe_mode:
        x_col, y_col = "FY1 EPS YoY", "Forward P/E"
        x_label, y_label = "FY1 EPS Consensus YoY (%)", "Forward P/E (x)"
        y_cap, x_min_cap, x_max_cap = 150.0, -0.60, 2.50
    else:
        x_col, y_col = "Revenue YoY", "Forward P/S"
        x_label, y_label = "Revenue YoY (%)", "Forward P/S (x)"
        y_cap, x_min_cap, x_max_cap = 60.0, -0.50, 2.00

    valid = df.dropna(subset=[x_col, y_col]).copy()
    valid = valid[(valid[y_col] > 0) & np.isfinite(valid[x_col]) & np.isfinite(valid[y_col])]

    # Track extreme outliers clipped out of the scatter frame so the main cluster stays readable
    outliers = valid[(valid[y_col] > y_cap) | (valid[x_col] < x_min_cap) | (valid[x_col] > x_max_cap)]
    plot_df = valid[(valid[y_col] <= y_cap) & (valid[x_col] >= x_min_cap) & (valid[x_col] <= x_max_cap)].copy()

    if plot_df.empty:
        st.caption(f"{selected_sector}：当前维度暂无足够有效样本（可切换另一维度或等待盘后更新补齐财报增速）。")
        return

    plot_df["X_pct"] = plot_df[x_col] * 100.0
    fig = go.Figure()

    # In PEG mode, draw subtle iso-PEG reference rays (PEG = 1.0x and PEG = 2.0x)
    x_max_val = max(float(plot_df["X_pct"].max()) * 1.12, 25.0)
    y_max_val = float(plot_df[y_col].max()) * 1.15
    if is_pe_mode and x_max_val > 5.0:
        for peg_lvl, dash_style, col_rgba in (
            (1.0, "dot", "rgba(16, 185, 129, 0.42)"),
            (2.0, "dot", "rgba(245, 158, 11, 0.36)"),
        ):
            x_end = min(x_max_val, y_max_val / peg_lvl)
            if x_end > 5.0:
                fig.add_trace(
                    go.Scatter(
                        x=[0.0, x_end],
                        y=[0.0, x_end * peg_lvl],
                        mode="lines",
                        line=dict(color=col_rgba, width=1.1, dash=dash_style),
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
                fig.add_annotation(
                    x=x_end,
                    y=x_end * peg_lvl,
                    text=f"PEG={peg_lvl:.1f}x",
                    showarrow=False,
                    xanchor="right",
                    yanchor="bottom",
                    font=dict(size=10, color=col_rgba.replace("0.42", "0.85").replace("0.36", "0.85")),
                )

    def _custom_rows(sub: pd.DataFrame) -> list[list[str]]:
        out_c = []
        for _, r in sub.iterrows():
            peg_v = r.get("PEG (Fwd)")
            peg_s = f"{float(peg_v):.2f}x" if pd.notna(peg_v) and np.isfinite(peg_v) else "—"
            fpe_s = f"{float(r['Forward P/E']):.1f}x" if pd.notna(r["Forward P/E"]) else "—"
            fps_s = f"{float(r['Forward P/S']):.1f}x" if pd.notna(r["Forward P/S"]) else "—"
            out_c.append(
                [
                    str(r["Ticker"]),
                    str(r["Name"]),
                    str(r["Sector"]),
                    _fmt_mcap(r["Market Cap"]),
                    fpe_s,
                    _fmt_pct_opt(r["FY1 EPS YoY"]),
                    peg_s,
                    fps_s,
                    _fmt_pct_opt(r["Revenue YoY"]),
                    _fmt_margin_opt(r["Gross Margin"]),
                ]
            )
        return out_c

    hover_tpl = (
        "<b>%{customdata[0]}</b> · %{customdata[1]}<br>"
        "板块: %{customdata[2]} · 市值: %{customdata[3]}<br>"
        "Forward P/E: <b>%{customdata[4]}</b> · FY1 EPS YoY: <b>%{customdata[5]}</b> · PEG: <b>%{customdata[6]}</b><br>"
        "Forward P/S: <b>%{customdata[7]}</b> · Rev YoY: <b>%{customdata[8]}</b> · 毛利率: %{customdata[9]}"
        "<extra></extra>"
    )

    if scope != "当前板块":
        bg_df = plot_df[~plot_df["InSector"]]
        if not bg_df.empty:
            fig.add_trace(
                go.Scatter(
                    x=bg_df["X_pct"],
                    y=bg_df[y_col],
                    mode="markers+text",
                    name="其他 AI 板块",
                    text=bg_df["Ticker"],
                    textposition="top center",
                    textfont=dict(size=9.5, color="rgba(148, 163, 184, 0.72)"),
                    marker=dict(
                        size=_bubble_sizes(bg_df["Market Cap"]),
                        color="rgba(100, 116, 139, 0.42)",
                        line=dict(color="rgba(148, 163, 184, 0.55)", width=1),
                    ),
                    customdata=_custom_rows(bg_df),
                    hovertemplate=hover_tpl,
                )
            )

    fg_df = plot_df[plot_df["InSector"]] if scope != "当前板块" else plot_df
    if not fg_df.empty:
        # Color-code foreground markers by PEG attractiveness (green <=1.2, blue 1.2-2.2, amber >2.2) in PE mode,
        # or by Revenue YoY in PS mode.
        fg_colors = []
        for _, r in fg_df.iterrows():
            if is_pe_mode:
                pv = r.get("PEG (Fwd)")
                if pd.notna(pv) and np.isfinite(pv):
                    if pv <= 1.2:
                        fg_colors.append("rgba(16, 185, 129, 0.85)")
                    elif pv <= 2.2:
                        fg_colors.append("rgba(59, 130, 246, 0.85)")
                    else:
                        fg_colors.append("rgba(245, 158, 11, 0.85)")
                else:
                    fg_colors.append("rgba(148, 163, 184, 0.80)")
            else:
                gv = r.get("Revenue YoY")
                if pd.notna(gv) and gv >= 0.25:
                    fg_colors.append("rgba(16, 185, 129, 0.85)")
                elif pd.notna(gv) and gv >= 0.10:
                    fg_colors.append("rgba(59, 130, 246, 0.85)")
                else:
                    fg_colors.append("rgba(245, 158, 11, 0.85)")

        fig.add_trace(
            go.Scatter(
                x=fg_df["X_pct"],
                y=fg_df[y_col],
                mode="markers+text",
                name=selected_sector,
                text=fg_df["Ticker"],
                textposition="top center",
                textfont=dict(size=11, color="#f8fafc"),
                marker=dict(
                    size=_bubble_sizes(fg_df["Market Cap"]),
                    color=fg_colors,
                    line=dict(color="#e2e8f0", width=1.4),
                ),
                customdata=_custom_rows(fg_df),
                hovertemplate=hover_tpl,
            )
        )

    # Quadrant medians computed on the plotted set
    med_x = float(plot_df["X_pct"].median())
    med_y = float(plot_df[y_col].median())
    fig.add_vline(x=med_x, line_width=1, line_dash="dash", line_color="rgba(148,163,184,0.38)")
    fig.add_hline(y=med_y, line_width=1, line_dash="dash", line_color="rgba(148,163,184,0.38)")
    fig.add_annotation(
        x=0.99,
        y=0.04,
        xref="paper",
        yref="paper",
        text="右下象限：高增长 · 估值相对克制",
        showarrow=False,
        xanchor="right",
        yanchor="bottom",
        font=dict(size=10.5, color="rgba(52, 211, 153, 0.85)"),
    )

    fig.update_layout(
        height=390,
        margin=dict(l=18, r=24, t=42, b=42),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=12),
        showlegend=(scope != "当前板块"),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(
            title=x_label,
            ticksuffix="%",
            showgrid=True,
            gridcolor="rgba(127,127,127,0.14)",
            zeroline=True,
            zerolinecolor="rgba(148,163,184,0.35)",
        ),
        yaxis=dict(
            title=y_label,
            ticksuffix="x",
            showgrid=True,
            gridcolor="rgba(127,127,127,0.14)",
            zeroline=False,
            rangemode="tozero",
        ),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})

    notes = [
        f"气泡大小代表市值对数；虚线为展示样本中位数（横轴 {med_x:+.1f}%，纵轴 {med_y:.1f}x）",
    ]
    if is_pe_mode:
        notes.append("气泡颜色：绿 PEG ≤ 1.2x · 蓝 1.2–2.2x · 橙 > 2.2x")
    else:
        notes.append("气泡颜色：绿营收增速 ≥ 25% · 蓝 10–25% · 橙 < 10%")
    if not outliers.empty:
        out_list = ", ".join(
            f"{r['Ticker']}({float(r[y_col]):.0f}x / {float(r[x_col])*100:+.0f}%)"
            for _, r in outliers.head(4).iterrows()
        )
        notes.append(f"已隐藏极端离群值：{out_list}")
    st.caption(" · ".join(notes) + "。")


def render_sector_return_decomposition(
    *,
    selected_sector: str,
    sector_tickers: list[str],
) -> None:
    """Render Level 3 EPS Growth vs P/E Multiple Expansion stacked bar breakdown."""
    st.markdown("**板块股价涨幅拆解（EPS 增长贡献 vs P/E 估值扩张贡献）**")

    horizon = st.radio(
        "拆解区间",
        ["YTD", "1Y", "3Y", "5Y"],
        index=1,
        horizontal=True,
        key="l3_ret_decomp_horizon",
        label_visibility="collapsed",
    )

    df = sector_return_decomposition(tuple(sector_tickers), horizon=horizon)
    if df is None or df.empty:
        st.caption(f"{selected_sector}：当前 {horizon} 区间暂无足够的正盈利 TTM P/E 历史用于涨幅拆解（亏损或上市时间不足的标的不参与拆解）。")
        return

    eps_pct = df["EPS Contrib"] * 100.0
    pe_pct = df["PE Contrib"] * 100.0
    tot_pct = df["Total Return"] * 100.0

    custom_rows = [
        [
            str(r["Ticker"]),
            f"{r['Total Return']*100:+.1f}%",
            f"{r['EPS Contrib']*100:+.1f}%",
            f"{r['EPS Change']*100:+.1f}%",
            f"{r['PE Contrib']*100:+.1f}%",
            f"{r['PE Start']:.1f}x → {r['PE End']:.1f}x ({r['PE Change']*100:+.1f}%)",
            str(r["Driver"]),
            f"{r['Start Date']} → {r['End Date']}",
        ]
        for _, r in df.iterrows()
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=df["Ticker"],
            y=eps_pct,
            name="EPS 增长贡献（盈利驱动）",
            marker_color="rgba(59, 130, 246, 0.80)",
            text=[f"<b>{v:+.0f}%</b>" if abs(v) >= 6.0 else "" for v in eps_pct],
            textposition="inside",
            textfont=dict(color="#eff6ff", size=10),
            customdata=custom_rows,
            hovertemplate=(
                "<b>%{customdata[0]}</b> · %{customdata[6]}<br>"
                "区间: %{customdata[7]}<br>"
                "EPS 增长贡献: <b>%{customdata[2]}</b>（实际 EPS 变动 %{customdata[3]}）<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Bar(
            x=df["Ticker"],
            y=pe_pct,
            name="P/E 估值贡献（倍数扩张/压缩）",
            marker_color="rgba(245, 158, 11, 0.82)",
            text=[f"<b>{v:+.0f}%</b>" if abs(v) >= 6.0 else "" for v in pe_pct],
            textposition="inside",
            textfont=dict(color="#111827", size=10),
            customdata=custom_rows,
            hovertemplate=(
                "<b>%{customdata[0]}</b> · %{customdata[6]}<br>"
                "P/E 估值贡献: <b>%{customdata[4]}</b>（P/E %{customdata[5]}）<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["Ticker"],
            y=tot_pct,
            mode="markers+text",
            name="股价总涨幅",
            marker=dict(symbol="diamond", size=9, color="#f8fafc", line=dict(color="#0f172a", width=1.4)),
            text=[f"<b>{v:+.1f}%</b>" for v in tot_pct],
            textposition=["top center" if v >= 0 else "bottom center" for v in tot_pct],
            textfont=dict(color="#f8fafc", size=10.5),
            cliponaxis=False,
            customdata=custom_rows,
            hovertemplate=(
                "<b>%{customdata[0]}</b> 总涨幅: <b>%{customdata[1]}</b>（%{customdata[6]}）<br>"
                "EPS 贡献 %{customdata[2]} + P/E 贡献 %{customdata[4]}<extra></extra>"
            ),
        )
    )
    fig.add_hline(y=0, line_width=1, line_dash="dot", line_color="rgba(148,163,184,0.5)")
    fig.update_layout(
        height=390,
        barmode="relative",
        margin=dict(l=22, r=22, t=58, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        font=dict(size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(showgrid=False, zeroline=False, showline=True, linecolor="rgba(127,127,127,.22)"),
        yaxis=dict(title="Return Contribution (%)", ticksuffix="%", showgrid=True, gridcolor="rgba(127,127,127,.14)", zeroline=False),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})

    covered = set(df["Ticker"].tolist())
    skipped = [t for t in sector_tickers if t not in covered]
    skip_note = f" · 未纳入（亏损/正盈利历史不足 {horizon}）：{', '.join(skipped)}" if skipped else ""
    st.caption(
        f"拆分口径：基于复权股价与 TTM P/E 的对数比例归因（EPS 增长贡献 + P/E 估值贡献 = 股价总涨幅，自动免疫拆股影响）；蓝柱代表盈利兑现、橙柱代表估值扩张/压缩、白菱形为总涨幅{skip_note}。"
    )

