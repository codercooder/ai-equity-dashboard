from __future__ import annotations

import html
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


UP_COLOR = "#10b981"
DOWN_COLOR = "#ef4444"
NEUTRAL_COLOR = "#94a3b8"

MA_PALETTE = {
    5: "#06b6d4",
    10: "#38bdf8",
    20: "#3b82f6",
    30: "#6366f1",
    50: "#a855f7",
    100: "#ec4899",
    120: "#f97316",
    200: "#f59e0b",
}

DEFAULT_MA_PERIODS = [10, 20, 50, 100]
AVAILABLE_MA_PERIODS = [5, 10, 20, 30, 50, 100, 120, 200]


def _fmt_price(val: float | None) -> str:
    if val is None or not np.isfinite(val):
        return "—"
    return f"${val:,.2f}"


def _fmt_compact(val: float | None) -> str:
    if val is None or not np.isfinite(val):
        return "—"
    x = float(val)
    for unit, div in [("B", 1e9), ("M", 1e6), ("K", 1e3)]:
        if abs(x) >= div:
            return f"{x / div:.2f}{unit}"
    return f"{x:,.0f}"


def resample_ohlcv(ohlcv: pd.DataFrame, frequency: str) -> pd.DataFrame:
    """Resample daily OHLCV into Daily, Weekly (Fri), or Monthly bars."""
    if ohlcv is None or ohlcv.empty:
        return pd.DataFrame()
    df = ohlcv.copy()
    df.index = pd.to_datetime(df.index)
    try:
        df.index = df.index.tz_localize(None)
    except TypeError:
        df.index = df.index.tz_convert(None)
    df.index = df.index.normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()

    if frequency == "Daily":
        return df

    rule = "W-FRI" if frequency == "Weekly" else "ME"
    agg = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }
    agg = {k: v for k, v in agg.items() if k in df.columns}
    try:
        res = df.resample(rule).agg(agg)
    except ValueError:
        res = df.resample("M" if rule == "ME" else rule).agg(agg)
    return res.dropna(subset=["Open", "High", "Low", "Close"], how="any")


def _daily_rangebreaks(index: pd.DatetimeIndex) -> list[dict]:
    """Build Plotly rangebreaks removing all weekends and weekday US market holidays."""
    if index is None or len(index) < 2:
        return []
    norm = pd.DatetimeIndex(index).normalize()
    trading_days = set(norm)
    all_weekdays = pd.bdate_range(norm.min(), norm.max())
    holidays = [d.strftime("%Y-%m-%d") for d in all_weekdays if d not in trading_days]
    breaks: list[dict] = [dict(bounds=["sat", "mon"])]
    if holidays:
        breaks.append(dict(values=holidays))
    return breaks


def _snap_to_trading_day(dt: pd.Timestamp, index: pd.DatetimeIndex) -> pd.Timestamp | None:
    """Snap a calendar event date to the nearest trading bar in ``index``."""
    if index is None or len(index) == 0:
        return None
    norm_dt = pd.Timestamp(dt).tz_localize(None).normalize()
    pos = int(index.searchsorted(norm_dt))
    if pos >= len(index):
        return pd.Timestamp(index[-1])
    return pd.Timestamp(index[pos])


def compute_technicals(
    df: pd.DataFrame,
    *,
    ma_type: str = "SMA",
    ma_periods: list[int] | None = None,
) -> pd.DataFrame:
    """Compute MAs, MACD (12, 26, 9), Wilder RSI (14), and Volume MA20 on full history."""
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    close = pd.to_numeric(out["Close"], errors="coerce")
    requested = sorted(set((ma_periods or []) + [20, 50, 100]))
    for p in requested:
        col = f"MA_{p}"
        if ma_type == "EMA":
            out[col] = close.ewm(span=p, adjust=False, min_periods=p).mean()
        else:
            out[col] = close.rolling(p, min_periods=p).mean()

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["Signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["Histogram"] = out["MACD"] - out["Signal"]

    # Wilder's smoothed RSI (14)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss > 0.0, np.where(avg_gain > 0.0, 100.0, 50.0))
    out["RSI14"] = rsi.where(avg_gain.notna() & avg_loss.notna())

    if "Volume" in out.columns:
        vol = pd.to_numeric(out["Volume"], errors="coerce")
        out["VolMA20"] = vol.rolling(20, min_periods=5).mean()
    else:
        out["VolMA20"] = np.nan

    return out


def detect_support_resistance(
    visible: pd.DataFrame,
    current_price: float,
    *,
    max_each: int = 3,
    cluster_pct: float = 0.018,
) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """Identify clean non-overlapping Support (below price) & Resistance (above price) levels."""
    if visible is None or len(visible) < 10 or not np.isfinite(current_price) or current_price <= 0:
        return [], []

    highs = pd.to_numeric(visible["High"], errors="coerce").dropna()
    lows = pd.to_numeric(visible["Low"], errors="coerce").dropna()
    if highs.empty or lows.empty:
        return [], []

    n = len(visible)
    win = max(5, min(15, n // 10))
    roll_hi = highs.rolling(win, center=True, min_periods=3).max()
    roll_lo = lows.rolling(win, center=True, min_periods=3).min()

    raw_res: list[float] = list(highs[highs == roll_hi].values)
    raw_sup: list[float] = list(lows[lows == roll_lo].values)

    # Always include window extremes and recent 20/60-bar highs & lows as candidates.
    for lookback in (20, 60, n):
        tail_h = highs.tail(lookback)
        tail_l = lows.tail(lookback)
        if not tail_h.empty:
            raw_res.append(float(tail_h.max()))
        if not tail_l.empty:
            raw_sup.append(float(tail_l.min()))

    def _dedupe(levels: list[float], *, above: bool) -> list[float]:
        # Require at least 0.5% separation from current price so lines don't sit directly on price.
        if above:
            cands = sorted(float(x) for x in levels if np.isfinite(x) and x > current_price * 1.005)
        else:
            cands = sorted(
                (float(x) for x in levels if np.isfinite(x) and 0 < x < current_price * 0.995),
                reverse=True,
            )
        picked: list[float] = []
        for lvl in cands:
            if all(abs(lvl - p) / max(p, 1e-9) >= cluster_pct for p in picked):
                picked.append(lvl)
            if len(picked) >= max_each:
                break
        return picked

    supports = [(f"S{i + 1}", v) for i, v in enumerate(_dedupe(raw_sup, above=False))]
    resistances = [(f"R{i + 1}", v) for i, v in enumerate(_dedupe(raw_res, above=True))]
    return supports, resistances


def detect_ma_crosses(
    visible: pd.DataFrame,
    fast_col: str = "MA_20",
    slow_col: str = "MA_100",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return golden-cross and death-cross rows between fast and slow MAs."""
    if visible is None or visible.empty or fast_col not in visible.columns or slow_col not in visible.columns:
        return pd.DataFrame(), pd.DataFrame()
    diff = visible[fast_col] - visible[slow_col]
    prev_diff = diff.shift(1)
    golden = visible[(diff > 0) & (prev_diff <= 0)].dropna(subset=[fast_col, slow_col])
    death = visible[(diff < 0) & (prev_diff >= 0)].dropna(subset=[fast_col, slow_col])
    return golden, death


def _badge_html(text: str, tone: str) -> str:
    palette = {
        "bull": ("#10b981", "rgba(16, 185, 129, 0.16)"),
        "bear": ("#ef4444", "rgba(239, 68, 68, 0.16)"),
        "neutral": ("#f59e0b", "rgba(245, 158, 11, 0.16)"),
        "info": ("#3b82f6", "rgba(59, 130, 246, 0.16)"),
    }
    fg, bg = palette.get(tone, palette["neutral"])
    return (
        f"<span style='display:inline-block;padding:2px 8px;border-radius:999px;"
        f"font-size:0.75rem;font-weight:700;color:{fg};background:{bg};"
        f"vertical-align:middle;line-height:1.35;'>{html.escape(text)}</span>"
    )


def _render_kpi_cards(
    *,
    ticker: str,
    frequency: str,
    ma_type: str,
    full_tech: pd.DataFrame,
    daily_ohlcv: pd.DataFrame,
) -> None:
    """Render the 4 Fed-Policy-style signal KPI cards above the synchronized chart."""
    latest = full_tech.iloc[-1]
    prev = full_tech.iloc[-2] if len(full_tech) >= 2 else None
    last_dt_str = pd.Timestamp(full_tech.index[-1]).strftime("%Y-%m-%d")

    last_close = float(latest["Close"])
    prev_close = float(prev["Close"]) if prev is not None and pd.notna(prev["Close"]) else None
    chg_abs = (last_close - prev_close) if prev_close not in (None, 0) else None
    chg_pct = (last_close / prev_close - 1.0) if prev_close not in (None, 0) else None

    if chg_pct is None:
        px_badge = _badge_html("—", "neutral")
    else:
        tone = "bull" if chg_pct > 0 else ("bear" if chg_pct < 0 else "neutral")
        sign_abs = f"{chg_abs:+.2f}" if chg_abs is not None else ""
        px_badge = _badge_html(f"{chg_pct:+.2%} ({sign_abs})", tone)

    # Card 2: MA trend state (20 / 50 / 100)
    ma20 = float(latest["MA_20"]) if "MA_20" in latest and pd.notna(latest["MA_20"]) else None
    ma50 = float(latest["MA_50"]) if "MA_50" in latest and pd.notna(latest["MA_50"]) else None
    ma100 = float(latest["MA_100"]) if "MA_100" in latest and pd.notna(latest["MA_100"]) else None

    if ma20 is not None and ma50 is not None and ma100 is not None:
        if last_close > ma20 > ma50 > ma100:
            trend_label, trend_tone = "多头排列", "bull"
        elif last_close < ma20 < ma50 < ma100:
            trend_label, trend_tone = "空头排列", "bear"
        elif last_close >= ma50 and ma20 >= ma100:
            trend_label, trend_tone = "偏多震荡", "bull"
        elif last_close <= ma50 and ma20 <= ma100:
            trend_label, trend_tone = "偏空震荡", "bear"
        else:
            trend_label, trend_tone = "均线粘合", "neutral"
    elif ma20 is not None:
        trend_label, trend_tone = ("高于均线", "bull") if last_close >= ma20 else ("低于均线", "bear")
    else:
        trend_label, trend_tone = "历史不足", "neutral"

    ma_parts = []
    for p, val in ((20, ma20), (50, ma50), (100, ma100)):
        if val is not None:
            ma_parts.append(f"{ma_type}{p} {_fmt_price(val)}")
    ma_detail = " · ".join(ma_parts) if ma_parts else "均线数据不足"

    # Card 3: MACD (12, 26, 9) state
    dif = float(latest["MACD"]) if pd.notna(latest.get("MACD")) else None
    dea = float(latest["Signal"]) if pd.notna(latest.get("Signal")) else None
    hist = float(latest["Histogram"]) if pd.notna(latest.get("Histogram")) else None
    prev_hist = float(prev["Histogram"]) if (prev is not None and pd.notna(prev.get("Histogram"))) else None

    if dif is not None and dea is not None and hist is not None:
        if prev_hist is not None and prev_hist <= 0 < hist:
            macd_label, macd_tone = "金叉转强", "bull"
        elif prev_hist is not None and prev_hist >= 0 > hist:
            macd_label, macd_tone = "死叉转弱", "bear"
        elif hist > 0 and dif > 0:
            macd_label, macd_tone = "多头动能", "bull"
        elif hist < 0 and dif < 0:
            macd_label, macd_tone = "空头动能", "bear"
        elif hist > 0:
            macd_label, macd_tone = "弱势反弹", "info"
        else:
            macd_label, macd_tone = "动能回落", "neutral"
        macd_detail = f"DIF {dif:+.2f} · DEA {dea:+.2f} · Hist {hist:+.2f}"
    else:
        macd_label, macd_tone = "—", "neutral"
        macd_detail = "MACD 数据不足"

    # Card 4: 52-week price position bar (computed from daily OHLCV for accuracy)
    tail_52w = daily_ohlcv.loc[daily_ohlcv.index >= (daily_ohlcv.index.max() - pd.DateOffset(years=1))]
    lo_52 = float(pd.to_numeric(tail_52w["Low"], errors="coerce").min()) if not tail_52w.empty else np.nan
    hi_52 = float(pd.to_numeric(tail_52w["High"], errors="coerce").max()) if not tail_52w.empty else np.nan
    if np.isfinite(lo_52) and np.isfinite(hi_52) and hi_52 > lo_52:
        pos_pct = float(np.clip((last_close - lo_52) / (hi_52 - lo_52) * 100.0, 0.0, 100.0))
    else:
        pos_pct = 50.0
    bar_color = "#10b981" if pos_pct >= 65 else ("#ef4444" if pos_pct <= 35 else "#3b82f6")

    card_css = (
        "background:rgba(148,163,184,0.07);border:1px solid rgba(148,163,184,0.22);"
        "border-radius:10px;padding:11px 14px;min-height:84px;"
    )
    title_css = "font-size:0.74rem;opacity:0.72;margin-bottom:5px;"
    sub_css = "font-size:0.76rem;opacity:0.78;margin-top:5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"<div style='{card_css}'>"
            f"<div style='{title_css}'>{html.escape(ticker)} 最新收盘 ({frequency}) · {last_dt_str}</div>"
            f"<div style='display:flex;align-items:center;gap:8px;flex-wrap:wrap;'>"
            f"<span style='font-size:1.25rem;font-weight:700;'>{_fmt_price(last_close)}</span>{px_badge}"
            f"</div></div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"<div style='{card_css}'>"
            f"<div style='{title_css}'>均线趋势 ({ma_type})</div>"
            f"<div>{_badge_html(trend_label, trend_tone)}</div>"
            f"<div style='{sub_css}' title='{html.escape(ma_detail)}'>{html.escape(ma_detail)}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"<div style='{card_css}'>"
            f"<div style='{title_css}'>MACD (12, 26, 9)</div>"
            f"<div>{_badge_html(macd_label, macd_tone)}</div>"
            f"<div style='{sub_css}' title='{html.escape(macd_detail)}'>{html.escape(macd_detail)}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"<div style='{card_css}'>"
            f"<div style='display:flex;justify-content:space-between;align-items:center;{title_css}'>"
            f"<span>52周区间位置</span><span style='font-weight:700;opacity:1;'>{pos_pct:.0f}%</span>"
            f"</div>"
            f"<div style='width:100%;height:7px;background:rgba(148,163,184,0.22);border-radius:999px;overflow:hidden;margin:10px 0 8px 0;'>"
            f"<div style='width:{pos_pct:.1f}%;height:100%;background:{bar_color};border-radius:999px;'></div>"
            f"</div>"
            f"<div style='display:flex;justify-content:space-between;font-size:0.75rem;opacity:0.78;'>"
            f"<span>低 {_fmt_price(lo_52)}</span><span>高 {_fmt_price(hi_52)}</span>"
            f"</div></div>",
            unsafe_allow_html=True,
        )


def render_synchronized_stock_technicals(
    *,
    ticker: str,
    company_name: str,
    ohlcv: pd.DataFrame,
    selected_range: str,
    clip_fn,
    market_events: list[dict] | None = None,
    eps_df: pd.DataFrame | None = None,
    show_earnings_lines: bool = True,
) -> None:
    """Render a Fed-Policy-Dashboard-style synchronized multi-panel technicals workbench."""
    st.markdown(
        f"<div style='font-size:1.08rem;font-weight:700;margin:0.4rem 0 0.1rem 0;'>"
        f"1. {html.escape(ticker)} Technicals, Price & Indicators (Synchronized)</div>"
        f"<div class='small-note' style='margin-bottom:0.6rem;'>"
        f"所有面板共享同一时间轴与联动虚线十字准星；可横向拖动平移、滚轮/框选缩放，双击图表还原视图。</div>",
        unsafe_allow_html=True,
    )

    # Row 1: Technical controls (Frequency, Chart Style, MA Type, MA Periods)
    ctrl_1, ctrl_2, ctrl_3, ctrl_4 = st.columns([1.05, 1.35, 0.9, 2.2])
    with ctrl_1:
        frequency = st.selectbox(
            "Frequency",
            ["Daily", "Weekly", "Monthly"],
            index=0,
            key="tech_frequency",
        )
    with ctrl_2:
        chart_style = st.selectbox(
            "Chart Style",
            ["蜡烛图 (Candlestick)", "收盘线 (Line)", "OHLC 柱线 (OHLC)"],
            index=0,
            key="tech_chart_style",
        )
    with ctrl_3:
        ma_type = st.selectbox(
            "MA Type",
            ["SMA", "EMA"],
            index=0,
            key="tech_ma_type",
        )
    with ctrl_4:
        ma_periods = st.multiselect(
            "MA Periods",
            AVAILABLE_MA_PERIODS,
            default=DEFAULT_MA_PERIODS,
            key="tech_ma_periods",
        )
    ma_periods = sorted(int(p) for p in ma_periods)

    # Row 2: Indicator toggle checkboxes (matching Fed Policy Dashboard layout)
    chk_1, chk_2, chk_3, chk_4, chk_5, chk_6 = st.columns([1.05, 1.2, 1.0, 1.25, 1.25, 1.25])
    with chk_1:
        show_volume = st.checkbox("Volume", value=True, key="tech_show_volume")
    with chk_2:
        show_macd = st.checkbox("MACD (12, 26, 9)", value=True, key="tech_show_macd")
    with chk_3:
        show_rsi = st.checkbox("RSI (14)", value=True, key="tech_show_rsi")
    with chk_4:
        show_sr = st.checkbox("Support / Resistance", value=True, key="tech_show_sr")
    with chk_5:
        show_events = st.checkbox("Important Events", value=False, key="tech_show_events")
    with chk_6:
        show_cross = st.checkbox("Mark 20/100 Cross", value=True, key="tech_show_cross")

    # Compute indicators on full resampled history BEFORE clipping to selected range
    resampled = resample_ohlcv(ohlcv, frequency)
    if resampled.empty:
        st.warning(f"{ticker} 在 {frequency} 频率下暂无可用行情数据。")
        return

    full_tech = compute_technicals(resampled, ma_type=ma_type, ma_periods=ma_periods)
    visible = clip_fn(full_tech, selected_range)
    if visible is None or visible.empty:
        visible = full_tech.tail(60)

    # 4 Signal KPI Cards
    _render_kpi_cards(
        ticker=ticker,
        frequency=frequency,
        ma_type=ma_type,
        full_tech=full_tech,
        daily_ohlcv=ohlcv,
    )
    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    # Build dynamic stacked panel layout
    panels = ["price"]
    if show_volume and "Volume" in visible.columns:
        panels.append("volume")
    if show_macd:
        panels.append("macd")
    if show_rsi:
        panels.append("rsi")

    weight_map = {"price": 0.54, "volume": 0.13, "macd": 0.18, "rsi": 0.15}
    raw_weights = [weight_map[p] for p in panels]
    total_w = sum(raw_weights)
    row_heights = [w / total_w for w in raw_weights]
    height_px = 450 + (len(panels) - 1) * 145

    latest = visible.iloc[-1]
    prev = visible.iloc[-2] if len(visible) >= 2 else None
    last_close = float(latest["Close"])
    prev_close = float(prev["Close"]) if (prev is not None and pd.notna(prev["Close"])) else None
    day_pct = (last_close / prev_close - 1.0) if prev_close not in (None, 0) else None

    # Build clean per-panel inline titles with live latest readings (exact Fed Policy style)
    style_short = chart_style.split(" ")[0]
    pct_color = UP_COLOR if (day_pct or 0) >= 0 else DOWN_COLOR
    pct_txt = f" ({day_pct:+.2%})" if day_pct is not None else ""
    ma_tags = []
    for p in ma_periods:
        v = latest.get(f"MA_{p}")
        if pd.notna(v):
            c = MA_PALETTE.get(p, "#60a5fa")
            ma_tags.append(f"<span style='color:{c};'>{ma_type}{p} {_fmt_price(float(v))}</span>")
    price_title = (
        f"<b>{html.escape(ticker)}</b> · {frequency} · {style_short} · {selected_range}  "
        f"<span style='color:{pct_color};font-weight:700;'>{_fmt_price(last_close)}{pct_txt}</span>"
        + ("   " + " · ".join(ma_tags) if ma_tags else "")
    )

    subplot_titles: list[str] = []
    for p in panels:
        if p == "price":
            subplot_titles.append(price_title)
        elif p == "volume":
            lv = float(latest["Volume"]) if pd.notna(latest.get("Volume")) else None
            vma = float(latest["VolMA20"]) if pd.notna(latest.get("VolMA20")) else None
            vr = (lv / vma) if (lv is not None and vma not in (None, 0)) else None
            vr_txt = f" · Vol/MA20 {vr:.2f}x" if vr is not None else ""
            subplot_titles.append(
                f"<b>{html.escape(ticker)} {frequency} Volume</b>  "
                f"<span style='color:#94a3b8;'>{_fmt_compact(lv)}{vr_txt}</span>"
            )
        elif p == "macd":
            d_val = float(latest["MACD"]) if pd.notna(latest.get("MACD")) else None
            s_val = float(latest["Signal"]) if pd.notna(latest.get("Signal")) else None
            h_val = float(latest["Histogram"]) if pd.notna(latest.get("Histogram")) else None
            h_col = UP_COLOR if (h_val or 0) >= 0 else DOWN_COLOR
            parts = []
            if d_val is not None:
                parts.append(f"<span style='color:#3b82f6;'>DIF {d_val:+.2f}</span>")
            if s_val is not None:
                parts.append(f"<span style='color:#f59e0b;'>DEA {s_val:+.2f}</span>")
            if h_val is not None:
                parts.append(f"<span style='color:{h_col};'>Hist {h_val:+.2f}</span>")
            subplot_titles.append(
                f"<b>{html.escape(ticker)} {frequency} MACD (12, 26, 9)</b>  " + "  ".join(parts)
            )
        elif p == "rsi":
            r_val = float(latest["RSI14"]) if pd.notna(latest.get("RSI14")) else None
            if r_val is None:
                r_txt = "—"
            else:
                r_state = "超买" if r_val >= 70 else ("超卖" if r_val <= 30 else "中性")
                r_col = DOWN_COLOR if r_val >= 70 else (UP_COLOR if r_val <= 30 else "#a855f7")
                r_txt = f"<span style='color:{r_col};font-weight:700;'>{r_val:.1f} ({r_state})</span>"
            subplot_titles.append(f"<b>{html.escape(ticker)} {frequency} RSI (14)</b>  {r_txt}")

    fig = make_subplots(
        rows=len(panels),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.055,
        row_heights=row_heights,
        subplot_titles=subplot_titles,
    )

    # Align subplot titles cleanly to the left (TradingView / Fed Policy style)
    for ann in fig.layout.annotations:
        ann.x = 0.0
        ann.xanchor = "left"
        ann.font = dict(size=12)

    row_idx = {name: i + 1 for i, name in enumerate(panels)}

    # --- Panel 1: Price + MAs + S/R + Crosses + Events ---
    r_price = row_idx["price"]
    if chart_style.startswith("蜡烛图"):
        fig.add_trace(
            go.Candlestick(
                x=visible.index,
                open=visible["Open"],
                high=visible["High"],
                low=visible["Low"],
                close=visible["Close"],
                name=ticker,
                increasing=dict(line=dict(color=UP_COLOR, width=1), fillcolor=UP_COLOR),
                decreasing=dict(line=dict(color=DOWN_COLOR, width=1), fillcolor=DOWN_COLOR),
                showlegend=False,
            ),
            row=r_price,
            col=1,
        )
    elif chart_style.startswith("OHLC"):
        fig.add_trace(
            go.Ohlc(
                x=visible.index,
                open=visible["Open"],
                high=visible["High"],
                low=visible["Low"],
                close=visible["Close"],
                name=ticker,
                increasing=dict(line=dict(color=UP_COLOR, width=1.2)),
                decreasing=dict(line=dict(color=DOWN_COLOR, width=1.2)),
                showlegend=False,
            ),
            row=r_price,
            col=1,
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=visible.index,
                y=visible["Close"],
                mode="lines",
                name=ticker,
                line=dict(color="#38bdf8", width=2.0),
                fill="tozeroy",
                fillcolor="rgba(56, 189, 248, 0.07)",
                hovertemplate="%{y:$.2f}<extra>" + ticker + "</extra>",
                showlegend=False,
            ),
            row=r_price,
            col=1,
        )

    for p in ma_periods:
        col = f"MA_{p}"
        if col in visible.columns and visible[col].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=visible.index,
                    y=visible[col],
                    mode="lines",
                    name=f"{ma_type} {p}",
                    line=dict(color=MA_PALETTE.get(p, "#60a5fa"), width=1.35),
                    hovertemplate=f"%{{y:$.2f}}<extra>{ma_type} {p}</extra>",
                    showlegend=False,
                ),
                row=r_price,
                col=1,
            )

    # Support / Resistance horizontal dashed lines with right-side labels
    if show_sr:
        supports, resistances = detect_support_resistance(visible, last_close)
        for lbl, lvl in resistances:
            fig.add_hline(
                y=lvl,
                row=r_price,
                col=1,
                line_width=1.0,
                line_dash="dash",
                line_color="rgba(239, 68, 68, 0.55)",
                annotation_text=f"{lbl} ${lvl:,.2f}",
                annotation_position="top right",
                annotation_font=dict(size=10, color="#ef4444"),
            )
        for lbl, lvl in supports:
            fig.add_hline(
                y=lvl,
                row=r_price,
                col=1,
                line_width=1.0,
                line_dash="dash",
                line_color="rgba(16, 185, 129, 0.55)",
                annotation_text=f"{lbl} ${lvl:,.2f}",
                annotation_position="bottom right",
                annotation_font=dict(size=10, color="#10b981"),
            )

    # Current price subtle dotted reference line + right-axis highlight tag
    fig.add_hline(
        y=last_close,
        row=r_price,
        col=1,
        line_width=0.9,
        line_dash="dot",
        line_color="rgba(148, 163, 184, 0.55)",
    )
    fig.add_annotation(
        x=1.004,
        xref="paper",
        y=last_close,
        yref="y",
        text=f"<b>${last_close:,.2f}</b>",
        showarrow=False,
        xanchor="left",
        yanchor="middle",
        bgcolor=pct_color,
        font=dict(color="white", size=10.5),
        borderpad=3,
    )

    # Mark 20/100 MA Golden / Death Cross
    if show_cross:
        golden, death = detect_ma_crosses(visible, "MA_20", "MA_100")
        if not golden.empty:
            fig.add_trace(
                go.Scatter(
                    x=golden.index,
                    y=golden["MA_20"],
                    mode="markers",
                    name=f"{ma_type}20/100 金叉",
                    marker=dict(symbol="triangle-up", size=10, color=UP_COLOR, line=dict(color="#ffffff", width=0.8)),
                    hovertemplate="金叉 (20上穿100)<br>%{y:$.2f}<extra></extra>",
                    showlegend=False,
                ),
                row=r_price,
                col=1,
            )
        if not death.empty:
            fig.add_trace(
                go.Scatter(
                    x=death.index,
                    y=death["MA_20"],
                    mode="markers",
                    name=f"{ma_type}20/100 死叉",
                    marker=dict(symbol="triangle-down", size=10, color=DOWN_COLOR, line=dict(color="#ffffff", width=0.8)),
                    hovertemplate="死叉 (20下穿100)<br>%{y:$.2f}<extra></extra>",
                    showlegend=False,
                ),
                row=r_price,
                col=1,
            )

    # Historical earnings release dates (vertical dashed lines) + optional Macro Important Events
    if show_earnings_lines or show_events:
        x_min = pd.Timestamp(visible.index.min()).tz_localize(None)
        x_max = pd.Timestamp(visible.index.max()).tz_localize(None)
        y_top = float(pd.to_numeric(visible["High"], errors="coerce").max())
        event_x: list[pd.Timestamp] = []
        event_y: list[float] = []
        event_tips: list[str] = []

        if show_earnings_lines and eps_df is not None and not eps_df.empty:
            eps_dates = eps_df["Date"] if "Date" in eps_df.columns else eps_df.index
            for idx_i, raw_ed in enumerate(eps_dates):
                ed = pd.to_datetime(raw_ed, errors="coerce")
                if pd.isna(ed):
                    continue
                ed = pd.Timestamp(ed).tz_localize(None).normalize()
                if x_min <= ed <= x_max:
                    snapped = _snap_to_trading_day(ed, visible.index)
                    if snapped is None:
                        continue
                    fig.add_vline(
                        x=snapped.strftime("%Y-%m-%d"),
                        row=r_price,
                        col=1,
                        line_width=1.0,
                        line_dash="dash",
                        line_color="rgba(59, 130, 246, 0.45)",
                    )
                    q_eps = eps_df["Quarterly EPS"].iloc[idx_i] if "Quarterly EPS" in eps_df.columns else np.nan
                    eps_txt = f" · EPS ${float(q_eps):.2f}" if pd.notna(q_eps) else ""
                    event_x.append(snapped)
                    event_y.append(y_top)
                    event_tips.append(f"财报发布日 {ed.strftime('%Y-%m-%d')}{eps_txt}")

        if show_events:
            for ev in (market_events or []):
                if ev.get("kind") == "range":
                    continue
                ed = pd.to_datetime(ev.get("date"), errors="coerce")
                if pd.isna(ed):
                    continue
                ed = pd.Timestamp(ed).tz_localize(None).normalize()
                if x_min <= ed <= x_max:
                    snapped = _snap_to_trading_day(ed, visible.index)
                    if snapped is None:
                        continue
                    fig.add_vline(
                        x=snapped.strftime("%Y-%m-%d"),
                        row=r_price,
                        col=1,
                        line_width=1.0,
                        line_dash="dot",
                        line_color="rgba(148, 163, 184, 0.48)",
                    )
                    event_x.append(snapped)
                    event_y.append(y_top)
                    event_tips.append(str(ev.get("label") or "重要事件"))

        if event_x:
            fig.add_trace(
                go.Scatter(
                    x=event_x,
                    y=event_y,
                    mode="markers",
                    name="Events",
                    marker=dict(symbol="diamond", size=6.5, color="#3b82f6", line=dict(color="#ffffff", width=0.8)),
                    text=event_tips,
                    hovertemplate="%{text}<extra></extra>",
                    showlegend=False,
                ),
                row=r_price,
                col=1,
            )

    # --- Panel 2: Volume ---
    if "volume" in row_idx:
        r_vol = row_idx["volume"]
        bar_colors = np.where(
            visible["Close"] >= visible["Open"],
            "rgba(16, 185, 129, 0.55)",
            "rgba(239, 68, 68, 0.55)",
        )
        fig.add_trace(
            go.Bar(
                x=visible.index,
                y=visible["Volume"],
                name="Volume",
                marker_color=bar_colors,
                showlegend=False,
                hovertemplate="%{y:,.0f}<extra>Volume</extra>",
            ),
            row=r_vol,
            col=1,
        )
        if "VolMA20" in visible.columns and visible["VolMA20"].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=visible.index,
                    y=visible["VolMA20"],
                    mode="lines",
                    name="Vol MA20",
                    line=dict(color="#f59e0b", width=1.2),
                    showlegend=False,
                    hovertemplate="%{y:,.0f}<extra>Vol MA20</extra>",
                ),
                row=r_vol,
                col=1,
            )

    # --- Panel 3: MACD (12, 26, 9) ---
    if "macd" in row_idx:
        r_macd = row_idx["macd"]
        hist_vals = pd.to_numeric(visible["Histogram"], errors="coerce")
        hist_colors = np.where(
            hist_vals >= 0,
            "rgba(16, 185, 129, 0.55)",
            "rgba(239, 68, 68, 0.55)",
        )
        fig.add_trace(
            go.Bar(
                x=visible.index,
                y=hist_vals,
                name="MACD Hist",
                marker_color=hist_colors,
                showlegend=False,
                hovertemplate="%{y:+.2f}<extra>Hist</extra>",
            ),
            row=r_macd,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=visible.index,
                y=visible["MACD"],
                mode="lines",
                name="DIF",
                line=dict(color="#3b82f6", width=1.4),
                showlegend=False,
                hovertemplate="%{y:+.2f}<extra>DIF</extra>",
            ),
            row=r_macd,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=visible.index,
                y=visible["Signal"],
                mode="lines",
                name="DEA",
                line=dict(color="#f59e0b", width=1.3),
                showlegend=False,
                hovertemplate="%{y:+.2f}<extra>DEA</extra>",
            ),
            row=r_macd,
            col=1,
        )
        fig.add_hline(y=0, row=r_macd, col=1, line_width=0.9, line_color="rgba(148, 163, 184, 0.45)")

    # --- Panel 4: RSI (14) ---
    if "rsi" in row_idx:
        r_rsi = row_idx["rsi"]
        fig.add_hrect(
            y0=30,
            y1=70,
            row=r_rsi,
            col=1,
            fillcolor="rgba(168, 85, 247, 0.06)",
            line_width=0,
            layer="below",
        )
        fig.add_hline(y=70, row=r_rsi, col=1, line_width=0.9, line_dash="dash", line_color="rgba(239, 68, 68, 0.5)")
        fig.add_hline(y=50, row=r_rsi, col=1, line_width=0.7, line_dash="dot", line_color="rgba(148, 163, 184, 0.3)")
        fig.add_hline(y=30, row=r_rsi, col=1, line_width=0.9, line_dash="dash", line_color="rgba(16, 185, 129, 0.5)")
        fig.add_trace(
            go.Scatter(
                x=visible.index,
                y=visible["RSI14"],
                mode="lines",
                name="RSI(14)",
                line=dict(color="#a855f7", width=1.5),
                showlegend=False,
                hovertemplate="%{y:.1f}<extra>RSI(14)</extra>",
            ),
            row=r_rsi,
            col=1,
        )
        fig.update_yaxes(range=[0, 100], tickvals=[0, 30, 50, 70, 100], row=r_rsi, col=1)

    # Synchronized styling across all panels (right-side Y-axis + vertical dashed crosshair)
    fig.update_layout(
        height=height_px,
        margin=dict(l=12, r=66, t=34, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        spikedistance=-1,
        dragmode="pan",
        showlegend=False,
        xaxis_rangeslider_visible=False,
        font=dict(size=11.5),
    )

    xaxis_kwargs: dict = dict(
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.08)",
        zeroline=False,
        showline=True,
        linecolor="rgba(148, 163, 184, 0.22)",
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikethickness=1,
        spikedash="dash",
        spikecolor="rgba(148, 163, 184, 0.72)",
        rangeslider_visible=False,
    )
    if frequency == "Daily":
        daily_breaks = _daily_rangebreaks(full_tech.index)
        if daily_breaks:
            xaxis_kwargs["rangebreaks"] = daily_breaks

    fig.update_xaxes(**xaxis_kwargs)
    fig.update_yaxes(
        side="right",
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.12)",
        zeroline=False,
        showline=False,
    )
    fig.update_yaxes(tickprefix="$", row=r_price, col=1)

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displaylogo": False, "scrollZoom": False},
    )
