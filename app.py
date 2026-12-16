from __future__ import annotations

from datetime import datetime, time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from dotenv import load_dotenv

from config import ALL_TICKERS, SECTORS, NAME_MAP
from event_engine import get_market_events, auto_event_metadata
from sector_fundamentals_view import render_sector_fundamentals
from stock_technicals_view import (
    _daily_rangebreaks,
    _snap_to_trading_day,
    render_synchronized_stock_technicals,
)
from data_layer import (
    INDEX_BASE_DATE,
    INDEX_BASE_VALUE,
    alpaca_enabled,
    alpaca_snapshots,
    avg_3m_volume,
    build_sector_index,
    clear_all_market_caches,
    clear_single_stock_caches,
    download_history,
    download_regular_closes,
    download_volume_history,
    eod_store_status,
    finnhub_enabled,
    finnhub_quotes,
    fundamentals_for,
    latest_close_with_date,
    latest_regular_close,
    market_caps,
    market_state,
    pct_change_period,
    return_since,
    twelve_data_enabled,
    twelve_data_quotes,
    yahoo_latest,
    stock_ohlcv,
    valuation_history,
    eps_history,
    eps_revision_trend,
    eps_consensus_context,
    company_event_snapshot,
    company_news_feed,
    cashflow_leverage_history,
)

load_dotenv()

st.set_page_config(
    page_title="AI Equity Dashboard",
    page_icon="◈",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.1rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {
        background: rgba(127,127,127,.06);
        border: 1px solid rgba(127,127,127,.18);
        padding: 12px;
        border-radius: 12px;
    }
    .small-note {font-size:.82rem; opacity:.72;}
    .level3-chart-title {font-size:1.02rem; font-weight:700; margin:1.35rem 0 .35rem 0;}
    .level3-divider {height:1px; background:rgba(127,127,127,.16); margin:.45rem 0 1.1rem 0;}
    </style>
    """,
    unsafe_allow_html=True,
)

POSITIVE_COLOR = "#16a34a"
NEGATIVE_COLOR = "#dc2626"
ZERO_COLOR = "#6b7280"
VOLUME_ALERT_COLOR = "#d97706"


def fmt_pct(x):
    return "—" if x is None or pd.isna(x) else f"{x:+.2%}"


def fmt_num(x, decimals=1):
    return "—" if x is None or pd.isna(x) else f"{x:,.{decimals}f}"


def fmt_price(x):
    return "—" if x is None or pd.isna(x) else f"${x:,.2f}"


def fmt_compact(x, dollar=False):
    if x is None or pd.isna(x):
        return "—"
    x = float(x)
    prefix = "$" if dollar else ""
    for unit, div in [("T", 1e12), ("B", 1e9), ("M", 1e6), ("K", 1e3)]:
        if abs(x) >= div:
            return f"{prefix}{x / div:.2f}{unit}"
    return f"{prefix}{x:,.0f}"


def fmt_ratio(x):
    return "—" if x is None or pd.isna(x) else f"{x:.2f}x"


def fmt_pe(x):
    return "—" if x is None or pd.isna(x) else f"{x:.1f}x"


def return_css(value):
    if value is None or pd.isna(value):
        return f"color: {ZERO_COLOR};"
    if float(value) > 0:
        return f"color: {POSITIVE_COLOR}; font-weight: 600;"
    if float(value) < 0:
        return f"color: {NEGATIVE_COLOR}; font-weight: 600;"
    return f"color: {ZERO_COLOR};"


def volume_ratio_css(value):
    if value is None or pd.isna(value):
        return f"color: {ZERO_COLOR};"
    if float(value) >= 1.5:
        return f"color: {VOLUME_ALERT_COLOR}; font-weight: 700;"
    return ""


def style_numeric_table(
    df: pd.DataFrame,
    formatters: dict,
    return_cols: list[str],
    volume_col: str | None = None,
):
    """Keep numeric dtype so Streamlit right-aligns numeric columns."""
    styler = df.style.format(formatters, na_rep="—")

    cols = [c for c in return_cols if c in df.columns]
    if cols:
        styler = styler.map(return_css, subset=cols)

    if volume_col and volume_col in df.columns:
        styler = styler.map(volume_ratio_css, subset=[volume_col])

    return styler


# -----------------------------------------------------------------------------
# Market state / API state
# -----------------------------------------------------------------------------
state = market_state()
alpaca_ok = alpaca_enabled()
finnhub_ok = finnhub_enabled()
td_enabled = twelve_data_enabled()
any_live_stock_provider = alpaca_ok or finnhub_ok or td_enabled
eod_status = eod_store_status()
status_color = "🟢" if state.is_open else "⚪"

LIVE_QUOTE_TTL_SECONDS = 15 * 60
_now_ts = datetime.now().timestamp()

if "live_quotes_all" not in st.session_state:
    st.session_state.live_quotes_all = {}
if "live_quotes_updated_ts" not in st.session_state:
    st.session_state.live_quotes_updated_ts = 0.0
if "live_benchmark_quotes" not in st.session_state:
    st.session_state.live_benchmark_quotes = {}
if "live_benchmark_updated_ts" not in st.session_state:
    st.session_state.live_benchmark_updated_ts = 0.0
if "live_updated_at_global" not in st.session_state:
    st.session_state.live_updated_at_global = None

# Expire manually fetched intraday quotes after 15 minutes so stale session
# snapshots never override fresher market/closing prices.
if (
    st.session_state.live_quotes_all
    and (_now_ts - float(st.session_state.live_quotes_updated_ts or 0.0)) > LIVE_QUOTE_TTL_SECONDS
):
    st.session_state.live_quotes_all = {}
    st.session_state.live_quotes_updated_ts = 0.0

if (
    st.session_state.live_benchmark_quotes
    and (_now_ts - float(st.session_state.live_benchmark_updated_ts or 0.0)) > LIVE_QUOTE_TTL_SECONDS
):
    st.session_state.live_benchmark_quotes = {}
    st.session_state.live_benchmark_updated_ts = 0.0


def fetch_live_stock_quotes(tickers: tuple[str, ...]) -> tuple[dict[str, dict], list[str]]:
    """Fetch live US stock quotes in priority order: Alpaca -> Finnhub -> Twelve Data."""
    merged: dict[str, dict] = {}
    providers_used: list[str] = []
    remaining = tuple(dict.fromkeys(tickers))

    if alpaca_ok and remaining:
        alp = alpaca_snapshots(remaining)
        if alp:
            merged.update(alp)
            providers_used.append("Alpaca")
            remaining = tuple(t for t in remaining if t not in merged)

    if finnhub_ok and remaining:
        fh = finnhub_quotes(remaining)
        if fh:
            merged.update(fh)
            providers_used.append("Finnhub")
            remaining = tuple(t for t in remaining if t not in merged)

    if td_enabled and remaining:
        td = twelve_data_quotes(remaining)
        if td:
            for sym, item in td.items():
                if isinstance(item, dict):
                    merged[sym] = {**item, "source": "Twelve Data"}
            providers_used.append("Twelve Data")

    return merged, providers_used


def pick_freshest_closed_pair(
    candidates: list[tuple[float | None, float | None, pd.Timestamp | None, str, int]],
) -> tuple[float | None, float | None, pd.Timestamp | None, str]:
    """Select the newest-dated matched (close, prev_close) pair across sources.

    Each candidate is ``(close, prev_close, close_date, source_label, priority)``
    where a lower ``priority`` wins ties on the exact same trading date.
    """
    valid_pairs: list[tuple[pd.Timestamp, int, float, float, pd.Timestamp | None, str]] = []
    valid_singles: list[tuple[pd.Timestamp, int, float, pd.Timestamp | None, str]] = []
    epoch = pd.Timestamp("1900-01-01")

    for close_val, prev_val, close_dt, label, prio in candidates:
        try:
            c = float(close_val) if close_val is not None else None
        except Exception:
            c = None
        if c is None or not np.isfinite(c) or c <= 0:
            continue

        norm_dt = (
            pd.Timestamp(close_dt).tz_localize(None).normalize()
            if close_dt is not None and pd.notna(close_dt)
            else None
        )
        sort_dt = norm_dt if norm_dt is not None else epoch

        try:
            p = float(prev_val) if prev_val is not None else None
        except Exception:
            p = None

        if p is not None and np.isfinite(p) and p > 0:
            valid_pairs.append((sort_dt, prio, c, p, norm_dt, label))
        else:
            valid_singles.append((sort_dt, prio, c, norm_dt, label))

    if valid_pairs:
        valid_pairs.sort(key=lambda x: (-x[0].value, x[1]))
        _, _, c, p, dt, label = valid_pairs[0]
        return c, p, dt, label

    if valid_singles:
        valid_singles.sort(key=lambda x: (-x[0].value, x[1]))
        _, _, c, dt, label = valid_singles[0]
        return c, None, dt, label

    return None, None, None, "Close"


MARKET_OVERVIEW = {
    "道琼斯工业指数": {"yahoo": "^DJI", "twelve": "DJI", "live_mode": "us"},
    "标普500指数": {"yahoo": "^GSPC", "twelve": "SPX", "live_mode": "us"},
    "纳斯达克综合指数": {"yahoo": "^IXIC", "twelve": "IXIC", "live_mode": "us"},
    "纳斯达克100": {"yahoo": "^NDX", "twelve": "NDX", "live_mode": "us"},
    "iShares Russell 1000 Value ETF（IWD）": {"yahoo": "IWD", "twelve": "IWD", "live_mode": "us"},
    "iShares Russell 1000 Growth ETF（IWF）": {"yahoo": "IWF", "twelve": "IWF", "live_mode": "us"},
    "NASDAQ Biotechnology Index": {"yahoo": "^NBI", "twelve": "NBI", "live_mode": "us"},
    "比特币": {"yahoo": "BTC-USD", "twelve": "BTC/USD", "live_mode": "always"},
    "黄金": {"yahoo": "GC=F", "twelve": "XAU/USD", "live_mode": "weekday_24h"},
    "石油（Brent）": {"yahoo": "BZ=F", "twelve": "XBR/USD", "live_mode": "weekday_24h"},
    "铜": {"yahoo": "HG=F", "twelve": "HG1", "live_mode": "weekday_24h"},
    "美元指数": {"yahoo": "DX-Y.NYB", "twelve": "DXY", "live_mode": "weekday_24h"},
}


def market_live_allowed(mode: str) -> bool:
    """Whether an instrument should use a freshly requested intraday quote now."""
    if mode == "always":
        return True
    if mode == "us":
        return state.is_open
    if mode == "weekday_24h":
        # FX/spot commodity feeds trade effectively around the clock Monday-Friday.
        return state.now_et.weekday() < 5
    return False


# -----------------------------------------------------------------------------
# Page header + lazy top-level navigation (avoids running hidden pages on rerun)
# -----------------------------------------------------------------------------
active_providers = []
if alpaca_ok:
    active_providers.append("Alpaca")
if finnhub_ok:
    active_providers.append("Finnhub")
if td_enabled:
    active_providers.append("Twelve Data")
active_providers.append("Yahoo")

eod_line = (
    f"EOD 快照：{eod_status['stocks_as_of']}（{eod_status['price_source']}）"
    if eod_status.get("stocks_as_of")
    else "EOD 快照：待首次同步（当前实时回退）"
)

page_l, page_r = st.columns([3, 2])
with page_l:
    st.title("AI Equity Dashboard")
    st.caption("市场概览 · 15个AI产业链板块 · Breadth/Heatmap · 个股相对表现与估值 · 最新公司新闻")
with page_r:
    st.markdown(
        f"**{status_color} Market Status: {state.label}**  \n"
        f"ET {state.now_et.strftime('%Y-%m-%d %H:%M:%S')}  \n"
        f"Sources: {' · '.join(active_providers)}  \n"
        f"<span class='small-note'>{eod_line}</span>",
        unsafe_allow_html=True,
    )

active_page = st.radio(
    "页面切换",
    ["Dashboard", "Latest Company News", "S&P 500 Sector Fundamentals"],
    horizontal=True,
    label_visibility="collapsed",
    key="top_level_page",
)

if active_page == "Dashboard":
    current_sector_key = st.session_state.get("sector_selector")
    if current_sector_key not in SECTORS:
        current_sector_key = next(iter(SECTORS.keys()))
    current_sector_tickers = tuple(t for t, _ in SECTORS[current_sector_key])
    live_benchmark_symbols = tuple(
        v["twelve"]
        for v in MARKET_OVERVIEW.values()
        if v.get("twelve") and market_live_allowed(v.get("live_mode", "us"))
    )

    btn_c1, btn_c2, btn_c3, note_c = st.columns([1.2, 1.35, 1.25, 2.7])
    with btn_c1:
        refresh_market = st.button(
            f"刷新市场概览 ({len(live_benchmark_symbols)})" if td_enabled and live_benchmark_symbols else "刷新市场行情",
            type="primary",
            use_container_width=True,
            help="仅刷新当前处于交易状态的市场概览标的；未配置 Twelve Data 时刷新 Yahoo 缓存。",
        )
    with btn_c2:
        refresh_sector = st.button(
            f"刷新当前板块 ({len(current_sector_tickers)})",
            disabled=(not state.is_open),
            use_container_width=True,
            help="美股盘中刷新三级当前选中的板块成分股（2-6只），优先走 Alpaca/Finnhub/Twelve Data。",
        )
    with btn_c3:
        refresh_all_or_close = st.button(
            f"刷新全部AI股 ({len(ALL_TICKERS)})" if state.is_open else "刷新收盘缓存",
            disabled=(state.is_open and not any_live_stock_provider),
            use_container_width=True,
            help=(
                "美股盘中批量刷新全部56只AI股票（Alpaca 仅需2次批量请求；否则回退 Finnhub / Twelve Data）。"
                if state.is_open
                else "收盘后强制清除全部行情、收盘价、市值、估值与个股图表缓存并重新拉取最新数据。"
            ),
        )
    with note_c:
        last_refresh = st.session_state.live_updated_at_global
        if last_refresh:
            st.caption(
                f"最近手动刷新：{last_refresh} ET（盘中手动快照 15 分钟自动过期，避免陈旧价格覆盖最新行情）。"
            )
        elif not any_live_stock_provider:
            st.caption("当前使用 EOD 离线快照 + Yahoo 回退；配置免费 Alpaca / Finnhub Key 后可获得更稳的收盘与盘中刷新。")
        else:
            st.caption(
                "默认首屏零盘中额度消耗：优先读 EOD 收盘快照，盘中按需点「刷新当前板块」或「刷新全部AI股」。"
            )

    if refresh_market:
        for fn in (twelve_data_quotes, alpaca_snapshots, finnhub_quotes, yahoo_latest):
            try:
                fn.clear()
            except Exception:
                pass
        if td_enabled and live_benchmark_symbols:
            with st.spinner(f"正在刷新 {len(live_benchmark_symbols)} 个开市市场标的…"):
                benchmark_live = twelve_data_quotes(live_benchmark_symbols)
            if benchmark_live:
                st.session_state.live_benchmark_quotes = {
                    **st.session_state.live_benchmark_quotes,
                    **benchmark_live,
                }
                st.session_state.live_benchmark_updated_ts = datetime.now().timestamp()
                st.session_state.live_updated_at_global = datetime.now(state.now_et.tzinfo).strftime("%Y-%m-%d %H:%M:%S")
                st.success(f"市场概览实时刷新完成：{len(benchmark_live)} / {len(live_benchmark_symbols)}。")
            else:
                st.session_state.live_benchmark_quotes = {}
                st.session_state.live_benchmark_updated_ts = 0.0
                st.warning("Twelve Data 未返回有效市场实时行情，已刷新 Yahoo 缓存回退展示。")
        else:
            st.session_state.live_benchmark_quotes = {}
            st.session_state.live_benchmark_updated_ts = 0.0
            st.session_state.live_updated_at_global = datetime.now(state.now_et.tzinfo).strftime("%Y-%m-%d %H:%M:%S")
            st.info("已刷新市场概览行情缓存。")

    if refresh_sector and state.is_open:
        for fn in (alpaca_snapshots, finnhub_quotes, twelve_data_quotes, yahoo_latest):
            try:
                fn.clear()
            except Exception:
                pass
        if any_live_stock_provider:
            with st.spinner(f"正在刷新当前板块 {current_sector_key}（{len(current_sector_tickers)} 只）…"):
                sector_live, used = fetch_live_stock_quotes(current_sector_tickers)
            if sector_live:
                st.session_state.live_quotes_all = {
                    **st.session_state.live_quotes_all,
                    **sector_live,
                }
                st.session_state.live_quotes_updated_ts = datetime.now().timestamp()
                st.session_state.live_updated_at_global = datetime.now(state.now_et.tzinfo).strftime("%Y-%m-%d %H:%M:%S")
                st.success(
                    f"当前板块实时刷新完成：{len(sector_live)} / {len(current_sector_tickers)}（来源：{' + '.join(used)}）。"
                )
            else:
                st.warning("实时接口未返回当前板块行情，已刷新 Yahoo 盘中缓存。")
        else:
            st.session_state.live_updated_at_global = datetime.now(state.now_et.tzinfo).strftime("%Y-%m-%d %H:%M:%S")
            st.info(f"已刷新 {current_sector_key} 的 Yahoo 缓存。")

    if refresh_all_or_close:
        if state.is_open and any_live_stock_provider:
            for fn in (alpaca_snapshots, finnhub_quotes, twelve_data_quotes):
                try:
                    fn.clear()
                except Exception:
                    pass
            with st.spinner(f"正在批量刷新全部 {len(ALL_TICKERS)} 只 AI 股票…"):
                stock_quotes, used = fetch_live_stock_quotes(tuple(ALL_TICKERS))
            if stock_quotes:
                st.session_state.live_quotes_all = {
                    **st.session_state.live_quotes_all,
                    **stock_quotes,
                }
                st.session_state.live_quotes_updated_ts = datetime.now().timestamp()
                st.session_state.live_updated_at_global = datetime.now(state.now_et.tzinfo).strftime("%Y-%m-%d %H:%M:%S")
                st.success(
                    f"全板块 AI 股票实时刷新完成：{len(stock_quotes)} / {len(ALL_TICKERS)}（来源：{' + '.join(used)}）。"
                )
            else:
                st.warning("批量刷新未返回有效数据，建议稍后重试或改用「刷新当前板块」。")
        else:
            clear_all_market_caches()
            st.session_state.live_quotes_all = {}
            st.session_state.live_quotes_updated_ts = 0.0
            st.session_state.live_benchmark_quotes = {}
            st.session_state.live_benchmark_updated_ts = 0.0
            st.session_state.live_updated_at_global = datetime.now(state.now_et.tzinfo).strftime("%Y-%m-%d %H:%M:%S")
            st.success("已彻底清空行情、收盘价、市值、估值与四级个股图表缓存，正在重新加载最新数据。")

    live_quotes_all = st.session_state.live_quotes_all if state.is_open else {}
    live_benchmark_quotes = st.session_state.live_benchmark_quotes


    # -----------------------------------------------------------------------------
    # Core data
    # -----------------------------------------------------------------------------
    with st.spinner("加载历史行情与市值数据…"):
        prices = download_history(tuple(ALL_TICKERS), period="10y")
        caps = market_caps(tuple(ALL_TICKERS))
        # After the US close, build one unified regular-close snapshot shared by
        # the heatmap, sector table, and individual stock table. When Alpaca is
        # configured, top up with its batch snapshot so stale Yahoo closes never win.
        closed_alpaca_snaps = (
            alpaca_snapshots(tuple(ALL_TICKERS))
            if (not state.is_open and alpaca_ok)
            else {}
        )
        regular_closes = (
            download_regular_closes(tuple(ALL_TICKERS), period="5d")
            if not state.is_open
            else pd.DataFrame()
        )

    if prices.empty:
        st.error("暂时无法取得历史行情。请检查网络或稍后重试。")
        st.stop()


    # -----------------------------------------------------------------------------
    # Helpers for consistent intraday & closed-session daily-return logic
    # -----------------------------------------------------------------------------
    def prior_close_for_live(price_frame: pd.DataFrame, ticker: str) -> float | None:
        if ticker not in price_frame.columns:
            return None
        s = price_frame[ticker].dropna()
        if s.empty:
            return None
        last_dt = pd.Timestamp(s.index[-1]).date()
        if last_dt == state.now_et.date():
            return float(s.iloc[-2]) if len(s) >= 2 else None
        return float(s.iloc[-1])

    def live_sector_daily_return(
        tickers: list[str],
        quotes: dict[str, dict],
    ) -> float | None:
        numerator = 0.0
        denominator = 0.0
        for ticker in tickers:
            td = quotes.get(ticker, {})
            cap = caps.get(ticker)
            if not td or not cap:
                continue
            hist_prior = prior_close_for_live(prices, ticker)
            try:
                latest_price = float(td.get("close")) if td.get("close") is not None else None
            except Exception:
                latest_price = None
            try:
                prev_close = float(td.get("previous_close")) if td.get("previous_close") is not None else hist_prior
            except Exception:
                prev_close = hist_prior
            if latest_price is None or prev_close in (None, 0):
                continue
            stock_return = latest_price / float(prev_close) - 1.0
            numerator += float(cap) * stock_return
            denominator += float(cap)
        return numerator / denominator if denominator > 0 else None


    def closed_sector_daily_snapshot(
        tickers: list[str],
        closes: pd.DataFrame,
        snapshots: dict[str, dict] | None = None,
    ) -> tuple[float | None, pd.Timestamp | None]:
        """Cap-weighted regular-session close/previous-close move after market close.

        Uses the freshest trading date available across Alpaca snapshots,
        ``regular_closes``, and ``prices`` so stale cached rows never suppress a
        fresher completed session.
        """
        snapshots = snapshots or {}
        per_ticker: list[tuple[str, float, float, pd.Timestamp]] = []
        for ticker in tickers:
            cap = caps.get(ticker)
            if not cap:
                continue
            candidates = []
            snap = snapshots.get(ticker)
            if isinstance(snap, dict):
                candidates.append(
                    (
                        snap.get("regular_close"),
                        snap.get("regular_prev_close"),
                        snap.get("regular_close_date"),
                        snap.get("source") or "Alpaca",
                        0,
                    )
                )
            reg_c, reg_p, reg_dt = latest_close_with_date(closes, ticker)
            candidates.append((reg_c, reg_p, reg_dt, "Regular", 1))
            hist_c, hist_p, hist_dt = latest_close_with_date(prices, ticker)
            candidates.append((hist_c, hist_p, hist_dt, "History", 2))

            c_val, p_val, dt_val, _ = pick_freshest_closed_pair(candidates)
            if c_val is not None and p_val not in (None, 0) and dt_val is not None:
                per_ticker.append((ticker, c_val, p_val, dt_val))

        if not per_ticker:
            return None, None

        asof = max(dt for _, _, _, dt in per_ticker)
        numerator = 0.0
        denominator = 0.0
        for ticker, c_val, p_val, dt_val in per_ticker:
            if dt_val != asof:
                continue
            cap = float(caps[ticker])
            numerator += cap * (c_val / p_val - 1.0)
            denominator += cap

        if denominator <= 0:
            return None, asof
        return numerator / denominator, asof


    def latest_from_td(item: dict | None) -> tuple[float | None, float | None, float | None]:
        item = item or {}
        try:
            price = float(item.get("close")) if item.get("close") is not None else None
        except Exception:
            price = None
        try:
            prev = float(item.get("previous_close")) if item.get("previous_close") is not None else None
        except Exception:
            prev = None
        try:
            volume = float(item.get("volume")) if item.get("volume") is not None else None
        except Exception:
            volume = None
        return price, prev, volume


    # -----------------------------------------------------------------------------
    # 一级：市场概览
    # -----------------------------------------------------------------------------
    st.subheader("一级：市场概览")

    benchmark_yahoo_tickers = tuple(
        dict.fromkeys(v["yahoo"] for v in MARKET_OVERVIEW.values() if v.get("yahoo"))
    )
    with st.spinner("加载全球市场概览…"):
        benchmark_prices = download_history(benchmark_yahoo_tickers, period="10y")
        benchmark_quotes = yahoo_latest(benchmark_yahoo_tickers)

    market_rows: list[dict] = []
    us_benchmark_dates: list[pd.Timestamp] = []
    for label, ids in MARKET_OVERVIEW.items():
        yt = ids.get("yahoo")
        td_symbol = ids.get("twelve")
        live_mode = ids.get("live_mode", "us")
        use_live = market_live_allowed(live_mode)

        if yt and yt in benchmark_prices.columns:
            hist = benchmark_prices[yt].dropna()
        else:
            hist = pd.Series(dtype=float)

        hist_last, hist_prev, hist_dt = latest_close_with_date(benchmark_prices, yt) if yt else (None, None, None)
        hist_live_prior = prior_close_for_live(benchmark_prices, yt) if yt else None
        yq = benchmark_quotes.get(yt, {}) if yt else {}

        td_item = live_benchmark_quotes.get(td_symbol, {}) if (use_live and td_symbol) else {}

        if td_item:
            level, prev_close, _ = latest_from_td(td_item)
            level = level or yq.get("price") or hist_last
            prev_close = prev_close or yq.get("previous_close") or hist_live_prior or hist_prev
            if live_mode == "us":
                us_benchmark_dates.append(pd.Timestamp(state.now_et.date()))
        elif use_live:
            level = yq.get("price") or hist_last
            prev_close = yq.get("previous_close") or hist_live_prior or hist_prev
            if live_mode == "us" and yq.get("regular_close_date") is not None:
                us_benchmark_dates.append(pd.Timestamp(yq.get("regular_close_date")).tz_localize(None))
        else:
            level, prev_close, close_dt, _ = pick_freshest_closed_pair(
                [
                    (yq.get("regular_close"), yq.get("regular_prev_close"), yq.get("regular_close_date"), "Yahoo", 0),
                    (hist_last, hist_prev, hist_dt, "EOD", 1),
                ]
            )
            if live_mode == "us" and close_dt is not None:
                us_benchmark_dates.append(close_dt)

        daily = (float(level) / float(prev_close) - 1.0) if level is not None and prev_close not in (None, 0) else None
        market_rows.append(
            {
                "市场": label,
                "点位/价格": level,
                "当日": daily,
                "YTD": return_since(hist, float(level), ytd=True) if level is not None and not hist.empty else None,
                "1M": return_since(hist, float(level), months=1) if level is not None and not hist.empty else None,
                "3M": return_since(hist, float(level), months=3) if level is not None and not hist.empty else None,
                "6M": return_since(hist, float(level), months=6) if level is not None and not hist.empty else None,
                "1Y": return_since(hist, float(level), years=1) if level is not None and not hist.empty else None,
                "3Y": return_since(hist, float(level), years=3) if level is not None and not hist.empty else None,
                "5Y": return_since(hist, float(level), years=5) if level is not None and not hist.empty else None,
            }
        )

    if us_benchmark_dates:
        bench_asof_str = max(us_benchmark_dates).strftime("%Y-%m-%d")
        st.caption(
            f"美股基准数据截至：**{bench_asof_str}**（{'盘中实时/延迟行情' if state.is_open else '收盘 regular close'}；加密货币/商品/美元按当前交易时段更新）。"
        )

    market_df = pd.DataFrame(market_rows)
    market_formatters = {
        "点位/价格": lambda x: fmt_num(x, 2),
        "当日": fmt_pct,
        "YTD": fmt_pct,
        "1M": fmt_pct,
        "3M": fmt_pct,
        "6M": fmt_pct,
        "1Y": fmt_pct,
        "3Y": fmt_pct,
        "5Y": fmt_pct,
    }
    market_styler = style_numeric_table(
        market_df,
        formatters=market_formatters,
        return_cols=["当日", "YTD", "1M", "3M", "6M", "1Y", "3Y", "5Y"],
    )
    st.dataframe(market_styler, use_container_width=True, hide_index=True, height=520)


    # -----------------------------------------------------------------------------
    # 二级：AI产业链板块总览
    # -----------------------------------------------------------------------------
    st.subheader("二级：AI产业链板块")

    sector_rows: list[dict] = []
    sector_series: dict[str, pd.Series] = {}
    sector_asof_dates: list[pd.Timestamp] = []
    for sector, members in SECTORS.items():
        tickers = [ticker for ticker, _ in members]
        idx = build_sector_index(
            prices,
            tickers,
            caps,
            base_date=INDEX_BASE_DATE,
            base=INDEX_BASE_VALUE,
        )
        idx_view = idx.copy()
        latest = float(idx.iloc[-1]) if not idx.empty else None
        daily = float(idx.pct_change(fill_method=None).iloc[-1]) if len(idx) >= 2 else None

        if state.is_open and live_quotes_all:
            live_daily = live_sector_daily_return(tickers, live_quotes_all)
            if live_daily is not None:
                daily = live_daily
                if not idx.empty:
                    today_ts = pd.Timestamp(state.now_et.date())
                    if pd.Timestamp(idx.index[-1]).date() == state.now_et.date() and len(idx) >= 2:
                        prior_index_close = float(idx.iloc[-2])
                    else:
                        prior_index_close = float(idx.iloc[-1])
                    latest = prior_index_close * (1.0 + live_daily)
                    idx_view = idx.copy()
                    idx_view.loc[today_ts] = latest
                    idx_view = idx_view.sort_index()
                    sector_asof_dates.append(today_ts)
        elif not state.is_open:
            close_daily, close_date = closed_sector_daily_snapshot(
                tickers, regular_closes, closed_alpaca_snaps
            )
            if close_date is not None:
                sector_asof_dates.append(close_date)
            if close_daily is not None:
                daily = close_daily
                if not idx.empty and close_date is not None:
                    idx_last_date = pd.Timestamp(idx.index[-1]).tz_localize(None)
                    if close_date > idx_last_date:
                        latest = float(idx.iloc[-1]) * (1.0 + close_daily)
                        idx_view = idx.copy()
                        idx_view.loc[close_date] = latest
                        idx_view = idx_view.sort_index()
                    else:
                        latest = float(idx.iloc[-1])

        if not idx_view.empty:
            sector_asof_dates.append(pd.Timestamp(idx_view.index[-1]).tz_localize(None))

        sector_series[sector] = idx_view
        total_cap = sum(caps.get(ticker, 0.0) for ticker in tickers)
        sector_rows.append(
            {
                "板块": sector,
                "指数": latest,
                "当日": daily,
                "YTD": pct_change_period(idx_view, ytd=True),
                "1M": pct_change_period(idx_view, months=1),
                "3M": pct_change_period(idx_view, months=3),
                "6M": pct_change_period(idx_view, months=6),
                "1Y": pct_change_period(idx_view, years=1),
                "3Y": pct_change_period(idx_view, years=3),
                "5Y": pct_change_period(idx_view, years=5),
                "总市值": total_cap,
            }
        )

    if sector_asof_dates:
        sec_asof_str = max(sector_asof_dates).strftime("%Y-%m-%d")
        sec_mode_note = (
            "美股盘中手动实时快照"
            if (state.is_open and live_quotes_all)
            else ("收盘 regular close（已自动取最新交易日）" if not state.is_open else "盘中默认收盘基线（可点上方刷新当前板块）")
        )
        st.caption(f"AI 板块收盘数据截至：**{sec_asof_str}** · 口径：{sec_mode_note}")

    sector_df = pd.DataFrame(sector_rows)
    sector_formatters = {
        "指数": lambda x: fmt_num(x, 1),
        "当日": fmt_pct,
        "YTD": fmt_pct,
        "1M": fmt_pct,
        "3M": fmt_pct,
        "6M": fmt_pct,
        "1Y": fmt_pct,
        "3Y": fmt_pct,
        "5Y": fmt_pct,
        "总市值": lambda x: fmt_compact(x, dollar=True),
    }
    sector_styler = style_numeric_table(
        sector_df,
        formatters=sector_formatters,
        return_cols=["当日", "YTD", "1M", "3M", "6M", "1Y", "3Y", "5Y"],
    )
    st.dataframe(sector_styler, use_container_width=True, hide_index=True, height=570)

    # AI sector heatmap: Bloomberg/Finviz-style treemap (Sector + Individual Stocks or Sector-only).
    heatmap_c1, heatmap_c2, heatmap_c3 = st.columns([1.15, 1.65, 3.2])
    with heatmap_c1:
        heatmap_period = st.selectbox(
            "Heatmap 区间",
            ["当日", "YTD", "1M", "3M", "6M", "1Y", "3Y"],
            index=0,
            key="sector_heatmap_period",
        )
    with heatmap_c2:
        heatmap_level = st.radio(
            "Heatmap 粒度",
            ["板块 + 个股", "仅板块"],
            index=0,
            horizontal=True,
            key="sector_heatmap_level",
        )
    with heatmap_c3:
        st.markdown("**AI Sector & Stock Heatmap**")
        st.caption(
            "方块面积 = 市值；绿色 = 上涨，红色 = 下跌。点击任意板块标题栏可放大查看该板块全部个股，点顶部 AI Universe 返回全景。"
            if heatmap_level == "板块 + 个股"
            else "方块面积 = 板块总市值；绿色 = 上涨，红色 = 下跌，颜色强度随绝对涨跌幅增加。"
        )

    floor_by_period = {
        "当日": 3.0,
        "1M": 10.0,
        "3M": 20.0,
        "6M": 35.0,
        "YTD": 40.0,
        "1Y": 50.0,
        "3Y": 120.0,
    }
    bloomberg_scale = [
        (0.00, "#e31b3d"),
        (0.18, "#b1002d"),
        (0.38, "#650019"),
        (0.49, "#2d2d2d"),
        (0.50, "#242424"),
        (0.51, "#003516"),
        (0.62, "#005b24"),
        (0.82, "#008b34"),
        (1.00, "#00b83f"),
    ]

    def _stock_heatmap_metric(ticker: str, period: str) -> tuple[float | None, float | None]:
        """Compute individual stock return and latest price matching Level 2/3 logic."""
        hist_last, hist_prev, hist_dt = latest_close_with_date(prices, ticker)
        if state.is_open and ticker in live_quotes_all:
            lp, pc, _ = latest_from_td(live_quotes_all.get(ticker))
            lp = lp or hist_last
            pc = pc or prior_close_for_live(prices, ticker) or hist_prev
        elif not state.is_open:
            candidates = []
            alp = closed_alpaca_snaps.get(ticker)
            if isinstance(alp, dict):
                candidates.append(
                    (
                        alp.get("regular_close"),
                        alp.get("regular_prev_close"),
                        alp.get("regular_close_date"),
                        "Alpaca",
                        0,
                    )
                )
            reg_c, reg_p, reg_dt = latest_close_with_date(regular_closes, ticker)
            candidates.append((reg_c, reg_p, reg_dt, "Regular", 1))
            candidates.append((hist_last, hist_prev, hist_dt, "History", 2))
            lp, pc, _, _ = pick_freshest_closed_pair(candidates)
        else:
            lp, pc = hist_last, hist_prev

        if lp is None:
            return None, None
        if period == "当日":
            ret = (float(lp) / float(pc) - 1.0) if pc not in (None, 0) else None
            return ret, float(lp)

        series = prices[ticker].dropna() if ticker in prices.columns else pd.Series(dtype=float)
        if series.empty:
            return None, float(lp)
        period_kwargs = {
            "YTD": {"ytd": True},
            "1M": {"months": 1},
            "3M": {"months": 3},
            "6M": {"months": 6},
            "1Y": {"years": 1},
            "3Y": {"years": 3},
        }.get(period, {})
        return return_since(series, float(lp), **period_kwargs), float(lp)

    if heatmap_level == "板块 + 个股":
        sector_ret_lookup = {
            str(row["板块"]): (float(row[heatmap_period]) * 100.0 if pd.notna(row[heatmap_period]) else None)
            for _, row in sector_df[["板块", heatmap_period]].iterrows()
        }

        stock_nodes: list[dict] = []
        for sector_full, members in SECTORS.items():
            short_sec = pd.Series([sector_full]).str.replace(r"^\d+\.\s*", "", regex=True).iloc[0]
            for ticker, cfg_name in members:
                cap = caps.get(ticker)
                if cap is None or not np.isfinite(float(cap)) or float(cap) <= 0:
                    continue
                ret_dec, px_val = _stock_heatmap_metric(ticker, heatmap_period)
                ret_pct = float(ret_dec) * 100.0 if (ret_dec is not None and np.isfinite(ret_dec)) else None
                stock_nodes.append(
                    {
                        "sector_full": sector_full,
                        "sector_short": short_sec,
                        "ticker": ticker,
                        "name": cfg_name,
                        "cap": float(cap),
                        "ret_pct": ret_pct,
                        "price": px_val,
                    }
                )

        if stock_nodes:
            valid_ret_abs = np.abs([n["ret_pct"] for n in stock_nodes if n["ret_pct"] is not None])
            robust_move = float(np.nanpercentile(valid_ret_abs, 90)) if len(valid_ret_abs) else 0.0
            color_limit = max(floor_by_period.get(heatmap_period, 3.0), robust_move)

            by_sector: dict[str, list[dict]] = {}
            for node in stock_nodes:
                by_sector.setdefault(node["sector_full"], []).append(node)

            # Compute exact bottom-up sums so branchvalues="total" always matches cleanly.
            sector_totals: dict[str, float] = {}
            for sec_full, children in by_sector.items():
                sector_totals[sec_full] = sum(c["cap"] for c in children)
            universe_total = sum(sector_totals.values())

            uni_num = sum(n["cap"] * n["ret_pct"] for n in stock_nodes if n["ret_pct"] is not None)
            uni_den = sum(n["cap"] for n in stock_nodes if n["ret_pct"] is not None)
            uni_ret_pct = (uni_num / uni_den) if uni_den > 0 else None

            ids: list[str] = ["ROOT::AI"]
            labels: list[str] = [
                f"<b>AI Universe</b>  {uni_ret_pct:+.2f}%" if uni_ret_pct is not None else "<b>AI Universe</b>"
            ]
            parents: list[str] = [""]
            values: list[float] = [universe_total]
            colors: list[float] = [0.0]
            texts: list[str] = [""]
            hovertexts: list[str] = [
                f"<b>AI Universe（{len(stock_nodes)}只成分股）</b><br>"
                f"{heatmap_period} 市值加权回报: {f'{uni_ret_pct:+.2f}%' if uni_ret_pct is not None else '—'}<br>"
                f"总市值: {fmt_compact(universe_total, dollar=True)}"
            ]

            for sec_full, children in by_sector.items():
                short_sec = children[0]["sector_short"]
                sec_id = f"SEC::{sec_full}"
                sec_cap = sector_totals[sec_full]
                sec_ret = sector_ret_lookup.get(sec_full)
                if sec_ret is None:
                    s_num = sum(c["cap"] * c["ret_pct"] for c in children if c["ret_pct"] is not None)
                    s_den = sum(c["cap"] for c in children if c["ret_pct"] is not None)
                    sec_ret = (s_num / s_den) if s_den > 0 else None

                sec_label = f"<b>{short_sec}</b>  {sec_ret:+.2f}%" if sec_ret is not None else f"<b>{short_sec}</b>"
                ids.append(sec_id)
                labels.append(sec_label)
                parents.append("ROOT::AI")
                values.append(sec_cap)
                # Dark neutral frame for sector headers (Finviz-style) so individual stock colors pop.
                colors.append(0.0)
                texts.append("")
                hovertexts.append(
                    f"<b>{short_sec}</b><br>"
                    f"板块 {heatmap_period} 回报: {f'{sec_ret:+.2f}%' if sec_ret is not None else '—'}<br>"
                    f"板块总市值: {fmt_compact(sec_cap, dollar=True)}<br>"
                    f"成分股数: {len(children)}（点击放大该板块）"
                )

                for c in children:
                    ret_pct = c["ret_pct"]
                    clipped_color = float(np.clip(ret_pct, -color_limit, color_limit)) if ret_pct is not None else 0.0
                    ret_str = f"{ret_pct:+.2f}%" if ret_pct is not None else "—"
                    px_str = fmt_price(c["price"])
                    ids.append(f"STK::{c['ticker']}")
                    labels.append(f"<b>{c['ticker']}</b>")
                    parents.append(sec_id)
                    values.append(c["cap"])
                    colors.append(clipped_color)
                    texts.append(ret_str)
                    hovertexts.append(
                        f"<b>{c['ticker']} — {c['name']}</b><br>"
                        f"板块: {short_sec}<br>"
                        f"价格: {px_str}<br>"
                        f"{heatmap_period} 涨跌: {ret_str}<br>"
                        f"市值: {fmt_compact(c['cap'], dollar=True)}"
                    )

            heatmap_fig = go.Figure(
                go.Treemap(
                    ids=ids,
                    labels=labels,
                    parents=parents,
                    values=values,
                    branchvalues="total",
                    text=texts,
                    textinfo="label+text",
                    textposition="middle center",
                    hovertext=hovertexts,
                    hovertemplate="%{hovertext}<extra></extra>",
                    marker=dict(
                        colors=colors,
                        colorscale=bloomberg_scale,
                        cmin=-color_limit,
                        cmax=color_limit,
                        cmid=0,
                        showscale=False,
                        line=dict(color="#111111", width=1.6),
                        pad=dict(t=24, l=3, r=3, b=3),
                    ),
                    root_color="#111111",
                    pathbar=dict(visible=True, thickness=24),
                    tiling=dict(packing="squarify", pad=2),
                    textfont=dict(color="white", size=14),
                )
            )
            heatmap_fig.update_layout(
                height=660,
                margin=dict(l=4, r=4, t=28, b=4),
                paper_bgcolor="#111111",
                plot_bgcolor="#111111",
                font=dict(color="white"),
                uniformtext=dict(minsize=9, mode="hide"),
            )
            st.plotly_chart(heatmap_fig, use_container_width=True, config={"displaylogo": False})
    else:
        heatmap_df = sector_df[["板块", "总市值", heatmap_period]].copy()
        heatmap_df = heatmap_df.dropna(subset=["总市值", heatmap_period])
        if not heatmap_df.empty:
            heatmap_df["ReturnPct"] = heatmap_df[heatmap_period] * 100.0
            heatmap_df["Label"] = heatmap_df["板块"].str.replace(r"^\d+\.\s*", "", regex=True)

            abs_moves = np.abs(pd.to_numeric(heatmap_df["ReturnPct"], errors="coerce").dropna().to_numpy())
            robust_move = float(np.nanpercentile(abs_moves, 90)) if len(abs_moves) else 0.0
            color_limit = max(floor_by_period.get(heatmap_period, 3.0), robust_move)
            heatmap_df["ColorPct"] = heatmap_df["ReturnPct"].clip(-color_limit, color_limit)

            heatmap_fig = px.treemap(
                heatmap_df,
                path=["Label"],
                values="总市值",
                color="ColorPct",
                color_continuous_scale=bloomberg_scale,
                range_color=(-color_limit, color_limit),
                color_continuous_midpoint=0,
                custom_data=["ReturnPct", "总市值"],
            )
            heatmap_fig.update_traces(
                texttemplate="<b>%{label}</b><br>%{customdata[0]:+.2f}%",
                textposition="middle center",
                textfont=dict(color="white", size=16),
                marker=dict(line=dict(color="#111111", width=2)),
                tiling=dict(pad=2),
                hovertemplate="%{label}<br>Return: %{customdata[0]:+.2f}%<br>Market Cap: $%{customdata[1]:.3s}<extra></extra>",
            )
            heatmap_fig.update_layout(
                height=470,
                margin=dict(l=4, r=4, t=4, b=4),
                paper_bgcolor="#111111",
                plot_bgcolor="#111111",
                font=dict(color="white"),
                coloraxis_showscale=False,
            )
            st.plotly_chart(heatmap_fig, use_container_width=True, config={"displaylogo": False})

    if heatmap_period == "当日":
        st.caption(
            "当日口径：美股盘中按需走 Alpaca / Finnhub / Twelve Data；美股收盘后按最新交易日选取同源 "
            "regular-session close / previous close，不使用盘后价格。"
        )
    else:
        st.caption(
            f"{heatmap_period} 口径：板块标题栏为板块市值加权研究指数回报，个股方块为该股票自身历史回报；"
            "颜色范围采用对称稳健尺度，悬停与标签数值不截断。"
        )


    # -----------------------------------------------------------------------------
    # 三级：板块详情
    # -----------------------------------------------------------------------------
    st.subheader("三级：板块详情")
    selected_sector = st.selectbox(
        "选择板块",
        list(SECTORS.keys()),
        index=0,
        key="sector_selector",
    )
    selected_members = SECTORS[selected_sector]
    selected_tickers = [ticker for ticker, _ in selected_members]

    idx = sector_series[selected_sector]
    market_events = get_market_events(include_auto=True, high_only=True)
    event_meta = auto_event_metadata()
    event_toggle_col, event_note_col = st.columns([1.45, 4.55])
    with event_toggle_col:
        show_market_events = st.toggle(
            "显示重要事件 / 区间",
            value=True,
            key="sector_event_overlay_toggle",
            help="一次性显示或隐藏人工确认与自动识别的宏观、政策、AI及市场重大事件。",
        )
    with event_note_col:
        auto_updated = event_meta.get("updated_at") or "尚未自动更新"
        st.caption(
            "浅色背景 = 重要时间区间；虚线 = 单日重要事件；关闭开关可统一隐藏全部标注。"
            f" 自动事件库：{event_meta.get('event_count', 0)}条，最近更新 {auto_updated}。"
        )

    if not idx.empty:
        chart_df = idx.rename("Index").reset_index()
        chart_df.columns = ["Date", "Index"]
        fig = px.line(
            chart_df,
            x="Date",
            y="Index",
            title=(
                f"{selected_sector} — 市值加权研究指数 "
                f"（{INDEX_BASE_DATE.strftime('%Y-%m-%d')} = {INDEX_BASE_VALUE:.0f}）"
            ),
        )
        fig.update_traces(line=dict(width=2.2), hovertemplate="%{x|%Y-%m-%d}<br>Index: %{y:,.1f}<extra></extra>")

        if show_market_events:
            chart_start = pd.Timestamp(chart_df["Date"].min()).tz_localize(None)
            chart_end = pd.Timestamp(chart_df["Date"].max()).tz_localize(None)
            point_events = []

            for event in market_events:
                if event.get("kind") == "range":
                    start = pd.Timestamp(event["start"])
                    end = pd.Timestamp(event["end"]) if event.get("end") else chart_end
                    if end < chart_start or start > chart_end:
                        continue
                    clipped_start = max(start, chart_start)
                    clipped_end = min(end, chart_end)
                    fig.add_vrect(
                        x0=clipped_start,
                        x1=clipped_end,
                        fillcolor=event.get("color", "rgba(107,114,128,0.08)"),
                        line_width=1,
                        line_color=event.get("line_color", "rgba(107,114,128,0.25)"),
                        layer="below",
                    )
                    mid = clipped_start + (clipped_end - clipped_start) / 2
                    fig.add_annotation(
                        x=mid, y=0.98, xref="x", yref="paper",
                        text=event["label"], showarrow=False,
                        font=dict(size=10, color="rgba(75,85,99,0.88)"),
                        bgcolor="rgba(255,255,255,0.58)",
                        borderpad=2,
                    )
                else:
                    event_date = pd.Timestamp(event["date"])
                    if event_date < chart_start or event_date > chart_end:
                        continue
                    fig.add_vline(
                        x=event_date,
                        line_width=1.2,
                        line_dash="dot",
                        line_color=event.get("color", "rgba(75,85,99,0.42)"),
                        layer="below",
                    )
                    point_events.append(event)

            # Alternate label heights so nearby point events do not overlap.
            for n, event in enumerate(point_events):
                fig.add_annotation(
                    x=pd.Timestamp(event["date"]),
                    y=1.025 + (n % 2) * 0.065,
                    xref="x", yref="paper",
                    text=event["label"],
                    showarrow=False,
                    xanchor="center",
                    font=dict(size=10, color="rgba(55,65,81,0.92)"),
                    bgcolor="rgba(255,255,255,0.76)",
                    bordercolor="rgba(156,163,175,0.20)",
                    borderwidth=1,
                    borderpad=2,
                )

        fig.update_layout(
            height=410,
            margin=dict(l=10, r=10, t=82 if show_market_events else 52, b=10),
            showlegend=False,
            yaxis_title="Index",
            xaxis_title="Date",
            hovermode="x unified",
        )
        st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})

        if show_market_events:
            with st.expander("重要事件标注说明"):
                event_rows = []
                for event in market_events:
                    if event.get("kind") == "range":
                        when = f"{event['start']} → {event['end'] or '至今'}"
                    else:
                        when = event["date"]
                    event_rows.append({
                        "时间": when,
                        "类别": event.get("category", ""),
                        "事件": event["label"],
                        "重要性": event.get("importance", "High"),
                        "模式": "自动" if event.get("auto_generated") else "人工确认",
                        "来源": event.get("source", ""),
                    })
                st.dataframe(pd.DataFrame(event_rows), use_container_width=True, hide_index=True)
                if event_meta.get("scheduled_count"):
                    st.caption(
                        f"自动事件引擎另外跟踪 {event_meta.get('scheduled_count')} 个未来FOMC/CPI日程；"
                        "为避免历史图过密，日程本身不直接画入指数图，只有实际形成高重要性市场事件后才进入标注。"
                    )

    volumes = download_volume_history(tuple(selected_tickers), period="6mo")
    fundamentals = fundamentals_for(tuple(selected_tickers))
    yahoo_q = yahoo_latest(tuple(selected_tickers))
    sector_finnhub_q = finnhub_quotes(tuple(selected_tickers)) if (not state.is_open and finnhub_ok) else {}
    sector_cap = sum(caps.get(ticker, 0.0) for ticker in selected_tickers if caps.get(ticker, 0.0) > 0)

    rows: list[dict] = []
    sector_stock_dates: list[pd.Timestamp] = []
    for ticker, configured_name in selected_members:
        hist_last, hist_prev, hist_dt = latest_close_with_date(prices, ticker)
        hist_live_prior = prior_close_for_live(prices, ticker)
        reg_last, reg_prev, reg_dt = (
            latest_close_with_date(regular_closes, ticker)
            if not regular_closes.empty
            else (None, None, None)
        )
        yq = yahoo_q.get(ticker, {})
        alp = closed_alpaca_snaps.get(ticker, {}) if not state.is_open else {}
        fh = sector_finnhub_q.get(ticker, {}) if not state.is_open else {}
        td = live_quotes_all.get(ticker, {}) if state.is_open else {}

        vol_series = (
            pd.to_numeric(volumes[ticker], errors="coerce").dropna()
            if (volumes is not None and not volumes.empty and ticker in volumes.columns)
            else pd.Series(dtype=float)
        )
        fallback_vol = float(vol_series.iloc[-1]) if not vol_series.empty else None
        asof_dt: pd.Timestamp | None = None

        if state.is_open and td:
            latest_price, prev_close, volume = latest_from_td(td)
            latest_price = latest_price or yq.get("price") or hist_last
            prev_close = prev_close or yq.get("previous_close") or hist_live_prior or hist_prev
            volume = volume if volume is not None else (yq.get("volume") if yq.get("volume") is not None else fallback_vol)
            asof_dt = pd.Timestamp(state.now_et.date())
            source = td.get("source") or "Live"
        elif state.is_open:
            latest_price = yq.get("price") or hist_last
            prev_close = yq.get("previous_close") or hist_live_prior or hist_prev
            volume = yq.get("volume") if yq.get("volume") is not None else fallback_vol
            asof_dt = yq.get("regular_close_date") or hist_dt
            source = "Yahoo"
        else:
            candidates = []
            if alp:
                candidates.append(
                    (
                        alp.get("regular_close"),
                        alp.get("regular_prev_close"),
                        alp.get("regular_close_date"),
                        "Close · Alpaca",
                        0,
                    )
                )
            if fh:
                candidates.append(
                    (
                        fh.get("regular_close"),
                        fh.get("regular_prev_close"),
                        fh.get("regular_close_date"),
                        "Close · Finnhub",
                        1,
                    )
                )
            candidates.append((reg_last, reg_prev, reg_dt, "Close · EOD", 2))
            if yq:
                candidates.append(
                    (
                        yq.get("regular_close"),
                        yq.get("regular_prev_close"),
                        yq.get("regular_close_date"),
                        "Close · Yahoo",
                        3,
                    )
                )
            candidates.append((hist_last, hist_prev, hist_dt, "Close · Hist", 4))

            latest_price, prev_close, asof_dt, source = pick_freshest_closed_pair(candidates)
            volume = (
                alp.get("volume")
                if (alp and alp.get("volume") is not None and source == "Close · Alpaca")
                else (yq.get("volume") if yq.get("volume") is not None else fallback_vol)
            )

        if asof_dt is not None:
            sector_stock_dates.append(pd.Timestamp(asof_dt).tz_localize(None))

        daily_ret = (float(latest_price) / float(prev_close) - 1.0) if latest_price is not None and prev_close not in (None, 0) else None
        avg_vol = avg_3m_volume(volumes, ticker)
        vol_ratio = float(volume) / float(avg_vol) if volume is not None and avg_vol not in (None, 0) else None
        price_series = prices[ticker].dropna() if ticker in prices.columns else pd.Series(dtype=float)
        frec = fundamentals.get(ticker, {})
        tpe = frec.get("trailingPE")
        fp = frec.get("forwardPE")
        tps = frec.get("trailingPS")
        fps = frec.get("forwardPS")
        name = frec.get("longName") or configured_name
        cap = caps.get(ticker)
        weight = float(cap) / float(sector_cap) if cap and sector_cap else None

        rows.append(
            {
                "Ticker": ticker,
                "Name": name,
                "Price": latest_price,
                "Daily Return": daily_ret,
                "Volume": volume,
                "Vol / 3M Avg": vol_ratio,
                "P/E (TTM)": tpe,
                "Forward P/E": fp,
                "P/S (TTM)": tps,
                "Forward P/S": fps,
                "YTD Return": return_since(price_series, latest_price, ytd=True) if latest_price else None,
                "1M Return": return_since(price_series, latest_price, months=1) if latest_price else None,
                "3M Return": return_since(price_series, latest_price, months=3) if latest_price else None,
                "6M Return": return_since(price_series, latest_price, months=6) if latest_price else None,
                "1Y Return": return_since(price_series, latest_price, years=1) if latest_price else None,
                "3Y Return": return_since(price_series, latest_price, years=3) if latest_price else None,
                "5Y Return": return_since(price_series, latest_price, years=5) if latest_price else None,
                "Market Cap": cap,
                "Index Weight": weight,
                "As-Of": pd.Timestamp(asof_dt).strftime("%Y-%m-%d") if asof_dt is not None else "—",
                "Source": source,
            }
        )

    stock_df = pd.DataFrame(rows)
    preferred_order = [
        "Ticker", "Name", "Price", "Daily Return", "Volume", "Vol / 3M Avg",
        "P/E (TTM)", "Forward P/E", "P/S (TTM)", "Forward P/S",
        "YTD Return", "1M Return", "3M Return", "6M Return", "1Y Return", "3Y Return", "5Y Return",
        "Market Cap", "Index Weight", "As-Of", "Source",
    ]
    stock_df = stock_df[preferred_order]

    # Sector breadth: price participation and equal-weight vs cap-weight daily move.
    valid_daily = pd.to_numeric(stock_df["Daily Return"], errors="coerce").dropna()
    advancers = int((valid_daily > 0).sum())
    decliners = int((valid_daily < 0).sum())
    unchanged = int((valid_daily == 0).sum())
    equal_weight_daily = float(valid_daily.mean()) if not valid_daily.empty else None
    sector_match = sector_df.loc[sector_df["板块"] == selected_sector, "当日"]
    cap_weight_daily = float(sector_match.iloc[0]) if not sector_match.empty and pd.notna(sector_match.iloc[0]) else None

    latest_price_map = {
        str(row["Ticker"]): row["Price"]
        for _, row in stock_df[["Ticker", "Price"]].iterrows()
    }

    def pct_above_ma(window: int) -> float | None:
        flags = []
        for ticker in selected_tickers:
            if ticker not in prices.columns:
                continue
            series = pd.to_numeric(prices[ticker], errors="coerce").dropna()
            if len(series) < window:
                continue
            ma = float(series.tail(window).mean())
            px_now = latest_price_map.get(ticker)
            try:
                px_now = float(px_now)
            except Exception:
                px_now = float(series.iloc[-1]) if not series.empty else None
            if px_now is not None and np.isfinite(px_now) and ma > 0:
                flags.append(px_now > ma)
        return float(np.mean(flags)) if flags else None

    st.markdown("**板块 Breadth**")
    b1, b2, b3, b4, b5, b6 = st.columns(6)
    b1.metric("上涨 / 下跌", f"{advancers} / {decliners}" + (f" / {unchanged}" if unchanged else ""))
    b2.metric("等权当日", fmt_pct(equal_weight_daily))
    b3.metric("市值加权当日", fmt_pct(cap_weight_daily))
    b4.metric("Above MA20", fmt_pct(pct_above_ma(20)))
    b5.metric("Above MA50", fmt_pct(pct_above_ma(50)))
    b6.metric("Above MA200", fmt_pct(pct_above_ma(200)))
    sector_asof_note = (
        f"成分股最新价格日期：**{max(sector_stock_dates).strftime('%Y-%m-%d')}** · "
        if sector_stock_dates
        else ""
    )
    st.caption(
        f"{sector_asof_note}Above MA 指当前价格高于对应日均线的成分股占比；等权与市值加权差异可用于判断涨跌是否集中在少数大市值龙头。"
    )

    stock_formatters = {
        "Price": fmt_price,
        "Daily Return": fmt_pct,
        "Volume": lambda x: fmt_compact(x, dollar=False),
        "Vol / 3M Avg": fmt_ratio,
        "P/E (TTM)": fmt_pe,
        "Forward P/E": fmt_pe,
        "P/S (TTM)": fmt_pe,
        "Forward P/S": fmt_pe,
        "YTD Return": fmt_pct,
        "1M Return": fmt_pct,
        "3M Return": fmt_pct,
        "6M Return": fmt_pct,
        "1Y Return": fmt_pct,
        "3Y Return": fmt_pct,
        "5Y Return": fmt_pct,
        "Market Cap": lambda x: fmt_compact(x, dollar=True),
        "Index Weight": fmt_pct,
    }
    stock_styler = style_numeric_table(
        stock_df,
        formatters=stock_formatters,
        return_cols=["Daily Return", "YTD Return", "1M Return", "3M Return", "6M Return", "1Y Return", "3Y Return", "5Y Return"],
        volume_col="Vol / 3M Avg",
    )
    st.dataframe(stock_styler, use_container_width=True, hide_index=True, height=330)


    # -----------------------------------------------------------------------------
    # Level 4 single-stock analytics
    # -----------------------------------------------------------------------------
    st.subheader("四级：个股指标图")

    # Every stock in the 15-sector universe appears once in this selector.
    stock_to_sector: dict[str, str] = {}
    stock_to_name: dict[str, str] = {}
    for sector_name, members in SECTORS.items():
        for ticker, name in members:
            stock_to_sector[ticker] = sector_name
            stock_to_name[ticker] = name

    stock_options = list(stock_to_sector.keys())
    option_labels = {ticker: f"{ticker} — {stock_to_name[ticker]}" for ticker in stock_options}

    # Auto-sync the Level 4 stock selector when the user switches Level 3's sector
    # so the charts immediately reflect a member of the newly chosen sector.
    preferred_ticker = selected_tickers[0] if (selected_tickers and selected_tickers[0] in stock_options) else stock_options[0]
    if st.session_state.get("_last_selected_sector") != selected_sector:
        st.session_state["_last_selected_sector"] = selected_sector
        st.session_state["level3_ticker"] = preferred_ticker
    elif st.session_state.get("level3_ticker") not in stock_options:
        st.session_state["level3_ticker"] = preferred_ticker

    sel_col, refresh_stock_col = st.columns([4.4, 1.4])
    with sel_col:
        level3_ticker = st.selectbox(
            "选择个股",
            stock_options,
            format_func=lambda x: option_labels[x],
            key="level3_ticker",
        )
    with refresh_stock_col:
        st.markdown("<div style='height:1.72rem;'></div>", unsafe_allow_html=True)
        if st.button(
            "刷新当前个股数据",
            use_container_width=True,
            key="refresh_single_stock_btn",
            help="清空四级个股 K 线、估值、EPS、事件与现金流缓存并重新拉取最新数据。",
        ):
            clear_single_stock_caches()
            st.rerun()

    sector_name = stock_to_sector[level3_ticker]
    st.caption(f"所属板块：**{sector_name}**")

    TIME_RANGES = ["YTD", "1M", "3M", "6M", "1Y", "3Y", "5Y", "MAX"]
    rng_col, mean_col, earn_col = st.columns([3.4, 1.35, 1.35])
    with rng_col:
        selected_range = st.radio(
            "时间范围",
            TIME_RANGES,
            index=4,
            horizontal=True,
            key="level3_range",
        )
    with mean_col:
        st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
        show_5y_mean = st.checkbox("5年历史均值虚线", value=True, key="level4_show_5y_mean")
    with earn_col:
        st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
        show_earnings_vlines = st.checkbox("历史财报日竖虚线", value=True, key="level4_show_earnings_vlines")




    def style_level3_chart(
        fig: go.Figure,
        *,
        height: int,
        yaxis_title: str,
        showlegend: bool = False,
        legend_y: float = 1.055,
    ) -> go.Figure:
        """Apply one consistent visual system to every Level-3 chart."""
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


    def level3_heading(number: int, text: str) -> None:
        st.markdown(
            f'<div class="level3-chart-title">{number}. {text}</div>',
            unsafe_allow_html=True,
        )


    def level3_divider() -> None:
        st.markdown('<div class="level3-divider"></div>', unsafe_allow_html=True)


    def range_start(last_date: pd.Timestamp, label: str) -> pd.Timestamp | None:
        last_date = pd.Timestamp(last_date).tz_localize(None)
        if label == "YTD":
            return pd.Timestamp(year=last_date.year, month=1, day=1)
        if label == "1M":
            return last_date - pd.DateOffset(months=1)
        if label == "3M":
            return last_date - pd.DateOffset(months=3)
        if label == "6M":
            return last_date - pd.DateOffset(months=6)
        if label == "1Y":
            return last_date - pd.DateOffset(years=1)
        if label == "3Y":
            return last_date - pd.DateOffset(years=3)
        if label == "5Y":
            return last_date - pd.DateOffset(years=5)
        return None


    def clip_to_range(df: pd.DataFrame | pd.Series, label: str):
        if df is None or len(df) == 0:
            return df
        last_date = pd.Timestamp(df.index.max()).tz_localize(None)
        start = range_start(last_date, label)
        if start is None:
            return df
        return df.loc[df.index >= start]


    def five_year_mean(series: pd.Series, *, positive_only: bool = False) -> float | None:
        """Compute trailing 5-year mean on the FULL unclipped series."""
        if series is None or series.empty:
            return None
        s = pd.to_numeric(series, errors="coerce").dropna()
        if positive_only:
            s = s[s > 0]
        if s.empty:
            return None
        if isinstance(s.index, pd.DatetimeIndex):
            last_dt = pd.Timestamp(s.index.max()).tz_localize(None)
            s5 = s.loc[s.index >= (last_dt - pd.DateOffset(years=5))]
            if not s5.empty:
                s = s5
        else:
            # Categorical fiscal-year index (e.g. FY2021..FY2025 + TTM): take trailing 5 annual/recent points.
            s = s.tail(5)
        val = float(s.mean())
        return val if np.isfinite(val) else None


    def add_5y_mean_hline(
        fig: go.Figure,
        mean_val: float | None,
        *,
        label: str,
        color: str = "rgba(148, 163, 184, 0.85)",
        position: str = "top right",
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
        # Re-center slightly if nudging pushed the top label far past the range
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


    def add_earnings_vlines(
        fig: go.Figure,
        earnings_df: pd.DataFrame | None,
        x_index: pd.Index,
        *,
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
                    marker=dict(symbol="diamond", size=6, color="#3b82f6", line=dict(color="#ffffff", width=0.7)),
                    text=marker_tips,
                    hovertemplate="%{text}<extra></extra>",
                    showlegend=False,
                )
            )


    with st.spinner(f"加载 {level3_ticker} 图表数据…"):
        ohlcv = stock_ohlcv(level3_ticker)
        valuations = valuation_history(level3_ticker)
        eps_df = eps_history(level3_ticker)
        eps_revision_df = eps_revision_trend(level3_ticker)
        eps_ctx = eps_consensus_context(level3_ticker)
        event_snapshot = company_event_snapshot(level3_ticker)
        cashflow_df = cashflow_leverage_history(level3_ticker)

    if ohlcv.empty:
        st.warning(f"{level3_ticker} 暂时没有可用的历史 OHLCV 数据。")
    else:
        ohlcv_last_dt = pd.Timestamp(ohlcv.index.max()).strftime("%Y-%m-%d")
        st.caption(f"{level3_ticker} 日线 K 线数据截至：**{ohlcv_last_dt}**（若需立即拉取最新财报/估值，可点上方「刷新当前个股数据」）。")
        render_synchronized_stock_technicals(
            ticker=level3_ticker,
            company_name=stock_to_name.get(level3_ticker, level3_ticker),
            ohlcv=ohlcv,
            selected_range=selected_range,
            clip_fn=clip_to_range,
            market_events=market_events,
            eps_df=eps_df,
            show_earnings_lines=show_earnings_vlines,
        )
        level3_divider()

    # 2. Relative performance: stock, S&P 500, Nasdaq 100 and its AI sector in one chart.
    level3_heading(2, f"{level3_ticker} 相对表现")
    stock_rel = prices[level3_ticker].dropna().rename(level3_ticker) if level3_ticker in prices.columns else pd.Series(dtype=float)
    spx_rel = benchmark_prices["^GSPC"].dropna().rename("S&P 500") if "^GSPC" in benchmark_prices.columns else pd.Series(dtype=float)
    ndx_rel = benchmark_prices["^NDX"].dropna().rename("Nasdaq 100") if "^NDX" in benchmark_prices.columns else pd.Series(dtype=float)
    sector_rel = sector_series.get(sector_name, pd.Series(dtype=float)).dropna().rename("所属AI板块")

    rel_parts = [x for x in [stock_rel, spx_rel, ndx_rel, sector_rel] if x is not None and not x.empty]
    if len(rel_parts) >= 2:
        rel_df = pd.concat(rel_parts, axis=1).sort_index()
        rel_df.index = pd.to_datetime(rel_df.index).tz_localize(None).normalize()
        rel_df = rel_df[~rel_df.index.duplicated(keep="last")]
        last_date = rel_df.index.max()
        rel_start = range_start(last_date, selected_range)
        if rel_start is not None:
            rel_df = rel_df.loc[rel_df.index >= rel_start]
        # Only compare from the first date where every requested series exists.
        rel_df = rel_df.ffill().dropna(how="any")
        if not rel_df.empty:
            base_vals = rel_df.iloc[0].replace(0, np.nan)
            rel_norm = rel_df.div(base_vals).mul(100.0).dropna(how="all")
            rel_colors = {
                level3_ticker: "#3b82f6",
                "所属AI板块": "#a855f7",
                "Nasdaq 100": "#10b981",
                "S&P 500": "#f59e0b",
            }
            rel_fig = go.Figure()
            right_rel_items: list[tuple[float, str, str]] = []
            for col in rel_norm.columns:
                c = rel_colors.get(col, "#94a3b8")
                width = 2.6 if col == level3_ticker else 1.8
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
            add_earnings_vlines(rel_fig, eps_df, rel_norm.index, y_top=y_max_rel)
            _add_right_end_labels(rel_fig, right_rel_items, y_min_rel, y_max_rel)
            style_level3_chart(rel_fig, height=340, yaxis_title="Normalized = 100", showlegend=True)
            rel_fig.update_layout(margin=dict(l=18, r=84, t=48, b=38))
            rel_breaks = _daily_rangebreaks(rel_norm.index)
            if rel_breaks:
                rel_fig.update_xaxes(rangebreaks=rel_breaks)
            st.plotly_chart(rel_fig, use_container_width=True, config={"displaylogo": False})
            st.caption("所有序列在所选期间首个共同交易日归一化为 100（已隐藏非交易日）；右侧同色数字为相对基准点位的累计涨跌幅，蓝色竖虚线为历史财报发布日。")
        else:
            st.caption("所选区间没有足够的共同历史数据用于相对表现比较。")
    else:
        st.caption("暂时没有足够的基准历史数据用于相对表现比较。")
    level3_divider()

    # 3 & 4. Multi-year valuation history: Trailing & Forward P/E, Trailing & Forward P/S
    # with non-trading days removed, color-matched right-side endpoint values, 5Y mean lines, and earnings vlines.
    visible_val = clip_to_range(valuations, selected_range) if not valuations.empty else valuations
    single_fund = fundamentals_for((level3_ticker,)).get(level3_ticker, {})

    level3_heading(3, f"{level3_ticker} P/E & Forward P/E")
    tpe_full = valuations["Trailing P/E"].dropna() if ("Trailing P/E" in valuations.columns) else pd.Series(dtype=float)
    fpe_full = valuations["Forward P/E"].dropna() if ("Forward P/E" in valuations.columns) else pd.Series(dtype=float)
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
            add_5y_mean_hline(pe_fig, pe_5y, label=f"5Y 均值 (TTM P/E): {pe_5y:.1f}x", color="rgba(148, 163, 184, 0.90)", position="top left")
            y_vals_pe.append(pe_5y)
        if fpe_5y is not None:
            add_5y_mean_hline(pe_fig, fpe_5y, label=f"5Y 均值 (Fwd P/E): {fpe_5y:.1f}x", color="rgba(245, 158, 11, 0.80)", position="bottom left")
            y_vals_pe.append(fpe_5y)

        y_min_pe = min(y_vals_pe) if y_vals_pe else 0.0
        y_max_pe = max(y_vals_pe) if y_vals_pe else 1.0
        add_earnings_vlines(pe_fig, eps_df, x_idx_pe, y_top=y_max_pe)
        _add_right_end_labels(pe_fig, right_pe_items, y_min_pe, y_max_pe)
        style_level3_chart(pe_fig, height=320, yaxis_title="P/E (x)", showlegend=True)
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
            f"{level3_ticker}：暂无可用的 P/E 历史序列"
            + (f"（当前 Forward P/E: {fmt_pe(cur_fpe)}）" if cur_fpe else "。")
        )
    level3_divider()

    level3_heading(4, f"{level3_ticker} P/S & Forward P/S")
    tps_full = valuations["Trailing P/S"].dropna() if ("Trailing P/S" in valuations.columns) else pd.Series(dtype=float)
    fps_full = valuations["Forward P/S"].dropna() if ("Forward P/S" in valuations.columns) else pd.Series(dtype=float)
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
            add_5y_mean_hline(ps_fig, ps_5y, label=f"5Y 均值 (TTM P/S): {ps_5y:.1f}x", color="rgba(148, 163, 184, 0.90)", position="top left")
            y_vals_ps.append(ps_5y)

        y_min_ps = min(y_vals_ps) if y_vals_ps else 0.0
        y_max_ps = max(y_vals_ps) if y_vals_ps else 1.0
        add_earnings_vlines(ps_fig, eps_df, x_idx_ps, y_top=y_max_ps)
        _add_right_end_labels(ps_fig, right_ps_items, y_min_ps, y_max_ps)
        style_level3_chart(ps_fig, height=320, yaxis_title="P/S (x)", showlegend=True)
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
            f"{level3_ticker}：暂无可用的 P/S 历史序列"
            + (f"（当前 Forward P/S: {fmt_pe(cur_fps)}）" if cur_fps else "。")
        )
    level3_divider()

    # 5. EPS: Reported Quarterly & TTM with YoY/QoQ growth labels, 5Y Annual YoY growth, and clean single-number hover.
    level3_heading(5, f"{level3_ticker} EPS — Reported Quarterly / TTM")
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

        # 5-Year Annual YoY growth average on TTM EPS (over trailing 5 years of full history)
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
                    q_texts.append(f"{v:.2f}" if compact_mode else f"{v:.2f}<br>({yoy_s}, {qoq_s})")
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
                    textfont=dict(color="#60a5fa", size=9.5),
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
                        ttm_texts.append(f"{v:.2f} ({yoy_s})" if compact_mode else f"{v:.2f} ({yoy_s}, {qoq_s})")
                    else:
                        ttm_texts.append("")
                eps_fig.add_trace(
                    go.Scatter(
                        x=visible_eps.index,
                        y=visible_eps["TTM EPS"],
                        mode="lines+markers+text",
                        text=ttm_texts,
                        textposition="top center",
                        textfont=dict(color="#fbbf24", size=10),
                        line=dict(color="#f59e0b", width=2.3),
                        marker=dict(color="#f59e0b", size=6),
                        name=ttm_name,
                        customdata=ttm_custom,
                        hovertemplate="<b>$%{y:.2f}</b> (YoY %{customdata[0]}, QoQ %{customdata[1]})<extra>TTM EPS</extra>",
                    )
                )
            eps_fig.add_hline(y=0, line_width=1, line_dash="dot", line_color="rgba(148,163,184,0.45)")
            style_level3_chart(eps_fig, height=350, yaxis_title="EPS ($)", showlegend=True)
            eps_fig.update_layout(margin=dict(l=18, r=18, t=58, b=38))
            st.plotly_chart(eps_fig, use_container_width=True, config={"displaylogo": False})
            yoy_note = f" · 近5年 TTM EPS 年均 YoY 增长：**{_fmt_growth_tag(eps_5y_annual_yoy)}**" if eps_5y_annual_yoy is not None else ""
            st.caption(f"括号内为 (YoY 同比, QoQ 环比) 增长率{yoy_note}。数据来源：Yahoo + 离线沉淀 reported quarterly EPS。")
        else:
            st.caption(f"{level3_ticker}：所选时间范围内暂无可用的 EPS 历史数据。")
    else:
        st.caption(f"{level3_ticker}：所选时间范围内暂无可用的 EPS 历史数据。")

    level3_divider()
    level3_heading(6, f"{level3_ticker} EPS Consensus Revision")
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
        # Avoid label crowding if many daily snapshots have accumulated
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
                    point_texts.append(f"{v:.2f} ({g_str})" if g is not None else f"{v:.2f}")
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
                    line=dict(color=line_col, width=2.2),
                    marker=dict(color=line_col, size=6.5),
                    name=col,
                    customdata=yoy_tags,
                    hovertemplate="<b>$%{y:.2f}</b> (YoY %{customdata})<extra>" + col + "</extra>",
                )
            )
        style_level3_chart(rev_fig, height=330, yaxis_title="Consensus EPS ($)", showlegend=True)
        rev_fig.update_layout(margin=dict(l=18, r=24, t=54, b=38))
        st.plotly_chart(rev_fig, use_container_width=True, config={"displaylogo": False})

        extra_bits: list[str] = [
            f"括号内为 YoY 增长率（FY1 对比 FY0 实际 ${fy0_base:.2f}；FY2 对比同日 FY1）"
            if fy0_base is not None
            else "括号内为 YoY 增长率（FY2 对比同日 FY1）"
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
        extra_bits.append("已开启盘后 Action 每日沉淀 `ai_eps_revision_snapshots.csv`，历史快照会逐日自动累积")
        st.caption(" · ".join(extra_bits) + "。")
    else:
        st.caption(f"{level3_ticker}：暂未获取到可用的分析师 EPS revision 数据。")

    level3_divider()
    level3_heading(7, f"{level3_ticker} 近期活动 / 下一阶段重要事件")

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
        st.markdown("**下一阶段重要事件**")
        upcoming_items = event_snapshot.get("upcoming", []) if event_snapshot else []
        if upcoming_items:
            for item in upcoming_items[:6]:
                date_txt = item.get("date") or "待定"
                title = item.get("title") or "重要事件"
                detail = item.get("detail")
                url = item.get("url")
                if url:
                    line = f"- **{date_txt}** — [{title}]({url})"
                else:
                    line = f"- **{date_txt}** — {title}"
                if detail:
                    line += f"  \n  <span class='small-note'>{detail}</span>"
                st.markdown(line, unsafe_allow_html=True)
        else:
            st.caption("暂未获取到已公布的下一阶段重要事件。")

    st.caption("事件模块优先展示 Yahoo Finance 可获取的公司活动/新闻与公司日历；未公开或数据源未覆盖的活动不会推断补齐。")

    level3_divider()
    st.markdown("### 财务现金流与杠杆")
    st.caption(
        "最近5个财年 + 最新TTM（若四个季度数据齐全）。重点观察现金创造、AI/基础设施再投资强度，以及资产负债表杠杆变化。"
    )

    if cashflow_df is None or cashflow_df.empty:
        st.caption(f"{level3_ticker}：暂未获取到足够的现金流 / 资产负债表历史数据。")
    else:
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

        def _series_yoy_list(s: pd.Series, *, require_positive_base: bool = True) -> list[float | None]:
            vals = pd.to_numeric(s, errors="coerce").tolist()
            out_g: list[float | None] = [None]
            for i in range(1, len(vals)):
                out_g.append(_safe_yoy(vals[i], vals[i - 1], require_positive_base=require_positive_base))
            return out_g

        # 8. Cash generation and reinvestment: YoY growth annotations, staggered color-coded labels, 5Y YoY mean in legend.
        level3_heading(8, f"{level3_ticker} Cash Generation & Reinvestment")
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
                marker_color="rgba(59, 130, 246, 0.72)",
                text=[
                    f"{v:.1f}<br>({_fmt_growth_tag(g, decimals=0)})" if (pd.notna(v) and g is not None) else (f"{v:.1f}" if pd.notna(v) else "")
                    for v, g in zip(cfo_s, cfo_yoy)
                ],
                textposition="inside",
                insidetextanchor="end",
                textfont=dict(color="#e0f2fe", size=10),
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
                    f"-{v:.1f}<br>({_fmt_growth_tag(g, decimals=0)})" if (pd.notna(v) and g is not None) else (f"-{v:.1f}" if pd.notna(v) else "")
                    for v, g in zip(capex_s, capex_yoy)
                ],
                textposition="outside",
                textfont=dict(color="#fbbf24", size=10),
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
                    f"{v:.1f} ({_fmt_growth_tag(g, decimals=0)})" if (pd.notna(v) and g is not None) else (f"{v:.1f}" if pd.notna(v) else "")
                    for v, g in zip(fcf_s, fcf_yoy)
                ],
                textposition="top center",
                textfont=dict(color="#34d399", size=10.5),
                customdata=[_fmt_growth_tag(g) for g in fcf_yoy],
                hovertemplate="<b>$%{y:.2f}B</b> (YoY %{customdata})<extra>FCF</extra>",
            )
        )
        cash_fig.add_hline(y=0, line_width=1, line_dash="dot", line_color="rgba(148,163,184,0.45)")
        style_level3_chart(cash_fig, height=385, yaxis_title="USD bn", showlegend=True)
        cash_fig.update_layout(barmode="relative", margin=dict(l=18, r=18, t=58, b=38))
        st.plotly_chart(cash_fig, use_container_width=True, config={"displaylogo": False})
        st.caption("Capex 以现金流出绘制在零轴下方；FCF = CFO - Capex。标签内为 YoY 同比增速，浅蓝在柱内（CFO）、绿在线上（FCF）、橙在柱下（Capex）错开展示。")
        level3_divider()

        # 9. Cash conversion: remove 5Y horizontal line, show 5Y YoY mean in legend, stagger color-coded labels.
        level3_heading(9, f"{level3_ticker} Cash Flow Conversion")
        conversion_fig = go.Figure()
        cfo_m_vals = pd.to_numeric(finance_view["CFO Margin"], errors="coerce") * 100.0
        capex_cfo_vals = pd.to_numeric(finance_view["Capex/CFO"], errors="coerce") * 100.0
        fcf_m_vals = pd.to_numeric(finance_view["FCF Margin"], errors="coerce") * 100.0

        # Dynamically stagger Capex/CFO label above/below to avoid overlapping FCF Margin
        capex_positions = []
        for cv, fv in zip(capex_cfo_vals, fcf_m_vals):
            if pd.notna(cv) and pd.notna(fv) and abs(cv - fv) < 12.0 and cv <= fv:
                capex_positions.append("bottom center")
            else:
                capex_positions.append("top center")

        conv_specs = [
            ("CFO Margin", cfo_m_vals, "#3b82f6", "#60a5fa", ["top center"] * len(cfo_m_vals)),
            ("Capex / CFO", capex_cfo_vals, "#f59e0b", "#fbbf24", capex_positions),
            ("FCF Margin", fcf_m_vals, "#10b981", "#34d399", ["bottom center"] * len(fcf_m_vals)),
        ]
        for label, vals, line_col, txt_col, positions in conv_specs:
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
                    text=[f"{v:.1f}%" if pd.notna(v) else "" for v in vals],
                    textposition=positions,
                    textfont=dict(color=txt_col, size=10.5),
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
        style_level3_chart(conversion_fig, height=360, yaxis_title="Percent (%)", showlegend=True)
        conversion_fig.update_layout(margin=dict(l=18, r=18, t=58, b=38))
        st.plotly_chart(conversion_fig, use_container_width=True, config={"displaylogo": False})
        st.caption(
            "蓝线 CFO Margin 标签置顶、绿线 FCF Margin 标签置底、橙线 Capex / CFO 自动错位；图例括号为近 5 年年均 YoY 变动。"
        )
        level3_divider()

        # 10. Debt & Leverage: add Net Debt on Row 1, YoY growth labels staggered & color-coded, 5Y mean in legend.
        level3_heading(10, f"{level3_ticker} Debt & Leverage")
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
                marker_color="rgba(59, 130, 246, 0.72)",
                text=[
                    f"{v:.1f} ({_fmt_growth_tag(g, decimals=0)})" if (pd.notna(v) and g is not None) else (f"{v:.1f}" if pd.notna(v) else "")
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
            nd_positions = [
                "bottom center" if (pd.notna(nv) and pd.notna(dv) and nv <= dv) else "top center"
                for nv, dv in zip(net_debt_b, debt_b)
            ]
            leverage_fig.add_trace(
                go.Scatter(
                    x=finance_view.index,
                    y=net_debt_b,
                    mode="lines+markers+text",
                    name=ndebt_leg,
                    line=dict(color="#f59e0b", width=2.4),
                    marker=dict(color="#f59e0b", size=7),
                    text=[
                        f"{v:.1f} ({_fmt_growth_tag(g, decimals=0)})" if (pd.notna(v) and g is not None) else (f"{v:.1f}" if pd.notna(v) else "")
                        for v, g in zip(net_debt_b, net_debt_yoy)
                    ],
                    textposition=nd_positions,
                    textfont=dict(color="#fbbf24", size=10),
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
                    f"{v:.1f}% ({_fmt_growth_tag(g, decimals=0)})" if (pd.notna(v) and g is not None) else (f"{v:.1f}%" if pd.notna(v) else "")
                    for v, g in zip(debt_assets, da_yoy)
                ],
                textposition="top center",
                textfont=dict(color="#c084fc", size=10),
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
                    f"{v:.2f}x ({_fmt_growth_tag(g, decimals=0)})" if (pd.notna(v) and g is not None) else (f"{v:.2f}x" if pd.notna(v) else "")
                    for v, g in zip(net_debt_ebitda, nde_yoy)
                ],
                textposition="bottom center",
                textfont=dict(color="#34d399", size=10),
                customdata=[_fmt_growth_tag(g) for g in nde_yoy],
                hovertemplate="<b>%{y:.2f}x</b> (YoY %{customdata})<extra>Net Debt / EBITDA</extra>",
            ),
            row=2,
            col=1,
            secondary_y=True,
        )
        leverage_fig.add_hline(y=0, line_width=1, line_dash="dot", line_color="rgba(148,163,184,0.45)", row=2, col=1)
        leverage_fig.update_layout(
            height=580,
            margin=dict(l=18, r=18, t=72, b=38),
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
            title_text="Debt / Assets (%)",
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
            "Gross Debt 看绝对债务规模；Gross Debt/Assets 看资产负债表负债强度；"
            "Net Debt/EBITDA 会扣除现金和短期投资，因此净现金公司可以出现负值。银行类公司该指标可比性较弱。"
        )

    st.caption(
        "现金流口径为标准化 CFO - Capex。部分公司（例如使用大量 finance leases 的数据中心投资者）"
        "会在自报 FCF 中额外扣除 lease principal，因此公司官方 FCF 可能低于这里的标准化 FCF。"
    )

    with st.expander("三级图表数据说明"):
        st.markdown(
            """
    - **股价 / 成交量 / MACD**：Yahoo Finance 日频历史数据；MACD 参数为标准 12 / 26 / 9。
    - **MA10 / MA30 / MA120**：基于日收盘价计算；先在完整历史上计算，再按所选时间范围裁剪，避免窗口起点均线失真。
    - **相对表现**：个股、S&P 500、Nasdaq 100、所属AI板块在所选区间首个共同交易日统一为100。
    - **Forward P/E / Price/Sales**：Yahoo Finance 提供周期性估值快照；网站用每个快照反推当时的 forward EPS / sales-per-share，并在下一次快照前用每日股价重算估值倍数，因此曲线会随股价逐日变化。
    - **EPS**：reported quarterly EPS，并额外计算滚动四季度 TTM EPS。
    - **EPS Revision**：Yahoo/yfinance analyst consensus 的 Current、7/30/60/90天前 FY1/FY2 EPS estimate。
    - **活动 / 重要事件**：Yahoo Finance 公司新闻、活动相关标题、earnings calendar 与可获取的公司日历；只展示可核验的公开事件。
    - **现金流与杠杆**：Yahoo Finance 财务报表，最近5个财年 + 可获取的最新TTM。FCF = CFO - Capex；Gross Debt/Assets = Total Debt / Total Assets；Net Debt/EBITDA = (Total Debt - Cash & Short-Term Investments) / EBITDA。
    - **时间选择**：YTD、1M、3M、6M、1Y、3Y、5Y、MAX会同时作用于价格、技术、相对表现、估值和EPS图；现金流/杠杆图固定展示最近5个财年 + TTM，以保留中期资本开支趋势。若股票尚未上市或对应基本面历史不足，只显示实际可用数据，不做跨证券回填。
            """
        )


    st.markdown(
        f"""
    <div class="small-note">
    板块指数基准：<b>{INDEX_BASE_DATE.strftime('%Y-%m-%d')} = {INDEX_BASE_VALUE:.0f}</b>。
    新上市成分股在拥有前一交易日有效价格后开始参与指数计算，不在上市前回填；SKHY只使用SKHY US自身历史。
    所有收益率均使用该证券自身的历史调整价计算；历史不足则显示“—”。
    </div>
    """,
        unsafe_allow_html=True,
    )

    with st.expander("数据源、指数方法与刷新规则"):
        st.markdown(
            f"""
    - **多源分层架构（Plan B）**：收盘历史优先读取 GitHub Actions 盘后自动同步的本地压缩 EOD 快照（`data/ai_stocks_eod_*.csv.gz` 与 `data/ai_universe_meta.json`），零 Streamlit Cloud 限流风险；收盘后实时校验与盘中刷新按 **Alpaca Data API v2 → Finnhub → Twelve Data → Yahoo Finance** 顺序自动降级。
    - **按交易日取最新收盘**：收盘后自动对比多数据源的 `as_of` 日期，始终采用最新完整交易日的同源 `(close, previous_close)` 配对，杜绝陈旧缓存覆盖最新收盘价，并在一级/二级/三级/四级明确展示数据截止日期。
    - **指数基准与方法**：{INDEX_BASE_DATE.strftime('%Y-%m-%d')} 收盘 = {INDEX_BASE_VALUE:.0f}；链式市值加权研究指数，后上市股票从具备前一交易日价格后纳入。
    - **按需手动刷新**：默认首屏不自动消耗盘中 API 额度。顶部拆分为 **“刷新市场概览”**、**“刷新当前板块”** 与 **“刷新全部AI股 / 刷新收盘缓存”**（收盘后点击会彻底清空全部行情、市值、估值与四级个股缓存）；四级个股区另设 **“刷新当前个股数据”** 按钮。
    - **实时快照有效期**：手动拉取的盘中快照在当前会话保留 15 分钟，超时自动过期，避免旧价格覆盖最新行情。
    - **页面按需加载**：顶层切换采用按页渲染，浏览 Dashboard 时不会在后台重复拉取新闻 RSS 或基本面页面。
    - **历史收益率**：YTD、1M、3M、6M、1Y、3Y、5Y 均由该 ticker 自身调整后历史计算；历史不足显示“—”。SKHY 只使用 SKHY US。
    - **成交量比**：当日累计/收盘成交量 ÷ 最近约 63 个交易日平均成交量。
    - **颜色**：正收益绿色、负收益红色；Vol / 3M Avg ≥ 1.5x 为橙色。
            """
        )


elif active_page == "Latest Company News":
    st.subheader("公司最新重要新闻")
    st.caption(
        "覆盖上面15个板块内全部公司。新闻通过 Google News RSS 聚合公开网页标题，"
        "来源列显示原始发布媒体；默认按发布时间从新到旧。新增 Importance 与 Event Type，"
        "用于把财报/指引、产品、AI Capex、M&A、监管、评级等市场敏感事件优先筛出来。情绪标签仅作快速筛选，不代表投资观点。"
    )

    filter_a, filter_b, filter_c, filter_d, filter_e = st.columns([1.0, 1.0, 1.45, 1.0, 1.45])
    with filter_a:
        news_window = st.selectbox(
            "时间范围",
            ["24小时", "3天", "7天"],
            index=1,
            key="news_window",
        )
    with filter_b:
        news_importance_filter = st.selectbox(
            "重要性",
            ["高 + 中", "全部", "高", "中", "低"],
            index=0,
            key="news_importance_filter",
        )
    with filter_c:
        news_event_filter = st.selectbox(
            "Event Type",
            ["全部事件", "财报 / 指引", "产品 / 技术", "AI Capex / 数据中心", "M&A", "合作 / 订单", "监管 / 法律", "分析师评级", "管理层", "资本回报 / 融资", "宏观 / 贸易政策", "会议 / Investor Event", "其他"],
            index=0,
            key="news_event_filter",
        )
    with filter_d:
        news_sentiment = st.selectbox(
            "情绪",
            ["全部", "正面", "负面", "中性"],
            index=0,
            key="news_sentiment",
        )
    with filter_e:
        news_company = st.selectbox(
            "相关公司",
            ["全部公司"] + list(ALL_TICKERS),
            index=0,
            key="news_company",
        )

    refresh_news = st.button("刷新新闻", key="refresh_news_button")
    if refresh_news:
        try:
            company_news_feed.clear()
        except Exception:
            pass

    sector_news_input = tuple((sector, tuple(members)) for sector, members in SECTORS.items())
    with st.spinner("正在聚合公司相关新闻…"):
        news_df = company_news_feed(sector_news_input, lookback_days=7)

    if news_df is None or news_df.empty:
        st.info("暂未获取到可用的公司相关新闻。可以稍后点击“刷新新闻”重试。")
    else:
        filtered_news = news_df.copy()
        now_utc = pd.Timestamp.now(tz="UTC")
        window_days = {"24小时": 1, "3天": 3, "7天": 7}[news_window]
        cutoff = now_utc - pd.Timedelta(days=window_days)
        filtered_news = filtered_news[
            filtered_news["published"].isna() | (filtered_news["published"] >= cutoff)
        ]

        if news_importance_filter == "高 + 中":
            filtered_news = filtered_news[filtered_news["importance_label"].isin(["高", "中"])]
        elif news_importance_filter != "全部":
            filtered_news = filtered_news[filtered_news["importance_label"] == news_importance_filter]

        if news_event_filter != "全部事件":
            filtered_news = filtered_news[filtered_news["event_type"] == news_event_filter]

        if news_sentiment != "全部":
            filtered_news = filtered_news[filtered_news["sentiment"] == news_sentiment]

        if news_company != "全部公司":
            filtered_news = filtered_news[
                filtered_news["companies"].fillna("").str.split(", ").apply(
                    lambda xs: news_company in xs
                )
            ]

        filtered_news = filtered_news.sort_values(
            ["published", "importance"],
            ascending=[False, False],
            na_position="last",
        ).head(150)

        if filtered_news.empty:
            st.info("当前筛选条件下没有新闻。")
        else:
            display_news = filtered_news.copy()
            published_et = pd.to_datetime(display_news["published"], utc=True, errors="coerce")
            display_news["时间（ET）"] = published_et.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d %H:%M")
            display_news["重要性"] = display_news["importance_label"].map(
                {"高": "🔴 高", "中": "🟠 中", "低": "⚪ 低"}
            ).fillna("⚪ 低")
            display_news["Event Type"] = display_news["event_type"].fillna("其他")
            display_news["正面/负面"] = display_news["sentiment"].map(
                {"正面": "🟢 正面", "负面": "🔴 负面", "中性": "⚪ 中性"}
            ).fillna("⚪ 中性")
            display_news["相关公司"] = display_news["companies"].fillna("")
            display_news["来源"] = display_news["source"].fillna("—")
            display_news["标题"] = display_news["title"].fillna("—")
            display_news["原文"] = display_news["url"].fillna("")

            show_cols = ["时间（ET）", "重要性", "Event Type", "来源", "标题", "正面/负面", "相关公司", "原文"]
            st.dataframe(
                display_news[show_cols],
                use_container_width=True,
                hide_index=True,
                height=650,
                column_config={
                    "时间（ET）": st.column_config.TextColumn("时间（ET）", width="small"),
                    "重要性": st.column_config.TextColumn("重要性", width="small"),
                    "Event Type": st.column_config.TextColumn("Event Type", width="medium"),
                    "来源": st.column_config.TextColumn("来源", width="small"),
                    "标题": st.column_config.TextColumn("标题", width="large"),
                    "正面/负面": st.column_config.TextColumn("正面/负面", width="small"),
                    "相关公司": st.column_config.TextColumn("相关公司", width="small"),
                    "原文": st.column_config.LinkColumn("原文", display_text="打开", width="small"),
                },
            )
            st.caption(
                f"当前显示 {len(display_news)} 条。新闻按发布时间倒序；同一标题会去重并合并相关公司。"
            )


else:
    render_sector_fundamentals()
