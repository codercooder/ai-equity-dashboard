from __future__ import annotations

import gzip
import json
import os
import re
import time
import html as html_lib
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote_plus
import xml.etree.ElementTree as ET_XML
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import requests
import streamlit as st
import yfinance as yf

from config import NAME_MAP
from store_schema import (
    DATA_DIR,
    EOD_BENCHMARKS_PATH,
    EOD_EPS_REVISION_PATH,
    EOD_FINANCIALS_PATH,
    EOD_META_PATH,
    EOD_STOCKS_ADJ_PATH,
    EOD_STOCKS_REG_PATH,
    EOD_STOCKS_VOL_PATH,
    EOD_VALUATION_ANCHORS_PATH,
    EOD_VALUATION_DAILY_PATH,
    ROOT_DIR as BASE_DIR,
    extract_financials_from_yfinance,
)

ET = ZoneInfo("America/New_York")
INDEX_BASE_DATE = pd.Timestamp("2021-01-04")
INDEX_BASE_VALUE = 1000.0

ALPACA_DATA_BASE = "https://data.alpaca.markets/v2"
FINNHUB_BASE = "https://finnhub.io/api/v1"


@dataclass
class MarketState:
    label: str
    is_open: bool
    now_et: datetime
    session_open: datetime | None
    session_close: datetime | None


def _read_secret(name: str) -> str:
    val = os.getenv(name, "").strip()
    if val:
        return val
    try:
        return str(st.secrets.get(name, "")).strip()
    except Exception:
        return ""


def _alpaca_headers() -> dict[str, str] | None:
    key = _read_secret("ALPACA_API_KEY")
    secret = _read_secret("ALPACA_API_SECRET")
    enabled = os.getenv("ENABLE_ALPACA", "true").lower() not in {"0", "false", "no"}
    if not key or not secret or not enabled:
        return None
    return {
        "APCA-API-KEY-ID": key,
        "APCA-API-SECRET-KEY": secret,
        "Accept": "application/json",
    }


def alpaca_enabled() -> bool:
    return bool(_alpaca_headers())


def _finnhub_key() -> str | None:
    key = _read_secret("FINNHUB_API_KEY")
    enabled = os.getenv("ENABLE_FINNHUB", "true").lower() not in {"0", "false", "no"}
    return key if key and enabled else None


def finnhub_enabled() -> bool:
    return bool(_finnhub_key())


def _twelve_data_key() -> str | None:
    """Read Twelve Data key from local .env/environment or Streamlit Cloud Secrets."""
    key = _read_secret("TWELVE_DATA_API_KEY")
    enabled = os.getenv("ENABLE_TWELVE_DATA", "true").lower() not in {"0", "false", "no"}
    return key if key and enabled else None


def twelve_data_enabled() -> bool:
    return bool(_twelve_data_key())


def market_state() -> MarketState:
    now = datetime.now(ET)
    nyse = mcal.get_calendar("NYSE")
    start = (now.date() - timedelta(days=7)).isoformat()
    end = (now.date() + timedelta(days=1)).isoformat()
    schedule = nyse.schedule(start_date=start, end_date=end)

    if schedule.empty:
        return MarketState("CLOSED", False, now, None, None)

    today_rows = schedule[schedule.index.date == now.date()]
    if today_rows.empty:
        return MarketState("CLOSED", False, now, None, None)

    row = today_rows.iloc[0]
    open_et = row["market_open"].tz_convert(ET).to_pydatetime()
    close_et = row["market_close"].tz_convert(ET).to_pydatetime()
    is_open = open_et <= now <= close_et
    return MarketState("LIVE" if is_open else "CLOSED", is_open, now, open_et, close_et)


def latest_completed_us_session() -> pd.Timestamp | None:
    """Return the date of the most recently completed regular NYSE session."""
    now = datetime.now(ET)
    nyse = mcal.get_calendar("NYSE")
    start = (now.date() - timedelta(days=10)).isoformat()
    end = now.date().isoformat()
    schedule = nyse.schedule(start_date=start, end_date=end)
    if schedule.empty:
        return None
    completed = []
    for dt_idx, row in schedule.iterrows():
        close_et = row["market_close"].tz_convert(ET).to_pydatetime()
        if now >= close_et + timedelta(minutes=5):
            completed.append(pd.Timestamp(dt_idx).tz_localize(None).normalize())
    return max(completed) if completed else None


def _read_eod_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, index_col=0)
        df.index = pd.to_datetime(df.index, errors="coerce").tz_localize(None)
        df = df[~df.index.isna()].sort_index()
        return df[~df.index.duplicated(keep="last")]
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=300, show_spinner=False)
def load_eod_store() -> dict:
    """Load persisted daily EOD price/volume/valuation/metadata store written by GitHub Actions."""
    meta = {}
    if EOD_META_PATH.exists():
        try:
            meta = json.loads(EOD_META_PATH.read_text(encoding="utf-8"))
        except Exception:
            meta = {}

    val_anchors = {}
    if EOD_VALUATION_ANCHORS_PATH.exists():
        try:
            with gzip.open(EOD_VALUATION_ANCHORS_PATH, "rt", encoding="utf-8") as fh:
                loaded = json.load(fh)
                if isinstance(loaded, dict):
                    val_anchors = loaded.get("tickers", loaded)
        except Exception:
            val_anchors = {}

    val_daily = pd.DataFrame()
    if EOD_VALUATION_DAILY_PATH.exists():
        try:
            val_daily = pd.read_csv(EOD_VALUATION_DAILY_PATH)
            if "as_of" in val_daily.columns:
                val_daily["as_of"] = pd.to_datetime(val_daily["as_of"], errors="coerce").dt.tz_localize(None)
                val_daily = val_daily.dropna(subset=["as_of"])
        except Exception:
            val_daily = pd.DataFrame()

    eps_rev = pd.DataFrame()
    if EOD_EPS_REVISION_PATH.exists():
        try:
            eps_rev = pd.read_csv(EOD_EPS_REVISION_PATH)
            if "as_of" in eps_rev.columns:
                eps_rev["as_of"] = pd.to_datetime(eps_rev["as_of"], errors="coerce").dt.tz_localize(None)
                eps_rev = eps_rev.dropna(subset=["as_of"])
        except Exception:
            eps_rev = pd.DataFrame()

    financials = {}
    if EOD_FINANCIALS_PATH.exists():
        try:
            with gzip.open(EOD_FINANCIALS_PATH, "rt", encoding="utf-8") as fh:
                loaded_fin = json.load(fh)
                if isinstance(loaded_fin, dict):
                    financials = loaded_fin.get("tickers", loaded_fin)
        except Exception:
            financials = {}

    return {
        "stocks_adj": _read_eod_csv(EOD_STOCKS_ADJ_PATH),
        "stocks_reg": _read_eod_csv(EOD_STOCKS_REG_PATH),
        "stocks_vol": _read_eod_csv(EOD_STOCKS_VOL_PATH),
        "benchmarks": _read_eod_csv(EOD_BENCHMARKS_PATH),
        "meta": meta if isinstance(meta, dict) else {},
        "val_anchors": val_anchors if isinstance(val_anchors, dict) else {},
        "val_daily": val_daily,
        "eps_rev": eps_rev,
        "financials": financials if isinstance(financials, dict) else {},
    }


def eod_store_status() -> dict:
    """Return lightweight status metadata for the persisted EOD snapshot store."""
    store = load_eod_store()
    meta = store.get("meta") or {}
    stocks_as_of = meta.get("stocks_as_of")
    if not stocks_as_of and not store["stocks_adj"].empty:
        stocks_as_of = pd.Timestamp(store["stocks_adj"].index.max()).strftime("%Y-%m-%d")
    benchmarks_as_of = meta.get("benchmarks_as_of")
    if not benchmarks_as_of and not store["benchmarks"].empty:
        benchmarks_as_of = pd.Timestamp(store["benchmarks"].index.max()).strftime("%Y-%m-%d")
    return {
        "available": bool(not store["stocks_adj"].empty or not store["benchmarks"].empty),
        "stocks_as_of": stocks_as_of,
        "benchmarks_as_of": benchmarks_as_of,
        "price_source": meta.get("price_source") or "EOD Store",
        "updated_at_utc": meta.get("updated_at_utc"),
    }


def _eod_frame_is_fresh(df: pd.DataFrame, tickers: tuple[str, ...]) -> bool:
    if df.empty or not tickers:
        return False
    covered = [t for t in tickers if t in df.columns and not df[t].dropna().empty]
    if len(covered) < max(1, int(len(tickers) * 0.85)):
        return False
    target = latest_completed_us_session()
    if target is None:
        return True
    last_dt = pd.Timestamp(df.index.max()).tz_localize(None).normalize()
    return last_dt >= target


def _is_us_equity_symbol(symbol: str) -> bool:
    return bool(symbol) and not symbol.startswith("^") and "=" not in symbol and "-" not in symbol and "." not in symbol


@st.cache_data(ttl=60, show_spinner=False)
def alpaca_snapshots(tickers: tuple[str, ...]) -> dict[str, dict]:
    """Batch fetch US equity snapshots from Alpaca Data API v2 (1 call for up to 50 symbols)."""
    headers = _alpaca_headers()
    if not headers or not tickers:
        return {}

    symbols = tuple(dict.fromkeys(t for t in tickers if _is_us_equity_symbol(t)))
    if not symbols:
        return {}

    out: dict[str, dict] = {}
    chunk_size = 50
    for i in range(0, len(symbols), chunk_size):
        chunk = symbols[i : i + chunk_size]
        payload = None
        for feed in ("iex", "sip"):
            try:
                r = requests.get(
                    f"{ALPACA_DATA_BASE}/stocks/snapshots",
                    headers=headers,
                    params={"symbols": ",".join(chunk), "feed": feed},
                    timeout=12,
                )
                if r.status_code in (401, 403):
                    continue
                r.raise_for_status()
                payload = r.json()
                break
            except Exception:
                continue
        if not isinstance(payload, dict):
            continue

        for sym in chunk:
            snap = payload.get(sym)
            if not isinstance(snap, dict):
                continue
            trade = snap.get("latestTrade") or {}
            daily = snap.get("dailyBar") or {}
            prev_bar = snap.get("prevDailyBar") or {}
            try:
                trade_px = float(trade["p"]) if trade.get("p") is not None else None
            except Exception:
                trade_px = None
            try:
                daily_close = float(daily["c"]) if daily.get("c") is not None else None
            except Exception:
                daily_close = None
            try:
                prev_close = float(prev_bar["c"]) if prev_bar.get("c") is not None else None
            except Exception:
                prev_close = None
            try:
                vol = float(daily["v"]) if daily.get("v") is not None else None
            except Exception:
                vol = None
            daily_ts = daily.get("t")
            close_date = (
                pd.Timestamp(str(daily_ts)[:10]).tz_localize(None)
                if daily_ts
                else None
            )
            price = trade_px or daily_close
            if price is not None and np.isfinite(price) and price > 0:
                out[sym] = {
                    "price": price,
                    "close": price,
                    "previous_close": prev_close,
                    "volume": vol,
                    "regular_close": daily_close,
                    "regular_prev_close": prev_close,
                    "regular_close_date": close_date,
                    "source": "Alpaca",
                }
    return out


def _alpaca_bars_matrix(
    tickers: tuple[str, ...],
    *,
    start: str,
    adjustment: str = "all",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    headers = _alpaca_headers()
    symbols = [t for t in dict.fromkeys(tickers) if _is_us_equity_symbol(t)]
    if not headers or not symbols:
        return pd.DataFrame(), pd.DataFrame()

    end_iso = (datetime.now(timezone.utc) - timedelta(minutes=20)).strftime("%Y-%m-%dT%H:%M:%SZ")
    for feed in ("sip", "iex"):
        close_map: dict[str, dict[str, float]] = {}
        vol_map: dict[str, dict[str, float]] = {}
        ok = True
        for i in range(0, len(symbols), 40):
            chunk = symbols[i : i + 40]
            page_token = None
            while True:
                params: dict[str, object] = {
                    "symbols": ",".join(chunk),
                    "timeframe": "1Day",
                    "start": start,
                    "end": end_iso,
                    "adjustment": adjustment,
                    "feed": feed,
                    "limit": 10000,
                }
                if page_token:
                    params["page_token"] = page_token
                try:
                    r = requests.get(
                        f"{ALPACA_DATA_BASE}/stocks/bars",
                        headers=headers,
                        params=params,
                        timeout=20,
                    )
                    if r.status_code in (401, 403, 422):
                        ok = False
                        break
                    r.raise_for_status()
                    payload = r.json()
                except Exception:
                    ok = False
                    break
                for sym, bars in (payload.get("bars") or {}).items():
                    c_dict = close_map.setdefault(sym, {})
                    v_dict = vol_map.setdefault(sym, {})
                    for bar in bars or []:
                        dt = str(bar.get("t", ""))[:10]
                        if dt and bar.get("c") is not None:
                            c_dict[dt] = float(bar["c"])
                        if dt and bar.get("v") is not None:
                            v_dict[dt] = float(bar["v"])
                page_token = payload.get("next_page_token")
                if not page_token:
                    break
            if not ok:
                break
        if ok and close_map:
            cdf = pd.DataFrame({s: pd.Series(v, dtype=float) for s, v in close_map.items()})
            vdf = pd.DataFrame({s: pd.Series(v, dtype=float) for s, v in vol_map.items()})
            for df in (cdf, vdf):
                if not df.empty:
                    df.index = pd.to_datetime(df.index, errors="coerce").tz_localize(None)
                    df.sort_index(inplace=True)
            return cdf, vdf
    return pd.DataFrame(), pd.DataFrame()


def _fetch_single_finnhub_quote(ticker: str, api_key: str) -> tuple[str, dict | None]:
    try:
        r = requests.get(
            f"{FINNHUB_BASE}/quote",
            params={"symbol": ticker, "token": api_key},
            timeout=10,
        )
        r.raise_for_status()
        payload = r.json() or {}
        c = float(payload.get("c")) if payload.get("c") is not None else None
        pc = float(payload.get("pc")) if payload.get("pc") is not None else None
        t = payload.get("t")
        close_date = (
            pd.Timestamp(datetime.fromtimestamp(int(t), tz=ET).date())
            if isinstance(t, (int, float)) and t > 0
            else None
        )
        if c is not None and np.isfinite(c) and c > 0:
            return ticker, {
                "price": c,
                "close": c,
                "previous_close": pc if (pc is not None and np.isfinite(pc) and pc > 0) else None,
                "volume": None,
                "regular_close": c,
                "regular_prev_close": pc if (pc is not None and np.isfinite(pc) and pc > 0) else None,
                "regular_close_date": close_date,
                "source": "Finnhub",
            }
    except Exception:
        pass
    return ticker, None


@st.cache_data(ttl=60, show_spinner=False)
def finnhub_quotes(tickers: tuple[str, ...]) -> dict[str, dict]:
    """Fetch accurate US equity quotes from Finnhub (60 calls/min free tier)."""
    api_key = _finnhub_key()
    symbols = tuple(dict.fromkeys(t for t in tickers if _is_us_equity_symbol(t)))
    if not api_key or not symbols:
        return {}
    out: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=min(4, len(symbols))) as pool:
        futures = [pool.submit(_fetch_single_finnhub_quote, sym, api_key) for sym in symbols]
        for fut in as_completed(futures):
            try:
                sym, item = fut.result()
                if item is not None:
                    out[sym] = item
            except Exception:
                continue
    return out


def _yahoo_download_field(
    tickers: tuple[str, ...],
    *,
    period: str,
    field: str,
    fallback_field: str | None = None,
) -> pd.DataFrame:
    if not tickers:
        return pd.DataFrame()
    try:
        data = yf.download(
            list(tickers),
            period=period,
            interval="1d",
            auto_adjust=False,
            progress=False,
            group_by="column",
            threads=True,
        )
    except Exception:
        return pd.DataFrame()
    if data is None or data.empty:
        return pd.DataFrame()

    if isinstance(data.columns, pd.MultiIndex):
        lvl0 = data.columns.get_level_values(0)
        col = field if field in lvl0 else (fallback_field if fallback_field and fallback_field in lvl0 else None)
        if not col:
            return pd.DataFrame()
        px = data[col].copy()
    else:
        col = field if field in data.columns else (fallback_field if fallback_field and fallback_field in data.columns else None)
        if not col:
            return pd.DataFrame()
        px = data[[col]].rename(columns={col: tickers[0]})

    if isinstance(px, pd.Series):
        px = px.to_frame(name=tickers[0])
    px.index = pd.to_datetime(px.index, errors="coerce").tz_localize(None)
    return px[~px.index.isna()].sort_index()


@st.cache_data(ttl=60 * 60, show_spinner=False)
def download_history(tickers: tuple[str, ...], period: str = "10y") -> pd.DataFrame:
    """Adjusted daily close: offline EOD store first, topped up by Alpaca/Yahoo when needed."""
    store = load_eod_store()
    is_benchmark_req = any(not _is_us_equity_symbol(t) for t in tickers)
    stored = store["benchmarks"] if is_benchmark_req else store["stocks_adj"]
    subset_cols = [t for t in tickers if t in stored.columns]
    base = stored[subset_cols].copy() if subset_cols else pd.DataFrame()

    if _eod_frame_is_fresh(base, tickers):
        return base.sort_index()

    fresh = pd.DataFrame()
    if not is_benchmark_req and alpaca_enabled():
        start_str = (
            (base.index.max() - pd.Timedelta(days=15)).strftime("%Y-%m-%d")
            if not base.empty
            else "2020-06-01"
        )
        alp_close, _ = _alpaca_bars_matrix(tickers, start=start_str, adjustment="all")
        fresh = alp_close

    missing = tuple(
        t for t in tickers
        if (fresh.empty or t not in fresh.columns or fresh[t].dropna().empty)
    )
    if missing:
        yf_period = "1mo" if (not base.empty and len(base) > 250 and set(missing).issubset(set(base.columns))) else period
        yf_df = _yahoo_download_field(missing, period=yf_period, field="Adj Close", fallback_field="Close")
        fresh = fresh.combine_first(yf_df) if not fresh.empty else yf_df

    if base.empty:
        return fresh.sort_index() if not fresh.empty else pd.DataFrame()
    if fresh.empty:
        return base.sort_index()
    out = fresh.combine_first(base)
    return out[~out.index.duplicated(keep="last")].sort_index()


@st.cache_data(ttl=300, show_spinner=False)
def download_regular_closes(tickers: tuple[str, ...], period: str = "5d") -> pd.DataFrame:
    """Unadjusted regular-session daily closes for completed-session return snapshots."""
    store = load_eod_store()
    stored = store["stocks_reg"]
    subset_cols = [t for t in tickers if t in stored.columns]
    base = stored[subset_cols].tail(10).copy() if subset_cols else pd.DataFrame()

    if _eod_frame_is_fresh(base, tickers):
        return base.sort_index()

    fresh = pd.DataFrame()
    if alpaca_enabled():
        start_str = (datetime.now(ET).date() - timedelta(days=14)).isoformat()
        fresh, _ = _alpaca_bars_matrix(tickers, start=start_str, adjustment="raw")

    missing = tuple(
        t for t in tickers
        if (fresh.empty or t not in fresh.columns or fresh[t].dropna().empty)
    )
    if missing:
        yf_df = _yahoo_download_field(missing, period=period, field="Close")
        fresh = fresh.combine_first(yf_df) if not fresh.empty else yf_df

    if base.empty:
        return fresh.sort_index() if not fresh.empty else pd.DataFrame()
    if fresh.empty:
        return base.sort_index()
    out = fresh.combine_first(base)
    return out[~out.index.duplicated(keep="last")].sort_index()


@st.cache_data(ttl=60 * 60, show_spinner=False)
def download_volume_history(tickers: tuple[str, ...], period: str = "6mo") -> pd.DataFrame:
    store = load_eod_store()
    stored = store["stocks_vol"]
    subset_cols = [t for t in tickers if t in stored.columns]
    base = stored[subset_cols].copy() if subset_cols else pd.DataFrame()

    if _eod_frame_is_fresh(base, tickers):
        return base.sort_index()

    fresh = pd.DataFrame()
    if alpaca_enabled():
        start_str = (datetime.now(ET).date() - timedelta(days=200)).isoformat()
        _, fresh = _alpaca_bars_matrix(tickers, start=start_str, adjustment="raw")

    missing = tuple(
        t for t in tickers
        if (fresh.empty or t not in fresh.columns or fresh[t].dropna().empty)
    )
    if missing:
        yf_df = _yahoo_download_field(missing, period=period, field="Volume")
        fresh = fresh.combine_first(yf_df) if not fresh.empty else yf_df

    if base.empty:
        return fresh.sort_index() if not fresh.empty else pd.DataFrame()
    if fresh.empty:
        return base.sort_index()
    out = fresh.combine_first(base)
    return out[~out.index.duplicated(keep="last")].sort_index()


def _fetch_single_market_cap(ticker: str) -> tuple[str, float | None]:
    for attempt in range(2):
        obj = yf.Ticker(ticker)
        value = None
        try:
            fi = obj.fast_info
            if hasattr(fi, "get"):
                value = fi.get("market_cap") or fi.get("marketCap")
            if value is None and hasattr(fi, "market_cap"):
                value = fi.market_cap
        except Exception:
            pass

        if value is None:
            try:
                value = obj.info.get("marketCap")
            except Exception:
                pass

        try:
            value = float(value)
            if np.isfinite(value) and value > 0:
                return ticker, value
        except Exception:
            pass
        if attempt == 0:
            time.sleep(0.35)
    return ticker, None


@st.cache_data(ttl=60 * 60 * 4, show_spinner=False)
def market_caps(tickers: tuple[str, ...]) -> dict[str, float]:
    """Market caps from daily EOD metadata first, filling only missing tickers from Yahoo."""
    out: dict[str, float] = {}
    if not tickers:
        return out

    store_meta = (load_eod_store().get("meta") or {}).get("tickers") or {}
    for t in tickers:
        raw = (store_meta.get(t) or {}).get("market_cap")
        try:
            val = float(raw)
            if np.isfinite(val) and val > 0:
                out[t] = val
        except Exception:
            pass

    missing = [t for t in tickers if t not in out]
    if not missing:
        return out

    with ThreadPoolExecutor(max_workers=min(3, len(missing))) as pool:
        futures = [pool.submit(_fetch_single_market_cap, t) for t in missing]
        for fut in as_completed(futures):
            try:
                ticker, val = fut.result()
                if val is not None:
                    out[ticker] = val
            except Exception:
                continue
    return out


def _fetch_single_fundamental(ticker: str) -> tuple[str, dict | None]:
    tpe = fpe = tps = fps = None
    name = None

    api_key = _finnhub_key()
    if api_key and _is_us_equity_symbol(ticker):
        try:
            r = requests.get(
                f"{FINNHUB_BASE}/stock/metric",
                params={"symbol": ticker, "metric": "all", "token": api_key},
                timeout=10,
            )
            if r.ok:
                metric = (r.json() or {}).get("metric") or {}
                for raw, target in (
                    (metric.get("peTTM") or metric.get("peBasicExclExtraTTM"), "tpe"),
                    (metric.get("forwardPE"), "fpe"),
                    (metric.get("psTTM") or metric.get("psAnnual"), "tps"),
                ):
                    try:
                        val = float(raw) if raw is not None else None
                        if val is not None and np.isfinite(val) and 0 < val < 2000:
                            if target == "tpe":
                                tpe = val
                            elif target == "fpe":
                                fpe = val
                            elif target == "tps" and val < 500:
                                tps = val
                    except Exception:
                        pass
        except Exception:
            pass

    if any(x is None for x in (tpe, fpe, tps)) or not name:
        for attempt in range(2):
            try:
                obj = yf.Ticker(ticker)
                info = obj.info or {}
                if tpe is None and info.get("trailingPE") is not None:
                    tpe = float(info["trailingPE"])
                if fpe is None and info.get("forwardPE") is not None:
                    fpe = float(info["forwardPE"])
                if tps is None and info.get("priceToSalesTrailing12Months") is not None:
                    tps = float(info["priceToSalesTrailing12Months"])
                name = info.get("longName") or info.get("shortName")
                break
            except Exception:
                pass
            if attempt == 0:
                time.sleep(0.35)

    if any(x is not None for x in (tpe, fpe, tps, fps)) or name:
        return ticker, {
            "trailingPE": tpe,
            "forwardPE": fpe,
            "trailingPS": tps,
            "forwardPS": fps,
            "longName": name or NAME_MAP.get(ticker, ticker),
        }
    return ticker, None


@st.cache_data(ttl=60 * 60 * 4, show_spinner=False)
def fundamentals_for(tickers: tuple[str, ...]) -> dict[str, dict]:
    """P/E (TTM & Forward), P/S (TTM & Forward) and names: offline EOD metadata first, live fallback for gaps."""
    out: dict[str, dict] = {}
    if not tickers:
        return out

    store_meta = (load_eod_store().get("meta") or {}).get("tickers") or {}
    missing: list[str] = []
    for t in tickers:
        rec = store_meta.get(t) or {}
        tpe = rec.get("trailing_pe")
        fpe = rec.get("forward_pe")
        tps = rec.get("trailing_ps")
        fps = rec.get("forward_ps")
        name = rec.get("long_name") or NAME_MAP.get(t, t)
        out[t] = {
            "trailingPE": tpe,
            "forwardPE": fpe,
            "trailingPS": tps,
            "forwardPS": fps,
            "longName": name,
        }
        if tpe is None and fpe is None and tps is None:
            missing.append(t)

    if not missing:
        return out

    with ThreadPoolExecutor(max_workers=min(3, len(missing))) as pool:
        futures = [pool.submit(_fetch_single_fundamental, t) for t in missing]
        for fut in as_completed(futures):
            try:
                ticker, item = fut.result()
                if item is not None:
                    merged = dict(out.get(ticker, {}))
                    for k, v in item.items():
                        if v is not None:
                            merged[k] = v
                    out[ticker] = merged
            except Exception:
                continue
    return out


@st.cache_data(ttl=60, show_spinner=False)
def twelve_data_quotes(tickers: tuple[str, ...]) -> dict[str, dict]:
    key = _twelve_data_key()
    if not key or not tickers:
        return {}

    unique_tickers = tuple(dict.fromkeys(t for t in tickers if t))
    if not unique_tickers:
        return {}

    out: dict[str, dict] = {}
    # Request in modest batches so a single oversized query cannot fail the whole set.
    chunk_size = 20
    for i in range(0, len(unique_tickers), chunk_size):
        chunk = unique_tickers[i : i + chunk_size]
        try:
            r = requests.get(
                "https://api.twelvedata.com/quote",
                params={"symbol": ",".join(chunk), "apikey": key},
                timeout=12,
            )
            r.raise_for_status()
            payload = r.json()
        except Exception:
            continue

        if len(chunk) == 1 and isinstance(payload, dict) and "symbol" in payload:
            payload = {chunk[0]: payload}
        if not isinstance(payload, dict):
            continue
        if payload.get("status") == "error" and "code" in payload:
            # Rate limit or invalid key on this batch; stop sending further chunks.
            break

        for ticker in chunk:
            item = payload.get(ticker, {})
            if isinstance(item, dict) and item.get("status") != "error" and item.get("close") is not None:
                out[ticker] = item
    return out


def _fetch_single_yahoo_latest(ticker: str) -> tuple[str, dict | None]:
    obj = yf.Ticker(ticker)

    # Isolate fast_info from history so a fast_info error or rate-limit never
    # discards the regular daily close history.
    last_price = None
    reg_prev_fi = None
    try:
        fi = obj.fast_info
        raw_last = fi.get("last_price") if hasattr(fi, "get") else getattr(fi, "last_price", None)
        # Prefer regular_market_previous_close over previous_close, which in
        # yfinance can fall back to chartPreviousClose (5d/1mo ago).
        raw_prev = (
            (fi.get("regular_market_previous_close") if hasattr(fi, "get") else getattr(fi, "regular_market_previous_close", None))
            or (fi.get("previous_close") if hasattr(fi, "get") else getattr(fi, "previous_close", None))
        )
        if raw_last is not None and np.isfinite(float(raw_last)):
            last_price = float(raw_last)
        if raw_prev is not None and np.isfinite(float(raw_prev)) and float(raw_prev) > 0:
            reg_prev_fi = float(raw_prev)
    except Exception:
        pass

    volume = None
    close = None
    regular_prev = None
    close_date = None
    for attempt in range(2):
        try:
            hist = obj.history(period="5d", interval="1d", auto_adjust=False)
            if hist is not None and not hist.empty:
                closes = pd.to_numeric(hist["Close"], errors="coerce").dropna()
                if not closes.empty:
                    close = float(closes.iloc[-1])
                    close_date = pd.Timestamp(closes.index[-1]).tz_localize(None).normalize()
                    if len(closes) >= 2:
                        regular_prev = float(closes.iloc[-2])
                if "Volume" in hist.columns and pd.notna(hist["Volume"].iloc[-1]):
                    volume = float(hist["Volume"].iloc[-1])
            break
        except Exception:
            if attempt == 0:
                time.sleep(0.35)

    if last_price is None and close is None:
        return ticker, None

    return ticker, {
        "price": last_price if last_price is not None else close,
        "previous_close": reg_prev_fi if reg_prev_fi is not None else regular_prev,
        "volume": volume,
        "regular_close": close,
        "regular_prev_close": regular_prev,
        "regular_close_date": close_date,
        "source": "Yahoo",
    }


@st.cache_data(ttl=300, show_spinner=False)
def yahoo_latest(tickers: tuple[str, ...]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not tickers:
        return out
    with ThreadPoolExecutor(max_workers=min(3, len(tickers))) as pool:
        futures = [pool.submit(_fetch_single_yahoo_latest, t) for t in tickers]
        for fut in as_completed(futures):
            try:
                ticker, item = fut.result()
                if item is not None:
                    out[ticker] = item
            except Exception:
                continue
    return out


def latest_regular_close(prices: pd.DataFrame, ticker: str) -> tuple[float | None, float | None]:
    last, prev, _ = latest_close_with_date(prices, ticker)
    return last, prev


def latest_close_with_date(prices: pd.DataFrame, ticker: str) -> tuple[float | None, float | None, pd.Timestamp | None]:
    if prices is None or prices.empty or ticker not in prices.columns:
        return None, None, None
    s = pd.to_numeric(prices[ticker], errors="coerce").dropna()
    if s.empty:
        return None, None, None
    last = float(s.iloc[-1])
    prev = float(s.iloc[-2]) if len(s) >= 2 else None
    dt = pd.Timestamp(s.index[-1]).tz_localize(None).normalize()
    return last, prev, dt


def price_on_or_before(series: pd.Series, target: pd.Timestamp) -> float | None:
    s = series.dropna()
    if s.empty:
        return None
    eligible = s.loc[s.index <= target]
    return float(eligible.iloc[-1]) if not eligible.empty else None


def return_since(
    series: pd.Series,
    latest_price: float,
    months: int | None = None,
    years: int | None = None,
    ytd: bool = False,
) -> float | None:
    s = series.dropna()
    if s.empty or latest_price is None or not np.isfinite(latest_price):
        return None

    last_date = pd.Timestamp(s.index[-1])
    if ytd:
        target = pd.Timestamp(year=last_date.year - 1, month=12, day=31)
    elif months is not None:
        target = last_date - pd.DateOffset(months=months)
    elif years is not None:
        target = last_date - pd.DateOffset(years=years)
    else:
        return None

    # Do not backfill a requested horizon with a different security or a listing
    # that did not yet exist. A short tolerance handles weekends/holidays.
    first_date = pd.Timestamp(s.index[0])
    tolerance = pd.Timedelta(days=10)
    if first_date > target + tolerance:
        return None

    base_px = price_on_or_before(s, target)
    if base_px in (None, 0):
        return None
    return float(latest_price) / float(base_px) - 1.0


def avg_3m_volume(volumes: pd.DataFrame, ticker: str) -> float | None:
    if ticker not in volumes.columns:
        return None
    s = volumes[ticker].dropna().tail(63)
    return float(s.mean()) if not s.empty else None


def build_sector_index(
    prices: pd.DataFrame,
    tickers: list[str],
    caps: dict[str, float],
    base_date: pd.Timestamp | str = INDEX_BASE_DATE,
    base: float = INDEX_BASE_VALUE,
) -> pd.Series:
    """Research market-cap-weighted sector index, chain-linked from a fixed base.

    Methodology:
    - Base close: first available trading day on/after 2021-01-04 = 1000.
    - Current market cap / latest adjusted price is used to infer a fixed share count.
    - Daily sector returns are weighted by prior-day inferred market value.
    - A later-listed constituent enters only after it has a valid prior-day price,
      preventing an artificial index jump on listing day.
    - Missing constituent returns are excluded and the remaining prior-day weights
      are renormalized for that day.

    This is suitable as a research index. A production benchmark would maintain
    historical shares/free float and a corporate-action divisor.
    """
    base_date = pd.Timestamp(base_date).tz_localize(None)

    valid: list[str] = []
    shares: dict[str, float] = {}

    for ticker in tickers:
        if ticker not in prices.columns or ticker not in caps or caps[ticker] <= 0:
            continue
        s = prices[ticker].dropna()
        if len(s) < 2:
            continue
        last_px = float(s.iloc[-1])
        if not np.isfinite(last_px) or last_px <= 0:
            continue
        valid.append(ticker)
        shares[ticker] = float(caps[ticker]) / last_px

    if not valid:
        return pd.Series(dtype=float, name="Index")

    frame = prices[valid].copy().sort_index()
    frame.index = pd.to_datetime(frame.index).tz_localize(None)

    # Asset daily returns; do not forward-fill through pre-IPO/missing periods.
    asset_returns = frame.pct_change(fill_method=None)

    # Prior-day market value determines today's weights.
    market_values = frame.mul(pd.Series(shares), axis=1)
    lagged_mv = market_values.shift(1)

    # A stock contributes only when it has both a daily return and lagged MV.
    eligible_mv = lagged_mv.where(asset_returns.notna())
    denom = eligible_mv.sum(axis=1, min_count=1)
    weights = eligible_mv.div(denom, axis=0)
    sector_return = (weights * asset_returns).sum(axis=1, min_count=1)

    # Base is the close of the first trading day on/after the chosen base date.
    candidate_dates = frame.index[frame.index >= base_date]
    if len(candidate_dates) == 0:
        return pd.Series(dtype=float, name="Index")

    start = candidate_dates[0]
    future_returns = sector_return.loc[sector_return.index > start].fillna(0.0)

    index = pd.Series(index=pd.Index([start]).append(future_returns.index), dtype=float, name="Index")
    index.loc[start] = float(base)

    if not future_returns.empty:
        index.loc[future_returns.index] = float(base) * (1.0 + future_returns).cumprod()

    return index.sort_index()


def pct_change_period(
    series: pd.Series,
    months: int | None = None,
    years: int | None = None,
    ytd: bool = False,
) -> float | None:
    s = series.dropna()
    if s.empty:
        return None
    return return_since(s, float(s.iloc[-1]), months=months, years=years, ytd=ytd)

def _alpaca_single_ohlcv(ticker: str, years: int = 10) -> pd.DataFrame:
    """Fetch split-adjusted daily OHLCV for a single US equity from Alpaca v2."""
    headers = _alpaca_headers()
    if not headers or not _is_us_equity_symbol(ticker):
        return pd.DataFrame()

    start_str = (datetime.now(ET).date() - timedelta(days=366 * years)).isoformat()
    end_utc = (datetime.now(timezone.utc) - timedelta(minutes=20)).strftime("%Y-%m-%dT%H:%M:%SZ")

    for feed, use_end in (("sip", True), ("iex", False)):
        rows: list[dict] = []
        page_token = None
        ok = True
        for _ in range(15):
            params: dict[str, str | int] = {
                "timeframe": "1Day",
                "start": start_str,
                "limit": 10000,
                "adjustment": "split",
                "feed": feed,
            }
            if use_end:
                params["end"] = end_utc
            if page_token:
                params["page_token"] = page_token
            try:
                r = requests.get(
                    f"{ALPACA_DATA_BASE}/stocks/{ticker}/bars",
                    headers=headers,
                    params=params,
                    timeout=15,
                )
                if r.status_code in (401, 403, 404):
                    ok = False
                    break
                r.raise_for_status()
                payload = r.json() or {}
            except Exception:
                ok = False
                break

            bars = payload.get("bars") or []
            for bar in bars:
                ts = bar.get("t")
                if not ts:
                    continue
                rows.append(
                    {
                        "Date": pd.Timestamp(str(ts)[:10]).tz_localize(None),
                        "Open": bar.get("o"),
                        "High": bar.get("h"),
                        "Low": bar.get("l"),
                        "Close": bar.get("c"),
                        "Volume": bar.get("v"),
                    }
                )
            page_token = payload.get("next_page_token")
            if not page_token:
                break

        if ok and rows:
            df = pd.DataFrame(rows).set_index("Date")
            for c in ["Open", "High", "Low", "Close", "Volume"]:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            df = df[~df.index.duplicated(keep="last")].sort_index()
            df = df.dropna(subset=["Open", "High", "Low", "Close"], how="any")
            if not df.empty:
                return df
    return pd.DataFrame()


@st.cache_data(ttl=60 * 60, show_spinner=False)
def stock_ohlcv(ticker: str) -> pd.DataFrame:
    """Daily OHLCV history for Level 4 charts.

    Prefer Alpaca split-adjusted bars when configured (avoids Streamlit Cloud
    Yahoo rate limits), then fall back to ``yf.download`` and ``Ticker.history``.
    """
    if alpaca_enabled() and _is_us_equity_symbol(ticker):
        alpaca_df = _alpaca_single_ohlcv(ticker, years=10)
        if not alpaca_df.empty:
            return alpaca_df

    def _normalise(raw: pd.DataFrame) -> pd.DataFrame:
        if raw is None or raw.empty:
            return pd.DataFrame()

        df = raw.copy()
        # yf.download can return a two-level column index even for one ticker.
        if isinstance(df.columns, pd.MultiIndex):
            # Usually level 0 is Price and level 1 is Ticker.
            if ticker in df.columns.get_level_values(-1):
                try:
                    df = df.xs(ticker, axis=1, level=-1, drop_level=True)
                except Exception:
                    pass
            if isinstance(df.columns, pd.MultiIndex):
                # If a single symbol still remains, collapse the redundant level.
                for level in range(df.columns.nlevels):
                    vals = df.columns.get_level_values(level)
                    if len(set(vals)) == 1:
                        try:
                            df.columns = df.columns.droplevel(level)
                            break
                        except Exception:
                            pass

        keep = [c for c in ["Open", "High", "Low", "Close", "Adj Close", "Volume"] if c in df.columns]
        if not {"Open", "High", "Low", "Close", "Volume"}.issubset(set(keep)):
            return pd.DataFrame()

        df = df[keep].copy()
        for c in keep:
            df[c] = pd.to_numeric(df[c], errors="coerce")

        df.index = pd.to_datetime(df.index)
        try:
            df.index = df.index.tz_localize(None)
        except TypeError:
            df.index = df.index.tz_convert(None)

        df = df[~df.index.duplicated(keep="last")].sort_index()
        return df.dropna(subset=["Open", "High", "Low", "Close"], how="any")

    # Try the same bulk-download route used elsewhere in the app first.
    for period in ("max", "10y", "5y"):
        try:
            raw = yf.download(
                ticker,
                period=period,
                interval="1d",
                auto_adjust=False,
                actions=False,
                progress=False,
                threads=False,
                group_by="column",
            )
            df = _normalise(raw)
            if not df.empty:
                return df
        except Exception:
            pass

    # Final fallback to Ticker.history.
    for period in ("10y", "5y", "2y"):
        try:
            raw = yf.Ticker(ticker).history(
                period=period,
                interval="1d",
                auto_adjust=False,
                actions=False,
            )
            df = _normalise(raw)
            if not df.empty:
                return df
        except Exception:
            pass

    return pd.DataFrame()


def _safe_num(val) -> float:
    try:
        x = float(val)
        return x if np.isfinite(x) else np.nan
    except Exception:
        return np.nan


def _safe_ratio(a, b) -> float:
    fa = _safe_num(a)
    fb = _safe_num(b)
    if not np.isfinite(fa) or not np.isfinite(fb) or fb == 0:
        return np.nan
    r = fa / fb
    return r if np.isfinite(r) else np.nan


def _ttm_from_quarterly_records(q_rows: list[dict], annual_rows: list[dict]) -> dict | None:
    """Build a TTM summary row from the latest 4 quarterly records when newer than latest annual."""
    if len(q_rows) < 4:
        return None
    last4 = q_rows[-4:]
    dts = [pd.to_datetime(r.get("as_of"), errors="coerce") for r in last4]
    if any(pd.isna(d) for d in dts):
        return None
    span_days = int((max(dts) - min(dts)).days)
    if span_days < 240 or span_days > 400:
        return None
    q_asof = pd.Timestamp(max(dts)).tz_localize(None)
    if annual_rows:
        a_dts = [pd.to_datetime(r.get("as_of"), errors="coerce") for r in annual_rows]
        a_dts = [pd.Timestamp(d).tz_localize(None) for d in a_dts if pd.notna(d)]
        if a_dts and q_asof <= max(a_dts) + pd.Timedelta(days=30):
            return None

    def _sum4(field: str) -> float:
        vals = [_safe_num(r.get(field)) for r in last4]
        return float(sum(vals)) if all(np.isfinite(v) for v in vals) else np.nan

    latest_q = last4[-1]
    rev = _sum4("revenue")
    gp = _sum4("gross_profit")
    op = _sum4("operating_income")
    ni = _sum4("net_income")
    cfo = _sum4("cfo")
    capex = _sum4("capex")
    fcf = (cfo - capex) if (np.isfinite(cfo) and np.isfinite(capex)) else _sum4("fcf")
    ebitda = _sum4("ebitda")
    debt = _safe_num(latest_q.get("gross_debt"))
    cash = _safe_num(latest_q.get("cash"))
    net_debt = _safe_num(latest_q.get("net_debt"))
    if not np.isfinite(net_debt) and np.isfinite(debt):
        net_debt = debt - (cash if np.isfinite(cash) else 0.0)
    assets = _safe_num(latest_q.get("total_assets"))

    return {
        "period": "TTM",
        "as_of": q_asof.date().isoformat(),
        "revenue": rev,
        "gross_profit": gp,
        "operating_income": op,
        "net_income": ni,
        "cfo": cfo,
        "capex": capex,
        "fcf": fcf,
        "ebitda": ebitda,
        "gross_debt": debt,
        "cash": cash,
        "net_debt": net_debt,
        "total_assets": assets,
    }


@st.cache_data(ttl=60 * 60 * 12, show_spinner=False)
def _ticker_financial_record(ticker: str) -> dict:
    """Return a ticker's normalized 5Y annual + quarterly financial record (offline store first, Yahoo fallback)."""
    fin_store = load_eod_store().get("financials") or {}
    rec = fin_store.get(ticker)
    if isinstance(rec, dict) and (rec.get("annual") or rec.get("quarterly")):
        return rec

    try:
        obj = yf.Ticker(ticker)
        extracted = extract_financials_from_yfinance(obj, fx_to_usd=1.0)
        if isinstance(extracted, dict) and (extracted.get("annual") or extracted.get("quarterly")):
            return extracted
    except Exception:
        pass
    return {}


@st.cache_data(ttl=60 * 60 * 12, show_spinner=False)
def cashflow_leverage_history(ticker: str) -> pd.DataFrame:
    """Five-year annual + latest TTM cash-flow and leverage history.

    Reads from the persisted weekly-rolling offline financials store
    (`data/ai_financials_history.json.gz`) first so Level 4 renders instantly
    and resists Yahoo throttling, falling back to live Yahoo statements when absent.
    """
    columns = [
        "As Of",
        "CFO",
        "Capex",
        "FCF",
        "CFO Margin",
        "Capex/CFO",
        "FCF Margin",
        "Gross Debt",
        "Net Debt",
        "Gross Debt/Assets",
        "Net Debt/EBITDA",
    ]
    empty = pd.DataFrame(columns=columns)
    rec = _ticker_financial_record(ticker)
    annual_rows = rec.get("annual") or []
    quarterly_rows = rec.get("quarterly") or []
    if not annual_rows and not quarterly_rows:
        return empty

    combined = list(annual_rows)
    ttm_row = _ttm_from_quarterly_records(quarterly_rows, annual_rows)
    if ttm_row is not None and np.isfinite(_safe_num(ttm_row.get("cfo"))) and np.isfinite(_safe_num(ttm_row.get("revenue"))):
        combined.append(ttm_row)

    rows: list[dict] = []
    for item in combined:
        dt = pd.to_datetime(item.get("as_of"), errors="coerce")
        if pd.isna(dt):
            continue
        rev = _safe_num(item.get("revenue"))
        cfo = _safe_num(item.get("cfo"))
        capex = _safe_num(item.get("capex"))
        fcf = _safe_num(item.get("fcf"))
        if not np.isfinite(fcf) and np.isfinite(cfo) and np.isfinite(capex):
            fcf = cfo - capex
        debt = _safe_num(item.get("gross_debt"))
        cash = _safe_num(item.get("cash"))
        net_debt = _safe_num(item.get("net_debt"))
        if not np.isfinite(net_debt) and np.isfinite(debt):
            net_debt = debt - (cash if np.isfinite(cash) else 0.0)
        assets = _safe_num(item.get("total_assets"))
        ebitda = _safe_num(item.get("ebitda"))
        rows.append(
            {
                "Period": str(item.get("period") or dt.year),
                "As Of": pd.Timestamp(dt).tz_localize(None),
                "CFO": cfo,
                "Capex": capex,
                "FCF": fcf,
                "CFO Margin": _safe_ratio(cfo, rev),
                "Capex/CFO": _safe_ratio(capex, cfo),
                "FCF Margin": _safe_ratio(fcf, rev),
                "Gross Debt": debt,
                "Net Debt": net_debt,
                "Gross Debt/Assets": _safe_ratio(debt, assets),
                "Net Debt/EBITDA": _safe_ratio(net_debt, ebitda),
            }
        )

    if not rows:
        return empty
    out = pd.DataFrame(rows).set_index("Period")
    for col in columns:
        if col not in out.columns:
            out[col] = np.nan
    return out[columns]


@st.cache_data(ttl=60 * 60 * 12, show_spinner=False)
def revenue_profitability_history(ticker: str, freq: str = "quarterly") -> pd.DataFrame:
    """Return Revenue, Gross Profit, Operating Income, and Margin history (quarterly or annual+TTM)."""
    columns = [
        "As Of",
        "Revenue",
        "Gross Profit",
        "Operating Income",
        "Net Income",
        "Gross Margin",
        "Operating Margin",
        "Net Margin",
    ]
    empty = pd.DataFrame(columns=columns)
    rec = _ticker_financial_record(ticker)
    annual_rows = rec.get("annual") or []
    quarterly_rows = rec.get("quarterly") or []

    if freq == "quarterly":
        source_rows = list(quarterly_rows)
    else:
        source_rows = list(annual_rows)
        ttm_row = _ttm_from_quarterly_records(quarterly_rows, annual_rows)
        if ttm_row is not None and np.isfinite(_safe_num(ttm_row.get("revenue"))):
            source_rows.append(ttm_row)

    if not source_rows:
        return empty

    rows: list[dict] = []
    for item in source_rows:
        dt = pd.to_datetime(item.get("as_of"), errors="coerce")
        if pd.isna(dt):
            continue
        rev = _safe_num(item.get("revenue"))
        gp = _safe_num(item.get("gross_profit"))
        op = _safe_num(item.get("operating_income"))
        ni = _safe_num(item.get("net_income"))
        rows.append(
            {
                "Period": str(item.get("period") or dt.year),
                "As Of": pd.Timestamp(dt).tz_localize(None),
                "Revenue": rev,
                "Gross Profit": gp,
                "Operating Income": op,
                "Net Income": ni,
                "Gross Margin": _safe_ratio(gp, rev),
                "Operating Margin": _safe_ratio(op, rev),
                "Net Margin": _safe_ratio(ni, rev),
            }
        )

    if not rows:
        return empty
    out = pd.DataFrame(rows).set_index("Period")
    for col in columns:
        if col not in out.columns:
            out[col] = np.nan
    return out[columns]


@st.cache_data(ttl=60 * 60 * 4, show_spinner=False)
def next_earnings_info(ticker: str) -> dict:
    """Return next upcoming earnings date, days remaining, and consensus EPS estimate."""
    today = datetime.now(ET).date()
    store = load_eod_store()
    meta_rec = (store.get("meta") or {}).get("tickers", {}).get(ticker, {})
    fin_rec = (store.get("financials") or {}).get(ticker, {})

    cand_date = fin_rec.get("next_earnings_date") or meta_rec.get("next_earnings_date")
    cand_est = fin_rec.get("next_earnings_estimate")
    if cand_est is None:
        cand_est = meta_rec.get("next_earnings_estimate")
    source = "EOD Store"

    parsed_d = None
    if cand_date:
        ts = pd.to_datetime(cand_date, errors="coerce")
        if pd.notna(ts) and pd.Timestamp(ts).date() >= today:
            parsed_d = pd.Timestamp(ts).date()

    # Live Yahoo calendar / earnings dates fallback if offline date is absent or already passed
    if parsed_d is None:
        try:
            cal = yf.Ticker(ticker).calendar
            if isinstance(cal, dict):
                ed_vals = cal.get("Earnings Date")
                if not isinstance(ed_vals, (list, tuple)):
                    ed_vals = [ed_vals] if ed_vals is not None else []
                future_ds = []
                for v in ed_vals:
                    ts = pd.to_datetime(v, errors="coerce")
                    if pd.notna(ts) and pd.Timestamp(ts).date() >= today:
                        future_ds.append(pd.Timestamp(ts).date())
                if future_ds:
                    parsed_d = min(future_ds)
                    source = "Yahoo Calendar"
                est = _safe_num(cal.get("Earnings Average"))
                if np.isfinite(est):
                    cand_est = float(est)
        except Exception:
            pass

    if parsed_d is None:
        ed = _earnings_dates(ticker)
        if ed is not None and not ed.empty:
            future_ds = []
            for idx_d in pd.to_datetime(ed.index, errors="coerce"):
                if pd.notna(idx_d):
                    d_val = pd.Timestamp(idx_d).date()
                    if d_val >= today:
                        future_ds.append(d_val)
            if future_ds:
                parsed_d = min(future_ds)
                source = "Yahoo Earnings"

    est_num = _safe_num(cand_est)
    return {
        "date": parsed_d.isoformat() if parsed_d is not None else None,
        "days_until": int((parsed_d - today).days) if parsed_d is not None else None,
        "eps_estimate": float(est_num) if np.isfinite(est_num) else None,
        "source": source if parsed_d is not None else None,
    }


@st.cache_data(ttl=60 * 30, show_spinner=False)
def sector_growth_valuation_table(tickers: tuple[str, ...]) -> pd.DataFrame:
    """Build an offline-first Valuation vs Growth summary table for sector scatter & peer comparison."""
    store = load_eod_store()
    meta_tickers = (store.get("meta") or {}).get("tickers", {}) if isinstance(store.get("meta"), dict) else {}
    eps_rev_df = store.get("eps_rev")
    fin_store = store.get("financials") or {}

    # Pre-index latest EPS consensus row per ticker from ai_eps_revision_snapshots.csv
    latest_eps_map: dict[str, dict] = {}
    if isinstance(eps_rev_df, pd.DataFrame) and not eps_rev_df.empty and "ticker" in eps_rev_df.columns:
        sorted_rev = eps_rev_df.sort_values("as_of")
        for sym, grp in sorted_rev.groupby("ticker"):
            last_row = grp.iloc[-1]
            latest_eps_map[str(sym)] = {
                "fy0": _safe_num(last_row.get("fy0_eps")),
                "fy1": _safe_num(last_row.get("fy1_eps")),
                "fy2": _safe_num(last_row.get("fy2_eps")),
            }

    rows: list[dict] = []
    for sym in tickers:
        m = meta_tickers.get(sym, {}) if isinstance(meta_tickers, dict) else {}
        fpe = _safe_num(m.get("forward_pe"))
        tpe = _safe_num(m.get("trailing_pe"))
        fps = _safe_num(m.get("forward_ps"))
        tps = _safe_num(m.get("trailing_ps"))
        mcap = _safe_num(m.get("market_cap"))
        fy1_yoy = _safe_num(m.get("fy1_eps_yoy"))
        fy2_yoy = _safe_num(m.get("fy2_eps_yoy"))
        rev_yoy = _safe_num(m.get("revenue_yoy"))
        gm = _safe_num(m.get("gross_margin"))
        om = _safe_num(m.get("operating_margin"))
        fcf_m = _safe_num(m.get("fcf_margin"))

        # Compute FY1/FY2 EPS YoY from eps_rev snapshots if not yet populated in meta
        if not np.isfinite(fy1_yoy) and sym in latest_eps_map:
            er = latest_eps_map[sym]
            if np.isfinite(er["fy0"]) and er["fy0"] > 0 and np.isfinite(er["fy1"]):
                fy1_yoy = (er["fy1"] - er["fy0"]) / er["fy0"]
        if not np.isfinite(fy2_yoy) and sym in latest_eps_map:
            er = latest_eps_map[sym]
            if np.isfinite(er["fy1"]) and er["fy1"] > 0 and np.isfinite(er["fy2"]):
                fy2_yoy = (er["fy2"] - er["fy1"]) / er["fy1"]

        # Derive rev_yoy / margins from offline financials if missing in meta
        if (not np.isfinite(rev_yoy) or not np.isfinite(gm)) and sym in fin_store:
            from store_schema import summarize_financial_kpis

            fk = summarize_financial_kpis(fin_store.get(sym))
            if not np.isfinite(rev_yoy):
                rev_yoy = _safe_num(fk.get("revenue_yoy"))
            if not np.isfinite(gm):
                gm = _safe_num(fk.get("gross_margin"))
            if not np.isfinite(om):
                om = _safe_num(fk.get("operating_margin"))
            if not np.isfinite(fcf_m):
                fcf_m = _safe_num(fk.get("fcf_margin"))

        peg = (fpe / (fy1_yoy * 100.0)) if (np.isfinite(fpe) and fpe > 0 and np.isfinite(fy1_yoy) and fy1_yoy > 0.01) else np.nan
        rows.append(
            {
                "Ticker": sym,
                "Name": m.get("long_name") or NAME_MAP.get(sym, sym),
                "Market Cap": mcap,
                "Forward P/E": fpe,
                "Trailing P/E": tpe,
                "Forward P/S": fps,
                "Trailing P/S": tps,
                "FY1 EPS YoY": fy1_yoy,
                "FY2 EPS YoY": fy2_yoy,
                "PEG (Fwd)": peg,
                "Revenue YoY": rev_yoy,
                "Gross Margin": gm,
                "Operating Margin": om,
                "FCF Margin": fcf_m,
            }
        )

    return pd.DataFrame(rows)


def _offline_trailing_pe_series(ticker: str, store: dict) -> pd.Series:
    """Fast offline-only daily Trailing P/E reconstruction from EOD store (zero live HTTP calls)."""
    stocks_adj = store.get("stocks_adj")
    if not isinstance(stocks_adj, pd.DataFrame) or stocks_adj.empty or ticker not in stocks_adj.columns:
        return pd.Series(dtype=float)
    px = pd.to_numeric(stocks_adj[ticker], errors="coerce").dropna().sort_index()
    px = px[px > 0]
    if px.empty:
        return pd.Series(dtype=float)

    anc = ((store.get("val_anchors") or {}).get(ticker) or {}).get("pe_ttm") or []
    pts: dict[pd.Timestamp, float] = {}
    for pair in anc:
        if isinstance(pair, (list, tuple)) and len(pair) >= 2:
            dt = pd.to_datetime(pair[0], errors="coerce")
            val = _safe_num(pair[1])
            if pd.notna(dt) and np.isfinite(val) and 0 < val <= 1000.0:
                pts[pd.Timestamp(dt).tz_localize(None)] = float(val)

    # Overlay latest current trailing P/E from offline meta
    meta_t = ((store.get("meta") or {}).get("tickers") or {}).get(ticker) or {}
    cur_pe = _safe_num(meta_t.get("trailing_pe"))
    if np.isfinite(cur_pe) and 0 < cur_pe <= 1000.0:
        pts[pd.Timestamp(px.index[-1]).tz_localize(None)] = float(cur_pe)

    if len(pts) < 2:
        return pd.Series(dtype=float)

    idx = pd.DatetimeIndex(px.index).tz_localize(None)
    px = pd.Series(px.values, index=idx)
    eps_at_anchor = pd.Series(index=idx, dtype=float)
    for dt_k, pe_v in sorted(pts.items()):
        sub = px.loc[px.index <= dt_k]
        if sub.empty:
            continue
        dt_use = sub.index[-1]
        p_use = float(sub.iloc[-1])
        if p_use > 0 and pe_v > 0:
            eps_at_anchor.loc[dt_use] = p_use / pe_v

    implied_eps = eps_at_anchor.ffill()
    pe_daily = (px / implied_eps).replace([np.inf, -np.inf], np.nan).dropna()
    return pe_daily[(pe_daily > 0) & (pe_daily <= 1000.0)]


def _horizon_start_target(end_dt: pd.Timestamp, horizon: str) -> pd.Timestamp | None:
    if horizon == "YTD":
        return pd.Timestamp(year=end_dt.year - 1, month=12, day=31)
    if horizon == "1M":
        return end_dt - pd.DateOffset(months=1)
    if horizon == "3M":
        return end_dt - pd.DateOffset(months=3)
    if horizon == "6M":
        return end_dt - pd.DateOffset(months=6)
    if horizon == "1Y":
        return end_dt - pd.DateOffset(years=1)
    if horizon == "3Y":
        return end_dt - pd.DateOffset(years=3)
    if horizon == "5Y":
        return end_dt - pd.DateOffset(years=5)
    return None


def decompose_price_return_from_series(
    price_series: pd.Series,
    pe_series: pd.Series,
    horizon: str,
) -> dict | None:
    """Decompose total price return into additive EPS growth vs P/E multiple expansion.

    Uses split-adjusted price ``P`` and split-invariant ``Trailing P/E`` so
    implied split-adjusted TTM EPS ``E = P / PE`` satisfies
    ``P1 / P0 = (E1 / E0) * (PE1 / PE0)`` exactly even across stock splits.
    Additive contributions use exact log-return proportional scaling so
    ``eps_contrib + pe_contrib == total_return``.
    """
    if price_series is None or pe_series is None or price_series.empty or pe_series.empty:
        return None
    px = pd.to_numeric(price_series, errors="coerce").dropna()
    pe = pd.to_numeric(pe_series, errors="coerce").dropna()
    px.index = pd.to_datetime(px.index, errors="coerce").tz_localize(None)
    pe.index = pd.to_datetime(pe.index, errors="coerce").tz_localize(None)
    df = pd.concat([px.rename("P"), pe.rename("PE")], axis=1).dropna().sort_index()
    df = df[(df["P"] > 0) & (df["PE"] > 0) & (df["PE"] <= 1000.0)]
    if len(df) < 15:
        return None

    end_dt = df.index[-1]
    target = _horizon_start_target(end_dt, horizon)
    if target is None:
        start_row = df.iloc[0]
        start_dt = df.index[0]
    else:
        # Ensure we actually have valuation history near the requested horizon start
        max_gap_days = 45 if horizon in {"1M", "3M", "6M", "YTD"} else 75
        if df.index[0] > target + pd.Timedelta(days=max_gap_days):
            return None
        before = df.loc[df.index <= target]
        if not before.empty:
            start_row = before.iloc[-1]
            start_dt = before.index[-1]
        else:
            start_row = df.iloc[0]
            start_dt = df.index[0]

    if (end_dt - start_dt).days < 15:
        return None

    p0, pe0 = float(start_row["P"]), float(start_row["PE"])
    p1, pe1 = float(df["P"].iloc[-1]), float(df["PE"].iloc[-1])
    eps0, eps1 = p0 / pe0, p1 / pe1
    if eps0 <= 0 or eps1 <= 0:
        return None

    total_ret = p1 / p0 - 1.0
    eps_chg = eps1 / eps0 - 1.0
    pe_chg = pe1 / pe0 - 1.0

    ln_p = float(np.log(p1 / p0))
    ln_eps = float(np.log(eps1 / eps0))
    ln_pe = float(np.log(pe1 / pe0))

    if abs(ln_p) > 1e-6:
        eps_contrib = total_ret * (ln_eps / ln_p)
        pe_contrib = total_ret * (ln_pe / ln_p)
    else:
        eps_contrib = eps_chg
        pe_contrib = total_ret - eps_contrib

    if eps_contrib > 0.01 and pe_contrib > 0.01:
        driver = "戴维斯双击"
    elif eps_contrib < -0.01 and pe_contrib < -0.01:
        driver = "戴维斯双杀"
    elif abs(eps_contrib) >= abs(pe_contrib):
        driver = "盈利驱动" if eps_contrib >= 0 else "盈利拖累"
    else:
        driver = "估值扩张" if pe_contrib >= 0 else "估值压缩"

    return {
        "Horizon": horizon,
        "Start Date": start_dt.strftime("%Y-%m-%d"),
        "End Date": end_dt.strftime("%Y-%m-%d"),
        "Total Return": total_ret,
        "EPS Contrib": eps_contrib,
        "PE Contrib": pe_contrib,
        "EPS Change": eps_chg,
        "PE Change": pe_chg,
        "PE Start": pe0,
        "PE End": pe1,
        "Driver": driver,
    }


def stock_return_decomposition_horizons(
    ticker: str,
    horizons: tuple[str, ...] = ("YTD", "1Y", "3Y", "5Y"),
    *,
    price_series: pd.Series | None = None,
    valuations: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute multi-horizon EPS vs P/E return decomposition for one stock."""
    store = load_eod_store()
    if price_series is None or price_series.empty:
        stocks_adj = store.get("stocks_adj")
        if isinstance(stocks_adj, pd.DataFrame) and ticker in stocks_adj.columns:
            price_series = stocks_adj[ticker]
    pe_series = (
        valuations["Trailing P/E"]
        if (valuations is not None and not valuations.empty and "Trailing P/E" in valuations.columns)
        else _offline_trailing_pe_series(ticker, store)
    )
    rows = []
    for h in horizons:
        rec = decompose_price_return_from_series(price_series, pe_series, h)
        if rec is not None:
            rec["Ticker"] = ticker
            rows.append(rec)
    return pd.DataFrame(rows)


@st.cache_data(ttl=60 * 30, show_spinner=False)
def sector_return_decomposition(
    tickers: tuple[str, ...],
    horizon: str = "1Y",
) -> pd.DataFrame:
    """Compute offline-first EPS vs P/E price return attribution across a list of tickers."""
    store = load_eod_store()
    stocks_adj = store.get("stocks_adj")
    if not isinstance(stocks_adj, pd.DataFrame) or stocks_adj.empty:
        return pd.DataFrame()
    rows = []
    for sym in tickers:
        if sym not in stocks_adj.columns:
            continue
        pe_s = _offline_trailing_pe_series(sym, store)
        rec = decompose_price_return_from_series(stocks_adj[sym], pe_s, horizon)
        if rec is not None:
            rec["Ticker"] = sym
            rec["Name"] = NAME_MAP.get(sym, sym)
            rows.append(rec)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("Total Return", ascending=False).reset_index(drop=True)


@st.cache_data(ttl=60 * 60 * 6, show_spinner=False)
def valuation_history(ticker: str) -> pd.DataFrame:
    """Reconstruct multi-year daily Trailing/Forward P/E and Trailing/Forward P/S series.

    Data hierarchy (free & stable):
      1. Offline multi-year anchors (`data/ai_valuation_anchors.json.gz`, harvested
         daily via Finnhub `/stock/metric` quarterly series + Yahoo valuation measures).
      2. Runtime Finnhub `/stock/metric` and Yahoo `get_valuation_measures` (monthly/quarterly)
         fallback when offline anchors are absent.
      3. Price-driven daily reconstruction between periodic anchors (holding implied
         per-share earnings/sales constant between snapshots), overlaid with exact daily
         persisted readings from `data/ai_valuation_daily_snapshots.csv` and latest
         current multiples from `data/ai_universe_meta.json`.
    """
    cols = ["Trailing P/E", "Forward P/E", "Trailing P/S", "Forward P/S"]
    empty = pd.DataFrame(columns=cols)

    store = load_eod_store()
    anchors_rec = (store.get("val_anchors") or {}).get(ticker) or {}
    meta_rec = ((store.get("meta") or {}).get("tickers") or {}).get(ticker) or {}
    val_daily = store.get("val_daily")

    # Gather anchor dictionaries {Timestamp -> float}
    anchors_map: dict[str, dict[pd.Timestamp, float]] = {
        "Trailing P/E": {},
        "Forward P/E": {},
        "Trailing P/S": {},
        "Forward P/S": {},
    }

    def _ingest_pairs(target: str, pairs, *, cap: float) -> None:
        for item in pairs or []:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            dt = pd.to_datetime(item[0], errors="coerce")
            try:
                val = float(item[1])
            except Exception:
                val = np.nan
            if pd.notna(dt) and np.isfinite(val) and 0 < val <= cap:
                anchors_map[target][pd.Timestamp(dt).tz_localize(None).normalize()] = val

    _ingest_pairs("Trailing P/E", anchors_rec.get("pe_ttm"), cap=500.0)
    _ingest_pairs("Forward P/E", anchors_rec.get("pe_fwd"), cap=500.0)
    _ingest_pairs("Trailing P/S", anchors_rec.get("ps_ttm"), cap=200.0)

    # Runtime Finnhub fallback if offline quarterly anchors aren't present yet
    if (not anchors_map["Trailing P/E"] or not anchors_map["Trailing P/S"]) and finnhub_enabled() and _is_us_equity_symbol(ticker):
        try:
            r = requests.get(
                f"{FINNHUB_BASE}/stock/metric",
                params={"symbol": ticker, "metric": "all", "token": _finnhub_key()},
                timeout=10,
            )
            if r.ok:
                payload = r.json() or {}
                sroot = payload.get("series") or {}
                for freq_k in ("quarterly", "annual"):
                    bucket = sroot.get(freq_k) or {}
                    for src_k, dst_k, cap_v in (("pe", "Trailing P/E", 500.0), ("ps", "Trailing P/S", 200.0)):
                        if not anchors_map[dst_k]:
                            for row in bucket.get(src_k) or []:
                                dt = pd.to_datetime(row.get("period"), errors="coerce")
                                try:
                                    val = float(row.get("v"))
                                except Exception:
                                    val = np.nan
                                if pd.notna(dt) and np.isfinite(val) and 0 < val <= cap_v:
                                    anchors_map[dst_k][pd.Timestamp(dt).tz_localize(None).normalize()] = val
        except Exception:
            pass

    # Runtime Yahoo valuation measures fallback (for Forward P/E or missing TTM anchors)
    if not anchors_map["Forward P/E"] or not anchors_map["Trailing P/E"] or not anchors_map["Trailing P/S"]:
        for freq_opt in ("monthly", "quarterly"):
            try:
                table = yf.Ticker(ticker).get_valuation_measures(freq=freq_opt, periods=None)
                if isinstance(table, pd.DataFrame) and not table.empty:
                    today = pd.Timestamp.today().normalize()
                    for col in table.columns:
                        dt = today if str(col).lower() == "current" else pd.to_datetime(str(col), errors="coerce")
                        if pd.isna(dt):
                            continue
                        norm_dt = pd.Timestamp(dt).tz_localize(None).normalize()
                        for y_lbl, dst_k, cap_v in (
                            ("Trailing P/E", "Trailing P/E", 500.0),
                            ("Forward P/E", "Forward P/E", 500.0),
                            ("Price/Sales", "Trailing P/S", 200.0),
                        ):
                            if y_lbl in table.index and norm_dt not in anchors_map[dst_k]:
                                try:
                                    v = float(table.loc[y_lbl, col])
                                    if np.isfinite(v) and 0 < v <= cap_v:
                                        anchors_map[dst_k][norm_dt] = v
                                except Exception:
                                    pass
                    break
            except Exception:
                continue

    # Load daily close series (prefer stock_ohlcv, fall back to offline EOD closes)
    close = pd.Series(dtype=float)
    ohlcv = stock_ohlcv(ticker)
    if ohlcv is not None and not ohlcv.empty and "Close" in ohlcv.columns:
        close = pd.to_numeric(ohlcv["Close"], errors="coerce").dropna().sort_index()
    if close.empty:
        reg_df = store.get("stocks_reg")
        if reg_df is not None and not reg_df.empty and ticker in reg_df.columns:
            close = pd.to_numeric(reg_df[ticker], errors="coerce").dropna().sort_index()

    if close.empty:
        return empty

    close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
    close = close[~close.index.duplicated(keep="last")].sort_index()
    latest_trade_dt = close.index[-1]

    # Seed latest current snapshot from ai_universe_meta.json as newest anchor
    for meta_k, dst_k, cap_v in (
        ("trailing_pe", "Trailing P/E", 500.0),
        ("forward_pe", "Forward P/E", 500.0),
        ("trailing_ps", "Trailing P/S", 200.0),
        ("forward_ps", "Forward P/S", 200.0),
    ):
        raw_v = meta_rec.get(meta_k)
        try:
            v = float(raw_v) if raw_v is not None else np.nan
            if np.isfinite(v) and 0 < v <= cap_v:
                anchors_map[dst_k][latest_trade_dt] = v
        except Exception:
            pass

    # Supplement sparse Trailing P/E anchors using reported quarterly TTM EPS
    # (already persisted offline for 56/56 tickers) so every profitable company
    # gets a full multi-year Trailing P/E curve and 5-year mean line.
    if len(anchors_map["Trailing P/E"]) < 4:
        try:
            eh = eps_history(ticker)
            if eh is not None and not eh.empty and "TTM EPS" in eh.columns:
                ttm_eps = pd.to_numeric(eh["TTM EPS"], errors="coerce").dropna()
                for dt_e, eps_val in ttm_eps.items():
                    if not np.isfinite(eps_val) or eps_val <= 0:
                        continue
                    norm_e = pd.Timestamp(dt_e).tz_localize(None).normalize()
                    elig = close.loc[close.index <= norm_e]
                    if elig.empty:
                        continue
                    pe_est = float(elig.iloc[-1]) / float(eps_val)
                    if 0 < pe_est <= 500.0 and norm_e not in anchors_map["Trailing P/E"]:
                        anchors_map["Trailing P/E"][norm_e] = pe_est
        except Exception:
            pass

    result = pd.DataFrame(index=close.index, columns=cols, dtype=float)

    for measure, cap_v in (
        ("Trailing P/E", 500.0),
        ("Forward P/E", 500.0),
        ("Trailing P/S", 200.0),
    ):
        pts = anchors_map[measure]
        if not pts:
            continue
        denominator_events = pd.Series(index=close.index, dtype=float)
        for dt, multiple in sorted(pts.items()):
            eligible = close.loc[close.index <= dt]
            if eligible.empty or not np.isfinite(multiple) or multiple <= 0:
                continue
            trade_dt = eligible.index[-1]
            px = float(eligible.iloc[-1])
            if px > 0:
                denominator_events.loc[trade_dt] = px / float(multiple)

        denominator = denominator_events.ffill()
        daily_mult = close / denominator
        result[measure] = daily_mult.where((daily_mult > 0) & (daily_mult <= cap_v) & np.isfinite(daily_mult))

    # Overlay true daily persisted snapshots (especially important for Forward P/E & Forward P/S)
    if isinstance(val_daily, pd.DataFrame) and not val_daily.empty and "ticker" in val_daily.columns:
        sub = val_daily[val_daily["ticker"] == ticker].copy()
        if not sub.empty:
            for _, row in sub.iterrows():
                dt = pd.Timestamp(row["as_of"]).normalize()
                if dt not in result.index:
                    # Snap to nearest prior trading day
                    elig = result.index[result.index <= dt]
                    if len(elig) == 0:
                        continue
                    dt = elig[-1]
                for src_c, dst_c, cap_v in (
                    ("trailing_pe", "Trailing P/E", 500.0),
                    ("forward_pe", "Forward P/E", 500.0),
                    ("trailing_ps", "Trailing P/S", 200.0),
                    ("forward_ps", "Forward P/S", 200.0),
                ):
                    if src_c in row and pd.notna(row[src_c]):
                        try:
                            v = float(row[src_c])
                            if np.isfinite(v) and 0 < v <= cap_v:
                                result.loc[dt, dst_c] = v
                        except Exception:
                            pass

    # Ensure latest Forward P/S snapshot is present on latest trading day even on day 1
    if latest_trade_dt in anchors_map["Forward P/S"]:
        result.loc[latest_trade_dt, "Forward P/S"] = anchors_map["Forward P/S"][latest_trade_dt]

    result = result.dropna(how="all")
    return result


@st.cache_data(ttl=60 * 60 * 6, show_spinner=False)
def _earnings_dates(ticker: str) -> pd.DataFrame:
    """Shared cached Yahoo earnings dates table used by EPS and upcoming-events views."""
    try:
        earnings = yf.Ticker(ticker).get_earnings_dates(limit=100)
        return earnings if isinstance(earnings, pd.DataFrame) else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=60 * 60 * 12, show_spinner=False)
def eps_history(ticker: str) -> pd.DataFrame:
    """Historical reported quarterly EPS and rolling 4-quarter TTM EPS.

    Combines live Yahoo earnings history with offline persisted earnings dates
    from `data/ai_valuation_anchors.json.gz` so EPS and earnings-release markers
    stay available even if Yahoo rate-limits Streamlit Cloud.
    """
    raw_pairs: dict[pd.Timestamp, float | None] = {}

    # 1. Seed from offline persisted earnings release dates
    anchors_rec = (load_eod_store().get("val_anchors") or {}).get(ticker) or {}
    for item in anchors_rec.get("earnings_dates") or []:
        if isinstance(item, (list, tuple)) and len(item) >= 1 and item[0]:
            dt = pd.to_datetime(item[0], errors="coerce")
            if pd.notna(dt):
                val = None
                if len(item) >= 2 and item[1] is not None:
                    try:
                        v = float(item[1])
                        val = v if np.isfinite(v) else None
                    except Exception:
                        val = None
                raw_pairs[pd.Timestamp(dt).tz_localize(None).normalize()] = val

    # 2. Enrich / overwrite with live Yahoo earnings history when available
    earnings = _earnings_dates(ticker)
    if earnings is not None and not earnings.empty:
        df = earnings.copy()
        df.index = pd.to_datetime(df.index)
        try:
            df.index = df.index.tz_localize(None)
        except TypeError:
            df.index = df.index.tz_convert(None)

        reported_col = next((c for c in ["Reported EPS", "reportedEPS", "epsActual"] if c in df.columns), None)
        if reported_col is not None:
            eps_live = pd.to_numeric(df[reported_col], errors="coerce").dropna().sort_index()
            for dt, val in eps_live.items():
                raw_pairs[pd.Timestamp(dt).normalize()] = float(val)

    if not raw_pairs:
        return pd.DataFrame(columns=["Quarterly EPS", "TTM EPS"])

    # Deduplicate near-duplicate announcement timestamps within 35 days.
    dedup_dates: list[pd.Timestamp] = []
    dedup_vals: list[float] = []
    for dt in sorted(raw_pairs.keys()):
        val = raw_pairs[dt]
        val_f = float(val) if val is not None else np.nan
        if dedup_dates and (dt - dedup_dates[-1]).days < 35:
            if np.isfinite(val_f) or not np.isfinite(dedup_vals[-1]):
                dedup_dates[-1] = dt
                dedup_vals[-1] = val_f
        else:
            dedup_dates.append(dt)
            dedup_vals.append(val_f)

    out = pd.DataFrame({"Quarterly EPS": dedup_vals}, index=pd.DatetimeIndex(dedup_dates))
    valid_eps = out["Quarterly EPS"].dropna()
    if len(valid_eps) >= 4:
        ttm = valid_eps.rolling(4, min_periods=4).sum()
        out["TTM EPS"] = ttm.reindex(out.index)
    else:
        out["TTM EPS"] = np.nan
    return out


@st.cache_data(ttl=60 * 60 * 6, show_spinner=False)
def eps_revision_trend(ticker: str) -> pd.DataFrame:
    """Consensus annual EPS trend (FY1 & FY2) combining persisted daily snapshots + live Yahoo eps_trend."""
    columns = ["FY1 EPS", "FY2 EPS"]
    frames: list[pd.DataFrame] = []

    # 1. Persisted daily EPS consensus snapshots (grows over time via GitHub Actions)
    eps_rev_store = load_eod_store().get("eps_rev")
    if isinstance(eps_rev_store, pd.DataFrame) and not eps_rev_store.empty and "ticker" in eps_rev_store.columns:
        sub = eps_rev_store[eps_rev_store["ticker"] == ticker].copy()
        if not sub.empty:
            sub = sub.rename(columns={"as_of": "Date", "fy1_eps": "FY1 EPS", "fy2_eps": "FY2 EPS"})
            sub["Date"] = pd.to_datetime(sub["Date"], errors="coerce").dt.tz_localize(None).dt.normalize()
            sub = sub.dropna(subset=["Date"]).set_index("Date")
            for c in columns:
                sub[c] = pd.to_numeric(sub[c], errors="coerce") if c in sub.columns else np.nan
            frames.append(sub[columns])

    # 2. Live Yahoo point-in-time consensus (90/60/30/7d ago + current)
    try:
        trend = yf.Ticker(ticker).get_eps_trend()
    except Exception:
        trend = None

    if trend is not None and not trend.empty:
        annual_rows = {"0y": "FY1 EPS", "+1y": "FY2 EPS"}
        available = {k: v for k, v in annual_rows.items() if k in trend.index}
        if available:
            offsets = [
                ("90daysAgo", 90),
                ("60daysAgo", 60),
                ("30daysAgo", 30),
                ("7daysAgo", 7),
                ("current", 0),
            ]
            today = pd.Timestamp.today().normalize()
            rows = []
            for field, days in offsets:
                row = {"Date": today - pd.Timedelta(days=days)}
                for src_row, label in available.items():
                    value = trend.loc[src_row, field] if field in trend.columns else np.nan
                    try:
                        value = float(value)
                        row[label] = value if np.isfinite(value) else np.nan
                    except Exception:
                        row[label] = np.nan
                rows.append(row)
            live_df = pd.DataFrame(rows).set_index("Date")
            for c in columns:
                if c not in live_df.columns:
                    live_df[c] = np.nan
            frames.append(live_df[columns])

    if not frames:
        return pd.DataFrame(columns=columns)

    merged = pd.concat(frames).sort_index()
    merged = merged[~merged.index.duplicated(keep="last")]
    return merged[columns].dropna(how="all")


@st.cache_data(ttl=60 * 60 * 6, show_spinner=False)
def eps_consensus_context(ticker: str) -> dict:
    """Return FY0 base EPS, analyst revision counts (Yahoo), and rating summary (Finnhub)."""
    out: dict = {
        "fy0_eps": None,
        "fy1_analysts": None,
        "fy2_analysts": None,
        "fy1_up30": None,
        "fy1_down30": None,
        "fy2_up30": None,
        "fy2_down30": None,
        "finnhub_rec": None,
    }

    # Check offline snapshot first for fy0_eps
    eps_rev_store = load_eod_store().get("eps_rev")
    if isinstance(eps_rev_store, pd.DataFrame) and not eps_rev_store.empty and "ticker" in eps_rev_store.columns:
        sub = eps_rev_store[eps_rev_store["ticker"] == ticker].dropna(subset=["fy0_eps"]) if "fy0_eps" in eps_rev_store.columns else pd.DataFrame()
        if not sub.empty:
            try:
                v = float(sub.sort_values("as_of")["fy0_eps"].iloc[-1])
                if np.isfinite(v):
                    out["fy0_eps"] = v
            except Exception:
                pass

    try:
        obj = yf.Ticker(ticker)
        ee = obj.earnings_estimate
        if isinstance(ee, pd.DataFrame) and not ee.empty:
            if "0y" in ee.index:
                if "yearAgoEps" in ee.columns and pd.notna(ee.loc["0y", "yearAgoEps"]):
                    v = float(ee.loc["0y", "yearAgoEps"])
                    if np.isfinite(v):
                        out["fy0_eps"] = v
                if "numberOfAnalysts" in ee.columns and pd.notna(ee.loc["0y", "numberOfAnalysts"]):
                    out["fy1_analysts"] = int(float(ee.loc["0y", "numberOfAnalysts"]))
            if "+1y" in ee.index and "numberOfAnalysts" in ee.columns and pd.notna(ee.loc["+1y", "numberOfAnalysts"]):
                out["fy2_analysts"] = int(float(ee.loc["+1y", "numberOfAnalysts"]))
    except Exception:
        pass

    try:
        revs = yf.Ticker(ticker).get_eps_revisions()
        if isinstance(revs, pd.DataFrame) and not revs.empty:
            for y_row, prefix in (("0y", "fy1"), ("+1y", "fy2")):
                if y_row in revs.index:
                    if "upLast30days" in revs.columns and pd.notna(revs.loc[y_row, "upLast30days"]):
                        out[f"{prefix}_up30"] = int(float(revs.loc[y_row, "upLast30days"]))
                    if "downLast30days" in revs.columns and pd.notna(revs.loc[y_row, "downLast30days"]):
                        out[f"{prefix}_down30"] = int(float(revs.loc[y_row, "downLast30days"]))
    except Exception:
        pass

    # Enrich with Finnhub free analyst recommendation trends (/stock/recommendation)
    if finnhub_enabled() and _is_us_equity_symbol(ticker):
        try:
            r = requests.get(
                f"{FINNHUB_BASE}/stock/recommendation",
                params={"symbol": ticker, "token": _finnhub_key()},
                timeout=8,
            )
            if r.ok:
                arr = r.json()
                if isinstance(arr, list) and arr:
                    latest_rec = arr[0]
                    if isinstance(latest_rec, dict):
                        buy = int(latest_rec.get("strongBuy", 0) or 0) + int(latest_rec.get("buy", 0) or 0)
                        hold = int(latest_rec.get("hold", 0) or 0)
                        sell = int(latest_rec.get("sell", 0) or 0) + int(latest_rec.get("strongSell", 0) or 0)
                        if buy + hold + sell > 0:
                            out["finnhub_rec"] = {
                                "period": latest_rec.get("period"),
                                "buy": buy,
                                "hold": hold,
                                "sell": sell,
                            }
        except Exception:
            pass

    return out


@st.cache_data(ttl=60 * 30, show_spinner=False)
def company_event_snapshot(ticker: str) -> dict[str, list[dict]]:
    """Return recent company activity/news and publicly scheduled upcoming events.

    This intentionally avoids guessing. Recent items come from Yahoo Finance news,
    prioritising conference/event/earnings/product-related headlines when available.
    Upcoming items are drawn from announced future-event headlines, Yahoo's earnings
    dates and company calendar fields. Missing coverage is returned as an empty list.
    """
    obj = yf.Ticker(ticker)
    now = pd.Timestamp.now(tz=ET)
    recent: list[dict] = []
    upcoming: list[dict] = []

    # ----- Yahoo news: robust to old/new yfinance response shapes -----
    news_items = []
    try:
        news_items = obj.get_news(count=40, tab="news") or []
    except Exception:
        try:
            news_items = obj.news or []
        except Exception:
            news_items = []

    activity_kw = (
        "conference", "summit", "keynote", "fireside", "investor", "event",
        "presentation", "expo", "forum", "earnings", "launch", "unveil",
        "gtc", "computex", "ces", "analyst day", "capital markets day",
    )
    future_kw = (
        "will participate", "to participate", "will present", "to present",
        "will speak", "to speak", "upcoming", "scheduled", "conference",
        "investor day", "analyst day", "earnings call",
    )

    parsed_news: list[dict] = []
    for raw in news_items:
        if not isinstance(raw, dict):
            continue
        content = raw.get("content") if isinstance(raw.get("content"), dict) else raw
        title = content.get("title") or raw.get("title")
        if not title:
            continue

        source = None
        provider = content.get("provider")
        if isinstance(provider, dict):
            source = provider.get("displayName") or provider.get("name")
        source = source or content.get("publisher") or raw.get("publisher") or "Yahoo Finance"

        url = None
        for candidate in (content.get("canonicalUrl"), content.get("clickThroughUrl")):
            if isinstance(candidate, dict) and candidate.get("url"):
                url = candidate.get("url")
                break
        url = url or content.get("link") or raw.get("link")

        published = content.get("pubDate") or content.get("displayTime") or raw.get("providerPublishTime")
        dt = pd.NaT
        if isinstance(published, (int, float)) and published:
            try:
                dt = pd.to_datetime(published, unit="s", utc=True).tz_convert(ET)
            except Exception:
                dt = pd.NaT
        elif published:
            try:
                dt = pd.to_datetime(published, utc=True).tz_convert(ET)
            except Exception:
                dt = pd.NaT

        parsed_news.append({
            "title": str(title),
            "source": str(source),
            "url": url,
            "dt": dt,
        })

    parsed_news.sort(
        key=lambda x: x["dt"].timestamp() if pd.notna(x["dt"]) else 0,
        reverse=True,
    )

    # Prefer event-like items; fill remaining slots with latest company news.
    activity_items = [x for x in parsed_news if any(k in x["title"].lower() for k in activity_kw)]
    chosen = activity_items[:5]
    if len(chosen) < 5:
        seen = {x["title"] for x in chosen}
        chosen.extend([x for x in parsed_news if x["title"] not in seen][: 5 - len(chosen)])

    for item in chosen:
        dt = item["dt"]
        recent.append({
            "date": dt.strftime("%Y-%m-%d") if pd.notna(dt) else "—",
            "title": item["title"],
            "source": item["source"],
            "url": item["url"],
        })

    # Announced future conference / presentation headlines from Yahoo news.
    for item in parsed_news:
        title_lower = item["title"].lower()
        if any(k in title_lower for k in future_kw):
            upcoming.append({
                "date": "待定/见公告",
                "sort_date": "9998-12-31",
                "title": item["title"],
                "detail": f"【公告动态】{item['source']}",
                "url": item["url"],
            })
        if len(upcoming) >= 2:
            break

    # Targeted Google News RSS lookup for upcoming company keynotes / investor days / conferences (last 21 days)
    try:
        company_nm = NAME_MAP.get(ticker, ticker)
        q_str = (
            f'"{company_nm}" ("investor day" OR "analyst day" OR "keynote" OR "to present at" '
            f'OR "will participate" OR "developer conference" OR "annual summit") when:21d'
        )
        rss_url = f"https://news.google.com/rss/search?q={quote_plus(q_str)}&hl=en-US&gl=US&ceid=US:en"
        r_rss = requests.get(rss_url, timeout=5, headers={"User-Agent": "Mozilla/5.0"})
        if r_rss.ok:
            root_xml = ET_XML.fromstring(r_rss.content)
            seen_rss = {x["title"].lower() for x in upcoming}
            added_rss = 0
            for node in root_xml.findall(".//item")[:8]:
                t_raw = (node.findtext("title") or "").strip()
                if not t_raw or t_raw.lower() in seen_rss:
                    continue
                t_low = t_raw.lower()
                if not any(
                    kw in t_low
                    for kw in (
                        "investor day", "analyst day", "keynote", "conference", "summit",
                        "present", "participate", "gtc", "build", "ignite", "re:invent",
                        "wwdc", "connect", "dreamforce", "computex", "ces", "forum",
                    )
                ):
                    continue
                src_n = node.find("source")
                src_txt = (src_n.text if src_n is not None and src_n.text else "Google News").strip()
                lnk = (node.findtext("link") or "").strip() or None
                upcoming.append({
                    "date": "近期公告",
                    "sort_date": (now + pd.Timedelta(days=14)).strftime("%Y-%m-%d"),
                    "title": t_raw,
                    "detail": f"【近期活动公告】{src_txt}",
                    "url": lnk,
                })
                seen_rss.add(t_raw.lower())
                added_rss += 1
                if added_rss >= 2:
                    break
    except Exception:
        pass

    # Confirmed next earnings date (offline-first with consensus EPS estimate)
    earn_info = next_earnings_info(ticker)
    if earn_info.get("date"):
        est_txt = f" · 市场一致预期 EPS ${earn_info['eps_estimate']:.2f}" if earn_info.get("eps_estimate") is not None else ""
        days_txt = f"（还有 {earn_info['days_until']} 天）" if earn_info.get("days_until") is not None else ""
        upcoming.append({
            "date": earn_info["date"],
            "sort_date": earn_info["date"],
            "title": f"财报发布 / Earnings{days_txt}",
            "detail": f"【官方财报】{earn_info.get('source') or 'Yahoo Calendar'}{est_txt}",
            "url": None,
        })

    # Company calendar fields such as ex-dividend date or dividend date.
    try:
        cal = obj.calendar
    except Exception:
        cal = None

    def _calendar_items(calendar_obj):
        if calendar_obj is None:
            return []
        if isinstance(calendar_obj, dict):
            return list(calendar_obj.items())
        if isinstance(calendar_obj, pd.DataFrame) and not calendar_obj.empty:
            if calendar_obj.shape[1] == 1:
                return list(calendar_obj.iloc[:, 0].items())
            if calendar_obj.shape[0] == 1:
                return list(calendar_obj.iloc[0].items())
        return []

    label_map = {
        "Ex-Dividend Date": "除息日 / Ex-Dividend",
        "Dividend Date": "股息支付日 / Dividend",
    }

    for key, value in _calendar_items(cal):
        if str(key) not in label_map:
            continue
        vals = value if isinstance(value, (list, tuple)) else [value]
        for val in vals:
            try:
                dt = pd.to_datetime(val, utc=True, errors="coerce")
            except Exception:
                dt = pd.NaT
            if pd.isna(dt):
                continue
            dt_et = dt.tz_convert(ET)
            if dt_et >= now - pd.Timedelta(hours=6):
                d_iso = dt_et.strftime("%Y-%m-%d")
                upcoming.append({
                    "date": d_iso,
                    "sort_date": d_iso,
                    "title": label_map[str(key)],
                    "detail": "【公司日历】Yahoo Finance",
                    "url": None,
                })

    # Curated company-hosted flagship events & major industry conferences where this company has a key role
    try:
        from company_conferences import upcoming_company_conferences

        conf_items = upcoming_company_conferences(ticker, ref_date=now.date(), horizon_months=10, max_items=5)
        upcoming.extend(conf_items)
    except Exception:
        pass

    # De-duplicate by (date, title), then order chronologically by sort_date.
    dedup = {}
    for item in upcoming:
        dedup[(item.get("date"), item.get("title"))] = item
    upcoming = list(dedup.values())
    upcoming.sort(
        key=lambda x: (
            x.get("date") in {None, "待定/见公告"},
            x.get("sort_date") or x.get("date") or "9999-12-31",
            0 if "财报" in str(x.get("title", "")) else (1 if "公司主场" in str(x.get("detail", "")) else 2),
        )
    )

    return {"recent": recent[:5], "upcoming": upcoming[:8]}


# -----------------------------------------------------------------------------
# Cross-company latest news feed (Google News RSS aggregator)
# -----------------------------------------------------------------------------

_NEWS_PRIORITY_SOURCES = {
    "reuters", "bloomberg", "the wall street journal", "wsj", "financial times",
    "cnbc", "marketwatch", "barron's", "associated press", "ap news", "the verge",
    "techcrunch", "fortune", "business insider", "yahoo finance", "investing.com",
}

_NEWS_IMPORTANT_KEYWORDS = (
    "earnings", "revenue", "profit", "guidance", "forecast", "outlook", "eps",
    "acquisition", "acquire", "merger", "deal", "partnership", "contract", "order",
    "launch", "unveil", "approval", "fda", "trial", "antitrust", "regulator",
    "investigation", "probe", "lawsuit", "settlement", "recall", "ban", "tariff",
    "export", "downgrade", "upgrade", "price target", "buyback", "dividend",
    "layoff", "cuts jobs", "ceo", "cfo", "resign", "appoint", "conference",
    "investor day", "capital markets day", "data center", "ai", "artificial intelligence",
)

_POSITIVE_NEWS_KEYWORDS = (
    "beat", "beats", "surge", "surges", "jump", "jumps", "rise", "rises", "gain", "gains",
    "raise guidance", "raises guidance", "upgrade", "upgraded", "approval", "approved",
    "record revenue", "record profit", "strong demand", "wins contract", "wins order",
    "partnership", "expands", "launches", "buyback", "dividend increase", "outperform",
)

_NEGATIVE_NEWS_KEYWORDS = (
    "miss", "misses", "fall", "falls", "drop", "drops", "slump", "slumps", "cut guidance",
    "cuts guidance", "downgrade", "downgraded", "warning", "weak demand", "lawsuit", "probe",
    "investigation", "recall", "delay", "delays", "ban", "antitrust", "layoff", "cuts jobs",
    "loss", "losses", "fraud", "breach", "outage", "reject", "rejected", "underperform",
)

_NEWS_ALIASES = {
    "NVDA": ("nvidia",),
    "AMD": ("advanced micro devices", "amd"),
    "AVGO": ("broadcom",),
    "MRVL": ("marvell",),
    "ARM": ("arm holdings", "arm ltd", "arm chip"),
    "INTC": ("intel",),
    "MU": ("micron",),
    "SNDK": ("sandisk", "san disk"),
    "WDC": ("western digital",),
    "SKHY": ("sk hynix", "skhynix"),
    "TSM": ("taiwan semiconductor", "tsmc"),
    "AMAT": ("applied materials",),
    "LRCX": ("lam research",),
    "KLAC": ("kla corp", "kla corporation"),
    "ANET": ("arista networks", "arista"),
    "COHR": ("coherent corp", "coherent"),
    "LITE": ("lumentum",),
    "DELL": ("dell technologies", "dell"),
    "HPE": ("hewlett packard enterprise",),
    "SMCI": ("super micro computer", "supermicro"),
    "VRT": ("vertiv",),
    "ETN": ("eaton",),
    "CEG": ("constellation energy",),
    "VST": ("vistra",),
    "GEV": ("ge vernova",),
    "NRG": ("nrg energy",),
    "BE": ("bloom energy",),
    "EQIX": ("equinix",),
    "DLR": ("digital realty",),
    "MSFT": ("microsoft",),
    "AMZN": ("amazon", "aws"),
    "GOOGL": ("alphabet", "google"),
    "ORCL": ("oracle",),
    "PLTR": ("palantir",),
    "NOW": ("servicenow",),
    "CRM": ("salesforce",),
    "SNOW": ("snowflake",),
    "DDOG": ("datadog",),
    "MDB": ("mongodb",),
    "ESTC": ("elastic nv", "elastic search", "elastic n.v."),
    "GTLB": ("gitlab",),
    "PANW": ("palo alto networks",),
    "CRWD": ("crowdstrike",),
    "ZS": ("zscaler",),
    "AAPL": ("apple",),
    "META": ("meta platforms", "meta ai", "facebook"),
    "QCOM": ("qualcomm",),
    "TSLA": ("tesla",),
    "MBLY": ("mobileye",),
    "TER": ("teradyne",),
    "ISRG": ("intuitive surgical",),
    "JPM": ("jpmorgan", "jp morgan"),
    "V": ("visa inc", "visa card", "visa payments"),
    "MA": ("mastercard",),
    "GE": ("ge aerospace", "general electric aerospace"),
    "LLY": ("eli lilly", "lilly"),
}


_AMBIGUOUS_TICKERS = {"ARM", "NOW", "TER", "BE", "GE", "MA", "MU", "V", "ZS", "DELL"}


def _normalise_news_title(title: str) -> str:
    text = html_lib.unescape(str(title or "")).strip()
    text = re.sub(r"\s+", " ", text)
    return text


def _strip_news_publisher_suffix(title: str) -> str:
    text = _normalise_news_title(title)
    return re.sub(r"\s+-\s+[^-]{2,60}$", "", text).strip()


def _has_word(text: str, phrase: str) -> bool:
    return bool(re.search(rf"\b{re.escape(phrase.strip().lower())}\b", text))


def _headline_sentiment(title: str) -> str:
    text = _strip_news_publisher_suffix(title).lower()
    pos = sum(1 for kw in _POSITIVE_NEWS_KEYWORDS if _has_word(text, kw))
    neg = sum(1 for kw in _NEGATIVE_NEWS_KEYWORDS if _has_word(text, kw))
    if pos > neg:
        return "正面"
    if neg > pos:
        return "负面"
    return "中性"


def _news_importance(title: str, source: str) -> int:
    text = _strip_news_publisher_suffix(title).lower()
    src = str(source or "").lower()
    score = 0
    if any(s in src for s in _NEWS_PRIORITY_SOURCES):
        score += 2
    kw_hits = sum(1 for kw in _NEWS_IMPORTANT_KEYWORDS if _has_word(text, kw))
    score += min(3, kw_hits)
    # Headlines carrying explicit market-moving language get an additional point.
    if any(_has_word(text, kw) for kw in _POSITIVE_NEWS_KEYWORDS + _NEGATIVE_NEWS_KEYWORDS):
        score += 1
    return score


def _news_importance_label(score: int) -> str:
    if score >= 4:
        return "高"
    if score >= 2:
        return "中"
    return "低"


def _news_event_type(title: str) -> str:
    text = _strip_news_publisher_suffix(title).lower()
    buckets = [
        ("财报 / 指引", ("earnings", "revenue", "profit", "eps", "guidance", "forecast", "outlook")),
        ("产品 / 技术", ("launch", "unveil", "product", "chip", "gpu", "platform", "software", "model", "technology")),
        ("AI Capex / 数据中心", ("data center", "datacenter", "capex", "ai infrastructure", "gpu cluster", "cloud capacity")),
        ("M&A", ("acquisition", "acquire", "merger", "takeover", "buyout")),
        ("合作 / 订单", ("partnership", "partner", "contract", "order", "deal", "supplier", "customer")),
        ("监管 / 法律", ("regulator", "antitrust", "investigation", "probe", "lawsuit", "settlement", "ban", "recall", "fda", "approval", "trial")),
        ("分析师评级", ("upgrade", "downgrade", "price target", "outperform", "underperform", "overweight", "underweight")),
        ("管理层", ("ceo", "cfo", "chief executive", "chief financial", "resign", "appoint", "management")),
        ("资本回报 / 融资", ("buyback", "repurchase", "dividend", "offering", "bond", "debt", "financing")),
        ("宏观 / 贸易政策", ("tariff", "export", "sanction", "trade restriction", "china", "rate cut", "interest rate")),
        ("会议 / Investor Event", ("conference", "investor day", "capital markets day", "fireside", "keynote", "presentation")),
    ]
    for label, keywords in buckets:
        if any(_has_word(text, keyword) for keyword in keywords):
            return label
    return "其他"


def _aliases_for_ticker(ticker: str, name: str) -> tuple[str, ...]:
    aliases = list(_NEWS_ALIASES.get(ticker, ()))
    name_clean = re.sub(r"\b(inc\.?|corp\.?|corporation|plc|ltd\.?|holdings?|technologies)\b", "", str(name), flags=re.I)
    name_clean = re.sub(r"\s+", " ", name_clean).strip().lower()
    if len(name_clean) >= 4:
        aliases.append(name_clean)
    if len(ticker) >= 3 and ticker.upper() not in _AMBIGUOUS_TICKERS:
        aliases.append(ticker.lower())
    # Preserve order while deduplicating.
    return tuple(dict.fromkeys(a.strip().lower() for a in aliases if a and a.strip()))


def _parse_google_news_sector(sector: str, members: tuple[tuple[str, str], ...], lookback_days: int) -> list[dict]:
    # One RSS request per sector keeps the dashboard responsive and avoids dozens
    # of individual company requests. Google News is used only as an aggregator;
    # the source field below preserves the original publisher shown by Google.
    terms = []
    for ticker, name in members:
        # Company names are more reliable than raw tickers in news search.
        # Short/generic tickers such as ARM/NOW/V/MA create noisy matches.
        terms.append(f'"{name}"')
    query = " OR ".join(terms) + f" when:{max(1, int(lookback_days))}d"

    try:
        r = requests.get(
            "https://news.google.com/rss/search",
            params={"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=12,
        )
        r.raise_for_status()
        root = ET_XML.fromstring(r.content)
    except Exception:
        return []

    alias_patterns = {
        ticker: re.compile(
            r"\b(?:" + "|".join(re.escape(a) for a in _aliases_for_ticker(ticker, name)) + r")\b",
            flags=re.I,
        )
        for ticker, name in members
        if _aliases_for_ticker(ticker, name)
    }
    cashtag_patterns = {
        ticker: re.compile(rf"(?:\$|\()({re.escape(ticker)})(?:\b|\))")
        for ticker, _ in members
    }
    now_utc = pd.Timestamp.now(tz="UTC")
    cutoff = now_utc - pd.Timedelta(days=lookback_days)
    out: list[dict] = []

    for item in root.findall(".//item"):
        title = _normalise_news_title(item.findtext("title") or "")
        if not title:
            continue
        link = (item.findtext("link") or "").strip()
        description_raw = re.sub(r"<[^>]+>", " ", item.findtext("description") or "")
        description = _normalise_news_title(description_raw)
        source_node = item.find("source")
        source = _normalise_news_title(source_node.text if source_node is not None else "") or "Google News"
        pub_raw = item.findtext("pubDate")
        try:
            dt = pd.Timestamp(parsedate_to_datetime(pub_raw)).tz_convert("UTC")
        except Exception:
            dt = pd.NaT
        if pd.notna(dt) and dt < cutoff:
            continue

        haystack_raw = f"{_strip_news_publisher_suffix(title)} {description}"
        related = []
        for ticker, _ in members:
            pat = alias_patterns.get(ticker)
            if (pat and pat.search(haystack_raw)) or cashtag_patterns[ticker].search(haystack_raw):
                related.append(ticker)

        if not related:
            continue

        score = _news_importance(title, source)
        out.append({
            "published": dt,
            "source": source,
            "title": title,
            "sentiment": _headline_sentiment(title),
            "event_type": _news_event_type(title),
            "companies": related,
            "sector": sector,
            "url": link,
            "importance": score,
            "importance_label": _news_importance_label(score),
        })

    return out


@st.cache_data(ttl=60 * 30, show_spinner=False)
def company_news_feed(
    sectors: tuple[tuple[str, tuple[tuple[str, str], ...]], ...],
    lookback_days: int = 7,
) -> pd.DataFrame:
    """Latest cross-company news from public publisher headlines via Google News RSS.

    Returns a deduplicated, newest-first table. Sentiment is a transparent
    headline-keyword classifier intended for triage only, not an investment signal.
    """
    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(sectors)))) as pool:
        futures = {
            pool.submit(_parse_google_news_sector, sector, members, lookback_days): sector
            for sector, members in sectors
        }
        for future in as_completed(futures):
            try:
                rows.extend(future.result() or [])
            except Exception:
                continue

    if not rows:
        return pd.DataFrame(
            columns=["published", "source", "title", "sentiment", "event_type", "companies", "sector", "url", "importance", "importance_label"]
        )

    # Merge duplicate syndicated headlines (stripping trailing publisher names)
    # and union their company tags.
    merged: dict[str, dict] = {}
    for row in rows:
        core = _strip_news_publisher_suffix(str(row.get("title", "")))
        key = re.sub(r"[^a-z0-9]+", " ", core.lower()).strip()
        if not key:
            continue
        if key not in merged:
            merged[key] = row.copy()
            merged[key]["companies"] = set(row.get("companies", []))
        else:
            merged[key]["companies"].update(row.get("companies", []))
            # Prefer higher importance (e.g. primary publisher) and newest timestamp.
            old_imp = int(merged[key].get("importance", 0))
            new_imp = int(row.get("importance", 0))
            old_dt = merged[key].get("published")
            new_dt = row.get("published")
            if new_imp > old_imp or (
                new_imp == old_imp and pd.notna(new_dt) and (pd.isna(old_dt) or new_dt > old_dt)
            ):
                if pd.notna(new_dt):
                    merged[key]["published"] = new_dt
                if row.get("url"):
                    merged[key]["url"] = row.get("url")
                if row.get("source"):
                    merged[key]["source"] = row.get("source")
                merged[key]["title"] = row.get("title")
            merged[key]["importance"] = max(old_imp, new_imp)
            merged[key]["importance_label"] = _news_importance_label(merged[key]["importance"])

    clean_rows = []
    for row in merged.values():
        row = row.copy()
        row["companies"] = ", ".join(sorted(row.get("companies", set())))
        clean_rows.append(row)

    df = pd.DataFrame(clean_rows)
    if df.empty:
        return df
    df["published"] = pd.to_datetime(df["published"], utc=True, errors="coerce")
    df = df.sort_values(["published", "importance"], ascending=[False, False], na_position="last")
    return df.reset_index(drop=True)


def clear_single_stock_caches() -> None:
    """Clear all Level 4 single-stock analytics caches."""
    for fn in (
        stock_ohlcv,
        valuation_history,
        eps_history,
        _earnings_dates,
        eps_revision_trend,
        eps_consensus_context,
        company_event_snapshot,
        _ticker_financial_record,
        cashflow_leverage_history,
        revenue_profitability_history,
        next_earnings_info,
    ):
        try:
            fn.clear()
        except Exception:
            pass


def clear_all_market_caches() -> None:
    """Clear all EOD store, quote, price, market-cap, fundamental, and Level 4 caches."""
    for fn in (
        load_eod_store,
        download_history,
        download_regular_closes,
        download_volume_history,
        market_caps,
        fundamentals_for,
        sector_growth_valuation_table,
        sector_return_decomposition,
        yahoo_latest,
        alpaca_snapshots,
        finnhub_quotes,
        twelve_data_quotes,
    ):
        try:
            fn.clear()
        except Exception:
            pass
    clear_single_stock_caches()

