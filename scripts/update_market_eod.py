from __future__ import annotations

import gzip
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ALL_TICKERS, NAME_MAP, SECTORS  # noqa: E402
from store_schema import (  # noqa: E402
    DATA_DIR,
    EOD_BENCHMARKS_PATH as BENCHMARKS_PATH,
    EOD_EPS_REVISION_PATH as EPS_REVISION_PATH,
    EOD_FINANCIALS_PATH as FINANCIALS_PATH,
    EOD_META_PATH as META_PATH,
    EOD_SNAPSHOTS_PATH as SNAPSHOTS_PATH,
    EOD_STOCKS_ADJ_PATH as STOCKS_ADJ_PATH,
    EOD_STOCKS_REG_PATH as STOCKS_REG_PATH,
    EOD_STOCKS_VOL_PATH as STOCKS_VOL_PATH,
    EOD_VALUATION_ANCHORS_PATH as VALUATION_ANCHORS_PATH,
    EOD_VALUATION_DAILY_PATH as VALUATION_DAILY_PATH,
    derive_ps_anchors_from_financials,
    extract_financials_from_yfinance,
    summarize_financial_kpis,
    write_store_manifest,
)

HISTORY_START = "2020-06-01"
BENCHMARK_TICKERS = [
    "^DJI",
    "^GSPC",
    "^IXIC",
    "^NDX",
    "IWD",
    "IWF",
    "^NBI",
    "^BKX",
    "^TNX",
    "^VIX",
    "BTC-USD",
    "GC=F",
    "BZ=F",
    "HG=F",
    "DX-Y.NYB",
]

ALPACA_DATA_BASE = "https://data.alpaca.markets/v2"
FINNHUB_BASE = "https://finnhub.io/api/v1"


def _alpaca_headers() -> dict[str, str] | None:
    key = os.getenv("ALPACA_API_KEY", "").strip()
    secret = os.getenv("ALPACA_API_SECRET", "").strip()
    if not key or not secret:
        return None
    return {
        "APCA-API-KEY-ID": key,
        "APCA-API-SECRET-KEY": secret,
        "Accept": "application/json",
    }


def _finnhub_key() -> str | None:
    key = os.getenv("FINNHUB_API_KEY", "").strip()
    return key or None


def _finite(val: Any) -> float | None:
    try:
        x = float(val)
        return x if np.isfinite(x) else None
    except Exception:
        return None


def _load_existing_frame(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, index_col=0)
        df.index = pd.to_datetime(df.index, errors="coerce").tz_localize(None)
        df = df[~df.index.isna()].sort_index()
        return df[~df.index.duplicated(keep="last")]
    except Exception:
        return pd.DataFrame()


def _merge_frames(old: pd.DataFrame, new: pd.DataFrame, *, keep_tail_days: int | None = None) -> pd.DataFrame:
    if old.empty and new.empty:
        return pd.DataFrame()
    if old.empty:
        out = new.copy()
    elif new.empty:
        out = old.copy()
    else:
        # Preserve historical columns/rows while updating with newer non-null observations.
        out = new.combine_first(old)
    out.index = pd.to_datetime(out.index, errors="coerce").tz_localize(None)
    out = out[~out.index.isna()].sort_index()
    out = out[~out.index.duplicated(keep="last")]
    if keep_tail_days is not None and not out.empty:
        cutoff = out.index.max() - pd.Timedelta(days=keep_tail_days)
        out = out.loc[out.index >= cutoff]
    return out


def _save_frame(df: pd.DataFrame, path: Path) -> None:
    if df.empty:
        return
    out = df.copy().sort_index()
    out.index.name = "Date"
    out.index = pd.to_datetime(out.index).strftime("%Y-%m-%d")
    out.round(6).to_csv(path, compression="gzip")


def fetch_alpaca_bars(
    tickers: list[str],
    *,
    start: str,
    adjustment: str = "all",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch daily close & volume matrices from Alpaca Market Data API v2.

    Tries consolidated SIP feed for completed bars (>20 min old) first, then
    gracefully falls back to IEX feed if the account plan rejects SIP.
    """
    headers = _alpaca_headers()
    if not headers or not tickers:
        return pd.DataFrame(), pd.DataFrame()

    # Keep end 20 minutes in the past so Alpaca free Basic plan can query SIP
    # completed daily bars without triggering real-time SIP entitlement errors.
    end_iso = (datetime.now(timezone.utc) - timedelta(minutes=20)).strftime("%Y-%m-%dT%H:%M:%SZ")

    def _query(feed: str) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]], bool]:
        close_map: dict[str, dict[str, float]] = {}
        vol_map: dict[str, dict[str, float]] = {}
        chunk_size = 40
        for i in range(0, len(tickers), chunk_size):
            chunk = tickers[i : i + chunk_size]
            page_token = None
            while True:
                params: dict[str, Any] = {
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
                        timeout=30,
                    )
                    if r.status_code in (401, 403, 422):
                        return {}, {}, False
                    r.raise_for_status()
                    payload = r.json()
                except Exception as exc:
                    print(f"WARN Alpaca bars ({feed}, {adjustment}): {exc}")
                    return close_map, vol_map, bool(close_map)

                bars = payload.get("bars") or {}
                for sym, rows in bars.items():
                    c_dict = close_map.setdefault(sym, {})
                    v_dict = vol_map.setdefault(sym, {})
                    for bar in rows or []:
                        ts = str(bar.get("t", ""))[:10]
                        c_val = _finite(bar.get("c"))
                        v_val = _finite(bar.get("v"))
                        if ts and c_val is not None:
                            c_dict[ts] = c_val
                        if ts and v_val is not None:
                            v_dict[ts] = v_val

                page_token = payload.get("next_page_token")
                if not page_token:
                    break
        return close_map, vol_map, bool(close_map)

    close_map, vol_map, ok = _query("sip")
    if not ok:
        close_map, vol_map, ok = _query("iex")
    if not ok:
        return pd.DataFrame(), pd.DataFrame()

    close_df = pd.DataFrame({sym: pd.Series(vals, dtype=float) for sym, vals in close_map.items()})
    vol_df = pd.DataFrame({sym: pd.Series(vals, dtype=float) for sym, vals in vol_map.items()})
    for df in (close_df, vol_df):
        if not df.empty:
            df.index = pd.to_datetime(df.index, errors="coerce").tz_localize(None)
            df.sort_index(inplace=True)
    return close_df, vol_df


def fetch_yahoo_bulk(
    tickers: list[str],
    *,
    start: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fetch Adj Close, unadjusted Close, and Volume from Yahoo Finance."""
    if not tickers:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    try:
        data = yf.download(
            tickers,
            start=start,
            interval="1d",
            auto_adjust=False,
            progress=False,
            group_by="column",
            threads=True,
        )
    except Exception as exc:
        print(f"WARN Yahoo bulk download failed: {exc}")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    if data is None or data.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    def _extract(field: str, fallback: str | None = None) -> pd.DataFrame:
        if isinstance(data.columns, pd.MultiIndex):
            lvl0 = data.columns.get_level_values(0)
            col = field if field in lvl0 else (fallback if fallback and fallback in lvl0 else None)
            if not col:
                return pd.DataFrame()
            frame = data[col].copy()
        else:
            col = field if field in data.columns else (fallback if fallback and fallback in data.columns else None)
            if not col:
                return pd.DataFrame()
            frame = data[[col]].rename(columns={col: tickers[0]})
        if isinstance(frame, pd.Series):
            frame = frame.to_frame(name=tickers[0])
        frame.index = pd.to_datetime(frame.index, errors="coerce").tz_localize(None)
        return frame[~frame.index.isna()].sort_index()

    return _extract("Adj Close", "Close"), _extract("Close"), _extract("Volume")


def fetch_finnhub_quote(ticker: str, api_key: str) -> dict[str, Any]:
    try:
        r = requests.get(
            f"{FINNHUB_BASE}/quote",
            params={"symbol": ticker, "token": api_key},
            timeout=10,
        )
        r.raise_for_status()
        payload = r.json()
        c = _finite(payload.get("c"))
        pc = _finite(payload.get("pc"))
        t = payload.get("t")
        dt_str = (
            datetime.fromtimestamp(int(t), tz=timezone.utc).date().isoformat()
            if isinstance(t, (int, float)) and t > 0
            else None
        )
        if c is not None and c > 0:
            return {"close": c, "prev_close": pc, "date": dt_str}
    except Exception:
        pass
    return {}


def fetch_fx_rates_to_usd(currencies: set[str]) -> dict[str, float]:
    """Return USD-per-currency divisors ({CCY}=X = units of CCY per 1 USD) via Yahoo."""
    needed = sorted({c.strip().upper() for c in currencies if c and c.strip().upper() != "USD"})
    if not needed:
        return {}
    fx_tickers = [f"{ccy}=X" for ccy in needed]
    rates: dict[str, float] = {}
    try:
        data = yf.download(
            fx_tickers,
            period="5d",
            interval="1d",
            auto_adjust=False,
            progress=False,
            group_by="column",
            threads=False,
        )
        if data is not None and not data.empty:
            closes = data["Close"] if isinstance(data.columns, pd.MultiIndex) else data[["Close"]].rename(columns={"Close": fx_tickers[0]})
            if isinstance(closes, pd.Series):
                closes = closes.to_frame(name=fx_tickers[0])
            for ccy in needed:
                sym = f"{ccy}=X"
                if sym in closes.columns:
                    s = pd.to_numeric(closes[sym], errors="coerce").dropna()
                    if not s.empty and float(s.iloc[-1]) > 0:
                        rates[ccy] = float(s.iloc[-1])
    except Exception as exc:
        print(f"WARN FX lookup failed for {needed}: {exc}")
    return rates


def _finnhub_get_json(path: str, params: dict[str, Any]) -> dict[str, Any]:
    for attempt in range(4):
        try:
            r = requests.get(f"{FINNHUB_BASE}{path}", params=params, timeout=10)
            if r.status_code == 429:
                time.sleep(4.0 * (attempt + 1))
                continue
            if r.ok:
                payload = r.json()
                return payload if isinstance(payload, dict) else {}
            return {}
        except Exception:
            if attempt < 3:
                time.sleep(0.5)
    return {}


def fetch_finnhub_profiles(tickers: list[str], api_key: str) -> tuple[dict[str, dict[str, Any]], dict[str, float]]:
    """Fetch Finnhub /stock/profile2 for all tickers and convert non-USD market caps to USD."""
    raw_profiles: dict[str, dict[str, Any]] = {}
    non_usd_ccys: set[str] = set()
    for t in tickers:
        prof = _finnhub_get_json("/stock/profile2", {"symbol": t, "token": api_key})
        if prof:
            raw_profiles[t] = prof
            ccy = str(prof.get("currency") or "USD").strip().upper()
            if ccy and ccy != "USD":
                non_usd_ccys.add(ccy)
        time.sleep(0.08)

    fx_rates = fetch_fx_rates_to_usd(non_usd_ccys)
    if non_usd_ccys:
        print(f"Finnhub non-USD profile currencies detected: {sorted(non_usd_ccys)}, FX rates (CCY/USD): {fx_rates}")

    out: dict[str, dict[str, Any]] = {}
    for t, prof in raw_profiles.items():
        ccy = str(prof.get("currency") or "USD").strip().upper() or "USD"
        mc_m = _finite(prof.get("marketCapitalization"))
        usd_mcap = None
        if mc_m is not None and mc_m > 0:
            if ccy == "USD":
                usd_mcap = mc_m * 1e6
            elif ccy in fx_rates and fx_rates[ccy] > 0:
                usd_mcap = (mc_m * 1e6) / fx_rates[ccy]
        out[t] = {
            "market_cap_usd": usd_mcap,
            "profile_currency": ccy,
            "name": str(prof["name"]).strip() if prof.get("name") else None,
        }
    return out, fx_rates


def _merge_anchor_pairs(
    existing: list[list[Any]] | None,
    fresh: list[tuple[str, float]],
    *,
    max_val: float = 2000.0,
) -> list[list[Any]]:
    merged: dict[str, float] = {}
    for item in existing or []:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            val = _finite(item[1])
            if item[0] and val is not None and 0 < val <= max_val:
                merged[str(item[0])[:10]] = round(float(val), 4)
    for dt_str, val in fresh:
        v = _finite(val)
        if dt_str and v is not None and 0 < v <= max_val:
            merged[str(dt_str)[:10]] = round(float(v), 4)
    return [[d, merged[d]] for d in sorted(merged.keys())]


def _merge_earnings_dates(
    existing: list[list[Any]] | None,
    fresh: list[tuple[str, float | None]],
) -> list[list[Any]]:
    raw: dict[str, float | None] = {}
    for item in existing or []:
        if isinstance(item, (list, tuple)) and len(item) >= 1 and item[0]:
            val = _finite(item[1]) if len(item) >= 2 else None
            raw[str(item[0])[:10]] = round(float(val), 4) if val is not None else None
    for dt_str, val in fresh:
        if dt_str:
            v = _finite(val)
            dkey = str(dt_str)[:10]
            if dkey not in raw or (v is not None and raw[dkey] is None):
                raw[dkey] = round(float(v), 4) if v is not None else None

    # Deduplicate near-duplicate earnings announcements within 35 days.
    dedup: list[list[Any]] = []
    for dkey in sorted(raw.keys()):
        try:
            dt_cur = pd.Timestamp(dkey)
        except Exception:
            continue
        if dedup and (dt_cur - pd.Timestamp(dedup[-1][0])).days < 35:
            # Prefer entry that has reported EPS value.
            if raw[dkey] is not None or dedup[-1][1] is None:
                dedup[-1] = [dkey, raw[dkey]]
        else:
            dedup.append([dkey, raw[dkey]])
    return dedup


def _extract_finnhub_series(metric_payload: dict[str, Any], key: str, *, max_val: float) -> list[tuple[str, float]]:
    series_root = metric_payload.get("series") if isinstance(metric_payload, dict) else None
    if not isinstance(series_root, dict):
        return []
    out: list[tuple[str, float]] = []
    for freq_key in ("quarterly", "annual"):
        bucket = series_root.get(freq_key)
        if not isinstance(bucket, dict):
            continue
        items = bucket.get(key)
        if not isinstance(items, list):
            continue
        for row in items:
            if not isinstance(row, dict):
                continue
            period = row.get("period")
            val = _finite(row.get("v"))
            if period and val is not None and 0 < val <= max_val:
                out.append((str(period)[:10], float(val)))
        if freq_key == "quarterly" and len(out) >= 8:
            break
    return out


def _financials_need_refresh(prev_fin: dict[str, Any] | None, *, force: bool = False, max_age_days: int = 7) -> bool:
    if force or not isinstance(prev_fin, dict):
        return True
    if not prev_fin.get("annual") and not prev_fin.get("quarterly"):
        return True
    ref = prev_fin.get("refreshed_at")
    if not ref:
        return True
    try:
        ref_d = datetime.strptime(str(ref)[:10], "%Y-%m-%d").date()
        today_d = datetime.now(timezone.utc).date()
        if (today_d - ref_d).days >= max_age_days:
            return True
        # Also refresh once a previously scheduled earnings date has passed
        ned = prev_fin.get("next_earnings_date")
        if ned:
            ned_d = datetime.strptime(str(ned)[:10], "%Y-%m-%d").date()
            if ned_d < today_d:
                return True
        return False
    except Exception:
        return True


def fetch_ticker_fundamentals(
    ticker: str,
    *,
    finnhub_key: str | None,
    finnhub_profile: dict[str, Any] | None,
    fx_rates: dict[str, float],
    prev_meta: dict[str, Any],
    prev_anchors: dict[str, Any],
    prev_financials: dict[str, Any],
    force_financials: bool = False,
) -> tuple[str, dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    """Fetch USD market cap, 4 valuation multiples, multi-year anchors, earnings dates, and rolling 5Y financials."""
    mcap = None
    trailing_pe = None
    fwd_pe = None
    trailing_ps = None
    fwd_ps = None
    name = None
    profile_ccy = "USD"
    source_parts: list[str] = []

    pe_ttm_fresh: list[tuple[str, float]] = []
    pe_fwd_fresh: list[tuple[str, float]] = []
    ps_ttm_fresh: list[tuple[str, float]] = []
    earnings_fresh: list[tuple[str, float | None]] = []

    if finnhub_profile:
        profile_ccy = finnhub_profile.get("profile_currency") or "USD"
        if finnhub_profile.get("market_cap_usd") is not None:
            mcap = float(finnhub_profile["market_cap_usd"])
            source_parts.append("finnhub" if profile_ccy == "USD" else f"finnhub_fx_{profile_ccy}")
        if finnhub_profile.get("name"):
            name = finnhub_profile["name"]

    # Finnhub /stock/metric returns BOTH current multiples AND 5-10y quarterly series in 1 call!
    if finnhub_key:
        metric_payload = _finnhub_get_json("/stock/metric", {"symbol": ticker, "metric": "all", "token": finnhub_key})
        metric = metric_payload.get("metric") if isinstance(metric_payload, dict) else None
        if isinstance(metric, dict):
            tpe_fh = _finite(metric.get("peTTM")) or _finite(metric.get("peBasicExclExtraTTM")) or _finite(metric.get("peNormalizedAnnual"))
            if tpe_fh is not None and 0 < tpe_fh < 2000:
                trailing_pe = tpe_fh
            fpe_fh = _finite(metric.get("forwardPE"))
            if fpe_fh is not None and 0 < fpe_fh < 2000:
                fwd_pe = fpe_fh
            tps_fh = _finite(metric.get("psTTM")) or _finite(metric.get("psAnnual"))
            if tps_fh is not None and 0 < tps_fh < 500:
                trailing_ps = tps_fh
            if any(x is not None for x in (trailing_pe, fwd_pe, trailing_ps)) and "finnhub" not in source_parts:
                source_parts.append("finnhub")

        pe_ttm_fresh.extend(_extract_finnhub_series(metric_payload, "pe", max_val=1000.0))
        ps_ttm_fresh.extend(_extract_finnhub_series(metric_payload, "ps", max_val=300.0))

    # Yahoo: compute Forward P/S from revenue_estimate, fill missing multiples,
    # and harvest historical Forward P/E snapshots + earnings release dates.
    try:
        obj = yf.Ticker(ticker)
        if mcap is None:
            try:
                fi = obj.fast_info
                raw_mc = fi.get("market_cap") if hasattr(fi, "get") else getattr(fi, "market_cap", None)
                fi_ccy = str((fi.get("currency") if hasattr(fi, "get") else getattr(fi, "currency", None)) or "USD").upper()
                mc = _finite(raw_mc)
                if mc is not None and mc > 0 and fi_ccy == "USD":
                    mcap = mc
                    source_parts.append("yahoo")
            except Exception:
                pass

        info: dict[str, Any] = {}
        if any(x is None for x in (mcap, trailing_pe, fwd_pe, trailing_ps)) or not name:
            try:
                info = obj.info or {}
            except Exception:
                info = {}

        if info:
            if mcap is None:
                info_ccy = str(info.get("currency") or "USD").upper()
                mc = _finite(info.get("marketCap"))
                if mc is not None and mc > 0 and info_ccy == "USD":
                    mcap = mc
                    source_parts.append("yahoo")
            if trailing_pe is None:
                tpe = _finite(info.get("trailingPE"))
                if tpe is not None and 0 < tpe < 2000:
                    trailing_pe = tpe
                    if "yahoo" not in source_parts:
                        source_parts.append("yahoo")
            if fwd_pe is None:
                fpe = _finite(info.get("forwardPE"))
                if fpe is not None and 0 < fpe < 2000:
                    fwd_pe = fpe
                    if "yahoo" not in source_parts:
                        source_parts.append("yahoo")
            if trailing_ps is None:
                tps = _finite(info.get("priceToSalesTrailing12Months"))
                if tps is not None and 0 < tps < 500:
                    trailing_ps = tps
                    if "yahoo" not in source_parts:
                        source_parts.append("yahoo")
            if not name:
                name = info.get("longName") or info.get("shortName")

        # Forward P/S from Yahoo consensus FY1/FY2 revenue_estimate
        if mcap is not None and mcap > 0:
            try:
                rev_est = obj.revenue_estimate
                if isinstance(rev_est, pd.DataFrame) and not rev_est.empty and "avg" in rev_est.columns:
                    raw_rev = None
                    for row_key in ("0y", "+1y"):
                        if row_key in rev_est.index:
                            cand = _finite(rev_est.loc[row_key, "avg"])
                            if cand is not None and cand > 0:
                                raw_rev = cand
                                break
                    if raw_rev is not None and raw_rev > 0:
                        fin_ccy = str(info.get("financialCurrency") or profile_ccy or "USD").strip().upper()
                        rev_usd = raw_rev
                        if fin_ccy != "USD" and fin_ccy in fx_rates and fx_rates[fin_ccy] > 0:
                            # Test whether Yahoo already converted or kept financialCurrency
                            ps_direct = mcap / raw_rev
                            ps_fx = mcap / (raw_rev / fx_rates[fin_ccy])
                            if trailing_ps is not None and trailing_ps > 0:
                                rev_usd = (raw_rev / fx_rates[fin_ccy]) if abs(ps_fx - trailing_ps) < abs(ps_direct - trailing_ps) else raw_rev
                            else:
                                rev_usd = raw_rev / fx_rates[fin_ccy]
                        cand_fps = mcap / rev_usd
                        if 0 < cand_fps < 500:
                            # Guard against currency mismatch when trailing_ps is known
                            if trailing_ps is None or (0.12 <= cand_fps / trailing_ps <= 4.0):
                                fwd_ps = cand_fps
            except Exception:
                pass

        # Historical Yahoo valuation snapshots (Forward P/E, Trailing P/E, Price/Sales)
        for freq_opt in ("monthly", "quarterly"):
            try:
                vtable = obj.get_valuation_measures(freq=freq_opt, periods=None)
                if isinstance(vtable, pd.DataFrame) and not vtable.empty:
                    today_s = datetime.now(timezone.utc).date().isoformat()
                    for col in vtable.columns:
                        dt_s = today_s if str(col).lower() == "current" else None
                        if dt_s is None:
                            parsed = pd.to_datetime(str(col), errors="coerce")
                            if pd.isna(parsed):
                                continue
                            dt_s = pd.Timestamp(parsed).date().isoformat()
                        for row_lbl, target_list, cap_v in (
                            ("Trailing P/E", pe_ttm_fresh, 1000.0),
                            ("Forward P/E", pe_fwd_fresh, 1000.0),
                            ("Price/Sales", ps_ttm_fresh, 300.0),
                        ):
                            if row_lbl in vtable.index:
                                val = _finite(vtable.loc[row_lbl, col])
                                if val is not None and 0 < val <= cap_v:
                                    target_list.append((dt_s, float(val)))
                    break
            except Exception:
                continue

        # Historical earnings release dates (past reported only)
        try:
            ed_df = obj.get_earnings_dates(limit=60)
            if isinstance(ed_df, pd.DataFrame) and not ed_df.empty:
                rep_col = next((c for c in ("Reported EPS", "reportedEPS", "epsActual") if c in ed_df.columns), None)
                today_ts = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
                for raw_idx, row in ed_df.iterrows():
                    dt_p = pd.to_datetime(raw_idx, errors="coerce")
                    if pd.isna(dt_p):
                        continue
                    try:
                        dt_p = dt_p.tz_localize(None)
                    except TypeError:
                        dt_p = dt_p.tz_convert(None)
                    rep_val = _finite(row[rep_col]) if rep_col else None
                    if dt_p.normalize() <= today_ts and (rep_val is not None or rep_col is None):
                        earnings_fresh.append((dt_p.date().isoformat(), rep_val))
        except Exception:
            pass

        # Harvest FY1/FY2 EPS consensus revision points + FY0 base EPS
        eps_rev_rows: list[dict[str, Any]] = []
        try:
            fy0_val = None
            ee = obj.earnings_estimate
            if isinstance(ee, pd.DataFrame) and not ee.empty and "0y" in ee.index and "yearAgoEps" in ee.columns:
                fy0_val = _finite(ee.loc["0y", "yearAgoEps"])
            etrend = obj.get_eps_trend()
            if isinstance(etrend, pd.DataFrame) and not etrend.empty:
                today_d = datetime.now(timezone.utc).date()
                for col_k, days_ago in (("90daysAgo", 90), ("60daysAgo", 60), ("30daysAgo", 30), ("7daysAgo", 7), ("current", 0)):
                    if col_k not in etrend.columns:
                        continue
                    fy1_v = _finite(etrend.loc["0y", col_k]) if "0y" in etrend.index else None
                    fy2_v = _finite(etrend.loc["+1y", col_k]) if "+1y" in etrend.index else None
                    if fy1_v is not None or fy2_v is not None:
                        eps_rev_rows.append(
                            {
                                "as_of": (today_d - timedelta(days=days_ago)).isoformat(),
                                "ticker": ticker,
                                "fy0_eps": round(float(fy0_val), 4) if fy0_val is not None else None,
                                "fy1_eps": round(float(fy1_v), 4) if fy1_v is not None else None,
                                "fy2_eps": round(float(fy2_v), 4) if fy2_v is not None else None,
                            }
                        )
        except Exception:
            eps_rev_rows = []

        # Weekly rolling refresh of 5-year annual + quarterly financial statements
        prior_fin = prev_financials.get(ticker) if isinstance(prev_financials, dict) else None
        fin_rec = prior_fin
        if _financials_need_refresh(prior_fin, force=force_financials):
            try:
                fin_ccy = str(info.get("financialCurrency") or profile_ccy or "USD").strip().upper()
                fin_fx = float(fx_rates.get(fin_ccy, 1.0)) if (fin_ccy != "USD" and fin_ccy in fx_rates) else 1.0
                extracted = extract_financials_from_yfinance(obj, fx_to_usd=fin_fx)
                if extracted and (extracted.get("annual") or extracted.get("quarterly")):
                    fin_rec = extracted
            except Exception:
                pass
    except Exception:
        eps_rev_rows = []
        fin_rec = prev_financials.get(ticker) if isinstance(prev_financials, dict) else None

    # Fallback to Finnhub /stock/earnings if Yahoo earnings dates were unavailable
    if not earnings_fresh and finnhub_key:
        try:
            r = requests.get(
                f"{FINNHUB_BASE}/stock/earnings",
                params={"symbol": ticker, "token": finnhub_key},
                timeout=10,
            )
            if r.ok:
                arr = r.json()
                if isinstance(arr, list):
                    for item in arr:
                        if isinstance(item, dict) and item.get("period"):
                            earnings_fresh.append((str(item["period"])[:10], _finite(item.get("actual"))))
        except Exception:
            pass

    prior = prev_meta.get(ticker, {}) if isinstance(prev_meta, dict) else {}
    prior_a = prev_anchors.get(ticker, {}) if isinstance(prev_anchors, dict) else {}

    prior_usd_mcap = prior.get("market_cap") if prior.get("market_cap_currency") == "USD" else None
    final_tpe = trailing_pe if trailing_pe is not None else prior.get("trailing_pe")
    final_fpe = fwd_pe if fwd_pe is not None else prior.get("forward_pe")
    final_tps = trailing_ps if trailing_ps is not None else prior.get("trailing_ps")
    final_fps = fwd_ps if fwd_ps is not None else prior.get("forward_ps")

    # Compute consensus FY1 / FY2 EPS YoY from latest eps_rev_rows if available
    fy1_eps_yoy = prior.get("fy1_eps_yoy")
    fy2_eps_yoy = prior.get("fy2_eps_yoy")
    if eps_rev_rows:
        latest_rev = sorted(eps_rev_rows, key=lambda r: r.get("as_of") or "")[-1]
        r_fy0 = _finite(latest_rev.get("fy0_eps"))
        r_fy1 = _finite(latest_rev.get("fy1_eps"))
        r_fy2 = _finite(latest_rev.get("fy2_eps"))
        if r_fy0 is not None and r_fy0 > 0 and r_fy1 is not None:
            fy1_eps_yoy = round((r_fy1 - r_fy0) / r_fy0, 4)
        if r_fy1 is not None and r_fy1 > 0 and r_fy2 is not None:
            fy2_eps_yoy = round((r_fy2 - r_fy1) / r_fy1, 4)

    fin_kpis = summarize_financial_kpis(fin_rec)
    rev_yoy = fin_kpis.get("revenue_yoy") if fin_kpis.get("revenue_yoy") is not None else prior.get("revenue_yoy")
    gross_margin = fin_kpis.get("gross_margin") if fin_kpis.get("gross_margin") is not None else prior.get("gross_margin")
    op_margin = fin_kpis.get("operating_margin") if fin_kpis.get("operating_margin") is not None else prior.get("operating_margin")
    fcf_margin = fin_kpis.get("fcf_margin") if fin_kpis.get("fcf_margin") is not None else prior.get("fcf_margin")
    next_earn_date = fin_kpis.get("next_earnings_date") or prior.get("next_earnings_date")
    next_earn_est = fin_kpis.get("next_earnings_estimate") if fin_kpis.get("next_earnings_estimate") is not None else prior.get("next_earnings_estimate")

    meta_rec = {
        "market_cap": mcap if mcap is not None else prior_usd_mcap,
        "market_cap_currency": "USD",
        "profile_currency": profile_ccy,
        "trailing_pe": round(float(final_tpe), 4) if _finite(final_tpe) is not None else None,
        "forward_pe": round(float(final_fpe), 4) if _finite(final_fpe) is not None else None,
        "trailing_ps": round(float(final_tps), 4) if _finite(final_tps) is not None else None,
        "forward_ps": round(float(final_fps), 4) if _finite(final_fps) is not None else None,
        "fy1_eps_yoy": round(float(fy1_eps_yoy), 4) if _finite(fy1_eps_yoy) is not None else None,
        "fy2_eps_yoy": round(float(fy2_eps_yoy), 4) if _finite(fy2_eps_yoy) is not None else None,
        "revenue_yoy": round(float(rev_yoy), 4) if _finite(rev_yoy) is not None else None,
        "gross_margin": round(float(gross_margin), 4) if _finite(gross_margin) is not None else None,
        "operating_margin": round(float(op_margin), 4) if _finite(op_margin) is not None else None,
        "fcf_margin": round(float(fcf_margin), 4) if _finite(fcf_margin) is not None else None,
        "next_earnings_date": next_earn_date,
        "next_earnings_estimate": round(float(next_earn_est), 4) if _finite(next_earn_est) is not None else None,
        "long_name": name or prior.get("long_name") or NAME_MAP.get(ticker, ticker),
        "meta_source": "+".join(dict.fromkeys(source_parts)) or prior.get("meta_source") or "fallback",
    }
    anchor_rec = {
        "pe_ttm": _merge_anchor_pairs(prior_a.get("pe_ttm"), pe_ttm_fresh, max_val=1000.0),
        "pe_fwd": _merge_anchor_pairs(prior_a.get("pe_fwd"), pe_fwd_fresh, max_val=1000.0),
        "ps_ttm": _merge_anchor_pairs(prior_a.get("ps_ttm"), ps_ttm_fresh, max_val=300.0),
        "earnings_dates": _merge_earnings_dates(prior_a.get("earnings_dates"), earnings_fresh),
        "_eps_rev_rows": eps_rev_rows,
    }
    return ticker, meta_rec, anchor_rec, fin_rec


def _upsert_universe_snapshots(
    adj_df: pd.DataFrame,
    reg_df: pd.DataFrame,
    meta_tickers: dict[str, dict[str, Any]],
) -> int:
    if reg_df.empty:
        return 0
    latest_dates = [
        pd.Timestamp(reg_df[t].dropna().index[-1]).date().isoformat()
        for t in ALL_TICKERS
        if t in reg_df.columns and not reg_df[t].dropna().empty
    ]
    if not latest_dates:
        return 0
    as_of = max(latest_dates)

    rows = []
    for sector, members in SECTORS.items():
        tickers = [t for t, _ in members]
        total_cap = 0.0
        num = 0.0
        den = 0.0
        pe_num = 0.0
        pe_den = 0.0
        for t in tickers:
            cap = _finite(meta_tickers.get(t, {}).get("market_cap"))
            fpe = _finite(meta_tickers.get(t, {}).get("forward_pe"))
            if cap and cap > 0:
                total_cap += cap
                if fpe and fpe > 0:
                    # Cap-weighted harmonic mean of Forward P/E (= sum(cap) / sum(cap/PE))
                    pe_num += cap
                    pe_den += cap / fpe
            if t in reg_df.columns:
                s = pd.to_numeric(reg_df[t], errors="coerce").dropna()
                if len(s) >= 2 and pd.Timestamp(s.index[-1]).date().isoformat() == as_of and s.iloc[-2] != 0:
                    ret = float(s.iloc[-1]) / float(s.iloc[-2]) - 1.0
                    if cap and cap > 0:
                        num += cap * ret
                        den += cap
        rows.append({
            "as_of": as_of,
            "sector": sector,
            "daily_return": round(num / den, 6) if den > 0 else np.nan,
            "total_market_cap": round(total_cap, 2) if total_cap > 0 else np.nan,
            "weighted_forward_pe": round(pe_num / pe_den, 3) if pe_den > 0 else np.nan,
        })

    fresh = pd.DataFrame(rows)
    if SNAPSHOTS_PATH.exists():
        try:
            existing = pd.read_csv(SNAPSHOTS_PATH)
        except Exception:
            existing = pd.DataFrame()
    else:
        existing = pd.DataFrame()

    combined = pd.concat([existing, fresh], ignore_index=True)
    combined = (
        combined.drop_duplicates(subset=["as_of", "sector"], keep="last")
        .sort_values(["as_of", "sector"])
        .reset_index(drop=True)
    )
    combined.to_csv(SNAPSHOTS_PATH, index=False)
    return int(combined["as_of"].nunique())


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    old_adj = _load_existing_frame(STOCKS_ADJ_PATH)
    old_reg = _load_existing_frame(STOCKS_REG_PATH)
    old_vol = _load_existing_frame(STOCKS_VOL_PATH)
    old_bench = _load_existing_frame(BENCHMARKS_PATH)
    old_meta = {}
    if META_PATH.exists():
        try:
            old_meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        except Exception:
            old_meta = {}

    # Incremental lookback when history already exists; full backfill on first run.
    if not old_adj.empty and len(old_adj) > 250:
        start_stocks = (old_adj.index.max() - pd.Timedelta(days=20)).strftime("%Y-%m-%d")
    else:
        start_stocks = HISTORY_START

    if not old_bench.empty and len(old_bench) > 250:
        start_bench = (old_bench.index.max() - pd.Timedelta(days=20)).strftime("%Y-%m-%d")
    else:
        start_bench = HISTORY_START

    price_source = "yahoo"
    alpaca_adj = pd.DataFrame()
    alpaca_reg = pd.DataFrame()
    alpaca_vol = pd.DataFrame()
    if _alpaca_headers():
        print(f"Fetching US stock bars from Alpaca (start={start_stocks})...")
        alpaca_adj, alpaca_vol = fetch_alpaca_bars(ALL_TICKERS, start=start_stocks, adjustment="all")
        alpaca_reg, _ = fetch_alpaca_bars(ALL_TICKERS, start=start_stocks, adjustment="raw")
        if not alpaca_adj.empty:
            price_source = "alpaca+yahoo_fallback"
            print(f"Alpaca returned {alpaca_adj.shape[1]} / {len(ALL_TICKERS)} tickers.")

    missing_from_alpaca = [t for t in ALL_TICKERS if t not in alpaca_adj.columns or alpaca_adj[t].dropna().empty]
    yahoo_adj, yahoo_reg, yahoo_vol = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    if missing_from_alpaca:
        print(f"Fetching {len(missing_from_alpaca)} tickers from Yahoo Finance (start={start_stocks})...")
        yahoo_adj, yahoo_reg, yahoo_vol = fetch_yahoo_bulk(missing_from_alpaca, start=start_stocks)

    new_adj = alpaca_adj.combine_first(yahoo_adj) if not alpaca_adj.empty else yahoo_adj
    new_reg = alpaca_reg.combine_first(yahoo_reg) if not alpaca_reg.empty else yahoo_reg
    new_vol = alpaca_vol.combine_first(yahoo_vol) if not alpaca_vol.empty else yahoo_vol

    # Optional Finnhub quote top-up ONLY for tickers missing or lagging behind
    # the latest completed session (saves 55+ Finnhub calls when Alpaca succeeded).
    fh_key = _finnhub_key()
    if fh_key and not new_reg.empty:
        max_dt = new_reg.index.max()
        lagging = [
            t for t in ALL_TICKERS
            if t not in new_reg.columns or new_reg[t].dropna().empty or new_reg[t].dropna().index.max() < max_dt
        ]
        if lagging:
            print(f"Topping up {len(lagging)} lagged tickers via Finnhub quote...")
            for t in lagging:
                q = fetch_finnhub_quote(t, fh_key)
                if q.get("date") and q.get("close"):
                    dt = pd.Timestamp(q["date"])
                    if t not in new_reg.columns or new_reg[t].dropna().empty or dt > new_reg[t].dropna().index.max():
                        new_reg.loc[dt, t] = q["close"]
                        new_adj.loc[dt, t] = q["close"]
                time.sleep(0.1)

    final_adj = _merge_frames(old_adj, new_adj)
    final_reg = _merge_frames(old_reg, new_reg)
    final_vol = _merge_frames(old_vol, new_vol, keep_tail_days=220)

    missing_bench = [
        b for b in BENCHMARK_TICKERS
        if b not in old_bench.columns or old_bench[b].dropna().shape[0] < 200
    ]
    if missing_bench:
        print(f"Backfilling {len(missing_bench)} new macro benchmarks from {HISTORY_START}: {missing_bench}")
        backfill_bench, _, _ = fetch_yahoo_bulk(missing_bench, start=HISTORY_START)
        old_bench = _merge_frames(old_bench, backfill_bench)

    print(f"Fetching {len(BENCHMARK_TICKERS)} macro benchmarks from Yahoo Finance (start={start_bench})...")
    bench_adj, _, _ = fetch_yahoo_bulk(BENCHMARK_TICKERS, start=start_bench)
    final_bench = _merge_frames(old_bench, bench_adj)

    if final_adj.empty or final_reg.empty:
        raise RuntimeError("No usable stock EOD price data retrieved; refusing to overwrite store.")

    # Batch-fetch Finnhub profiles first so all non-USD currencies (e.g. TWD, KRW)
    # are converted to USD using one Yahoo FX call.
    finnhub_profiles, fx_rates = fetch_finnhub_profiles(ALL_TICKERS, fh_key) if fh_key else ({}, {})

    # Pre-warm Yahoo's cookie/crumb once on the main thread before spawning workers.
    try:
        _ = yf.Ticker("AAPL").info
    except Exception:
        pass

    old_anchors: dict[str, Any] = {}
    if VALUATION_ANCHORS_PATH.exists():
        try:
            with gzip.open(VALUATION_ANCHORS_PATH, "rt", encoding="utf-8") as fh:
                loaded_a = json.load(fh)
                if isinstance(loaded_a, dict):
                    old_anchors = loaded_a.get("tickers", loaded_a)
        except Exception:
            old_anchors = {}

    old_financials: dict[str, Any] = {}
    if FINANCIALS_PATH.exists():
        try:
            with gzip.open(FINANCIALS_PATH, "rt", encoding="utf-8") as fh:
                loaded_f = json.load(fh)
                if isinstance(loaded_f, dict):
                    old_financials = loaded_f.get("tickers", loaded_f)
        except Exception:
            old_financials = {}
    force_financials = os.getenv("FORCE_FINANCIALS_REFRESH", "0").strip().lower() in {"1", "true", "yes"}

    prev_tickers_meta = old_meta.get("tickers", {}) if isinstance(old_meta, dict) else {}
    tickers_meta: dict[str, dict[str, Any]] = {}
    tickers_anchors: dict[str, dict[str, Any]] = {}
    tickers_financials: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {
            pool.submit(
                fetch_ticker_fundamentals,
                t,
                finnhub_key=fh_key,
                finnhub_profile=finnhub_profiles.get(t),
                fx_rates=fx_rates,
                prev_meta=prev_tickers_meta,
                prev_anchors=old_anchors,
                prev_financials=old_financials,
                force_financials=force_financials,
            ): t
            for t in ALL_TICKERS
        }
        for fut in as_completed(futures):
            t = futures[fut]
            try:
                sym, info, anchors, fin_rec = fut.result()
                tickers_meta[sym] = info
                tickers_anchors[sym] = anchors
                if isinstance(fin_rec, dict) and (fin_rec.get("annual") or fin_rec.get("quarterly")):
                    tickers_financials[sym] = fin_rec
            except Exception as exc:
                print(f"WARN meta {t}: {exc}")
                tickers_meta[t] = prev_tickers_meta.get(t, {"long_name": NAME_MAP.get(t, t)})
                tickers_anchors[t] = old_anchors.get(t, {"pe_ttm": [], "pe_fwd": [], "ps_ttm": [], "earnings_dates": []})
                if t in old_financials:
                    tickers_financials[t] = old_financials[t]

    # Record per-ticker latest regular close & date in metadata for fast audit.
    latest_dates = []
    for t in ALL_TICKERS:
        rec = tickers_meta.setdefault(t, {"long_name": NAME_MAP.get(t, t)})
        if t in final_reg.columns:
            s = pd.to_numeric(final_reg[t], errors="coerce").dropna()
            if not s.empty:
                dt_str = pd.Timestamp(s.index[-1]).date().isoformat()
                rec["eod_close"] = round(float(s.iloc[-1]), 4)
                rec["eod_prev_close"] = round(float(s.iloc[-2]), 4) if len(s) >= 2 else None
                rec["eod_date"] = dt_str
                latest_dates.append(dt_str)
        if t in final_vol.columns:
            sv = pd.to_numeric(final_vol[t], errors="coerce").dropna()
            if not sv.empty:
                rec["eod_volume"] = float(sv.iloc[-1])

        # Backfill historical P/S anchors from stored financials for tickers (e.g. ARM, JPM)
        # where Finnhub/Yahoo valuation_measures lacked historical P/S series.
        arec = tickers_anchors.setdefault(t, {"pe_ttm": [], "pe_fwd": [], "ps_ttm": [], "earnings_dates": []})
        if not arec.get("ps_ttm") and t in tickers_financials and t in final_reg.columns:
            fb_shares = None
            mc_v = _finite(rec.get("market_cap"))
            px_v = _finite(rec.get("eod_close"))
            if mc_v is not None and px_v is not None and px_v > 0:
                fb_shares = mc_v / px_v
            derived_ps = derive_ps_anchors_from_financials(
                tickers_financials[t],
                final_reg[t],
                fallback_shares=fb_shares,
            )
            if derived_ps:
                arec["ps_ttm"] = _merge_anchor_pairs(arec.get("ps_ttm"), derived_ps, max_val=300.0)

    stocks_as_of = max(latest_dates) if latest_dates else None
    bench_as_of = (
        pd.Timestamp(final_bench.index.max()).date().isoformat()
        if not final_bench.empty
        else None
    )

    _save_frame(final_adj, STOCKS_ADJ_PATH)
    _save_frame(final_reg, STOCKS_REG_PATH)
    _save_frame(final_vol, STOCKS_VOL_PATH)
    _save_frame(final_bench, BENCHMARKS_PATH)
    snap_count = _upsert_universe_snapshots(final_adj, final_reg, tickers_meta)

    # Extract EPS consensus revision rows before writing valuation anchors JSON
    eps_rev_fresh_rows: list[dict[str, Any]] = []
    for sym, arec in tickers_anchors.items():
        if isinstance(arec, dict):
            rows_for_sym = arec.pop("_eps_rev_rows", None) or []
            eps_rev_fresh_rows.extend(rows_for_sym)

    # Persist multi-year quarterly valuation anchors + earnings release dates
    anchors_payload = {
        "updated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "stocks_as_of": stocks_as_of,
        "tickers": dict(sorted(tickers_anchors.items())),
    }
    with gzip.open(VALUATION_ANCHORS_PATH, "wt", encoding="utf-8") as fh:
        json.dump(anchors_payload, fh, ensure_ascii=False, separators=(",", ":"))

    # Persist rolling 5Y annual + quarterly financial statements
    financials_payload = {
        "schema_version": 1,
        "updated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "stocks_as_of": stocks_as_of,
        "tickers": dict(sorted(tickers_financials.items())),
    }
    with gzip.open(FINANCIALS_PATH, "wt", encoding="utf-8") as fh:
        json.dump(financials_payload, fh, ensure_ascii=False, separators=(",", ":"))

    # Persist idempotent daily EPS consensus revision snapshots
    if eps_rev_fresh_rows:
        fresh_rev_df = pd.DataFrame(eps_rev_fresh_rows)
        if EPS_REVISION_PATH.exists():
            try:
                old_rev_df = pd.read_csv(EPS_REVISION_PATH)
            except Exception:
                old_rev_df = pd.DataFrame()
        else:
            old_rev_df = pd.DataFrame()
        combined_rev = pd.concat([old_rev_df, fresh_rev_df], ignore_index=True)
        combined_rev = (
            combined_rev.drop_duplicates(subset=["as_of", "ticker"], keep="last")
            .sort_values(["as_of", "ticker"])
            .reset_index(drop=True)
        )
        combined_rev.to_csv(EPS_REVISION_PATH, index=False)

    # Persist idempotent daily valuation multiples per ticker (builds true daily Forward P/E & P/S history)
    if stocks_as_of:
        daily_rows = []
        for t in sorted(ALL_TICKERS):
            rec = tickers_meta.get(t, {})
            daily_rows.append(
                {
                    "as_of": stocks_as_of,
                    "ticker": t,
                    "trailing_pe": rec.get("trailing_pe"),
                    "forward_pe": rec.get("forward_pe"),
                    "trailing_ps": rec.get("trailing_ps"),
                    "forward_ps": rec.get("forward_ps"),
                }
            )
        fresh_val = pd.DataFrame(daily_rows)
        if VALUATION_DAILY_PATH.exists():
            try:
                old_val = pd.read_csv(VALUATION_DAILY_PATH)
            except Exception:
                old_val = pd.DataFrame()
        else:
            old_val = pd.DataFrame()
        combined_val = pd.concat([old_val, fresh_val], ignore_index=True)
        combined_val = (
            combined_val.drop_duplicates(subset=["as_of", "ticker"], keep="last")
            .sort_values(["as_of", "ticker"])
            .reset_index(drop=True)
        )
        combined_val.to_csv(VALUATION_DAILY_PATH, index=False)

    meta_payload = {
        "stocks_as_of": stocks_as_of,
        "benchmarks_as_of": bench_as_of,
        "updated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "price_source": price_source,
        "finnhub_enabled": bool(fh_key),
        "tickers_count": len([t for t in ALL_TICKERS if t in final_reg.columns]),
        "snapshot_dates_count": snap_count,
        "tickers": dict(sorted(tickers_meta.items())),
    }
    META_PATH.write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    summary_stats = {
        "stocks_as_of": stocks_as_of,
        "benchmarks_as_of": bench_as_of,
        "price_source": price_source,
        "tickers_covered": meta_payload["tickers_count"],
        "trailing_pe_covered": sum(1 for v in tickers_meta.values() if v.get("trailing_pe")),
        "forward_pe_covered": sum(1 for v in tickers_meta.values() if v.get("forward_pe")),
        "trailing_ps_covered": sum(1 for v in tickers_meta.values() if v.get("trailing_ps")),
        "forward_ps_covered": sum(1 for v in tickers_meta.values() if v.get("forward_ps")),
        "pe_anchors_covered": sum(1 for v in tickers_anchors.values() if v.get("pe_ttm")),
        "ps_anchors_covered": sum(1 for v in tickers_anchors.values() if v.get("ps_ttm")),
        "earnings_dates_covered": sum(1 for v in tickers_anchors.values() if v.get("earnings_dates")),
        "financials_covered": len(tickers_financials),
        "revenue_yoy_covered": sum(1 for v in tickers_meta.values() if v.get("revenue_yoy") is not None),
        "fy1_eps_yoy_covered": sum(1 for v in tickers_meta.values() if v.get("fy1_eps_yoy") is not None),
        "snapshot_dates_count": snap_count,
    }
    write_store_manifest(
        stocks_as_of=stocks_as_of,
        benchmarks_as_of=bench_as_of,
        tickers_count=meta_payload["tickers_count"],
        extra_stats=summary_stats,
    )
    print(json.dumps(summary_stats, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
