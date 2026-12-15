from __future__ import annotations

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

DATA_DIR = ROOT / "data"
STOCKS_ADJ_PATH = DATA_DIR / "ai_stocks_eod_close.csv.gz"
STOCKS_REG_PATH = DATA_DIR / "ai_stocks_eod_regular.csv.gz"
STOCKS_VOL_PATH = DATA_DIR / "ai_stocks_eod_volume.csv.gz"
BENCHMARKS_PATH = DATA_DIR / "market_benchmarks_eod.csv.gz"
META_PATH = DATA_DIR / "ai_universe_meta.json"
SNAPSHOTS_PATH = DATA_DIR / "ai_universe_snapshots.csv"

HISTORY_START = "2020-06-01"
BENCHMARK_TICKERS = [
    "^DJI",
    "^GSPC",
    "^IXIC",
    "^NDX",
    "IWD",
    "IWF",
    "^NBI",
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


def fetch_ticker_fundamentals(
    ticker: str,
    *,
    finnhub_key: str | None,
    prev_meta: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Fetch market cap, forward P/E, and display name with fallback to prior meta."""
    mcap = None
    fwd_pe = None
    name = None
    source_parts: list[str] = []

    if finnhub_key:
        try:
            r = requests.get(
                f"{FINNHUB_BASE}/stock/profile2",
                params={"symbol": ticker, "token": finnhub_key},
                timeout=10,
            )
            if r.ok:
                prof = r.json() or {}
                mc_m = _finite(prof.get("marketCapitalization"))
                if mc_m is not None and mc_m > 0:
                    mcap = mc_m * 1e6
                    source_parts.append("finnhub")
                if prof.get("name"):
                    name = str(prof["name"])
        except Exception:
            pass

    # Yahoo fills forwardPE (not on Finnhub free) and acts as fallback for marketCap/name.
    for attempt in range(2):
        try:
            obj = yf.Ticker(ticker)
            if mcap is None:
                try:
                    fi = obj.fast_info
                    raw_mc = fi.get("market_cap") if hasattr(fi, "get") else getattr(fi, "market_cap", None)
                    mc = _finite(raw_mc)
                    if mc is not None and mc > 0:
                        mcap = mc
                        source_parts.append("yahoo")
                except Exception:
                    pass
            info = obj.info or {}
            if mcap is None:
                mc = _finite(info.get("marketCap"))
                if mc is not None and mc > 0:
                    mcap = mc
                    source_parts.append("yahoo")
            fpe = _finite(info.get("forwardPE"))
            if fpe is not None and fpe > 0:
                fwd_pe = fpe
                if "yahoo" not in source_parts:
                    source_parts.append("yahoo")
            if not name:
                name = info.get("longName") or info.get("shortName")
            break
        except Exception:
            if attempt == 0:
                time.sleep(0.6)

    prior = prev_meta.get(ticker, {}) if isinstance(prev_meta, dict) else {}
    return ticker, {
        "market_cap": mcap if mcap is not None else prior.get("market_cap"),
        "forward_pe": fwd_pe if fwd_pe is not None else prior.get("forward_pe"),
        "long_name": name or prior.get("long_name") or NAME_MAP.get(ticker, ticker),
        "meta_source": "+".join(dict.fromkeys(source_parts)) or prior.get("meta_source") or "fallback",
    }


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

    # Optional Finnhub quote cross-check / top-up if Alpaca & Yahoo lag on latest date.
    fh_key = _finnhub_key()
    if fh_key and not new_reg.empty:
        print("Cross-checking latest closes via Finnhub...")
        for t in ALL_TICKERS:
            q = fetch_finnhub_quote(t, fh_key)
            if q.get("date") and q.get("close"):
                dt = pd.Timestamp(q["date"])
                if t not in new_reg.columns or new_reg[t].dropna().empty or dt > new_reg[t].dropna().index.max():
                    new_reg.loc[dt, t] = q["close"]
                    new_adj.loc[dt, t] = q["close"]
            time.sleep(0.05)

    final_adj = _merge_frames(old_adj, new_adj)
    final_reg = _merge_frames(old_reg, new_reg)
    final_vol = _merge_frames(old_vol, new_vol, keep_tail_days=220)

    print(f"Fetching {len(BENCHMARK_TICKERS)} macro benchmarks from Yahoo Finance (start={start_bench})...")
    bench_adj, _, _ = fetch_yahoo_bulk(BENCHMARK_TICKERS, start=start_bench)
    final_bench = _merge_frames(old_bench, bench_adj)

    if final_adj.empty or final_reg.empty:
        raise RuntimeError("No usable stock EOD price data retrieved; refusing to overwrite store.")

    # Fetch market caps & forward P/E concurrently with gentle concurrency (max 4 workers).
    prev_tickers_meta = old_meta.get("tickers", {}) if isinstance(old_meta, dict) else {}
    tickers_meta: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {
            pool.submit(fetch_ticker_fundamentals, t, finnhub_key=fh_key, prev_meta=prev_tickers_meta): t
            for t in ALL_TICKERS
        }
        for fut in as_completed(futures):
            t = futures[fut]
            try:
                sym, info = fut.result()
                tickers_meta[sym] = info
            except Exception as exc:
                print(f"WARN meta {t}: {exc}")
                tickers_meta[t] = prev_tickers_meta.get(t, {"long_name": NAME_MAP.get(t, t)})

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
    print(
        json.dumps(
            {
                "stocks_as_of": stocks_as_of,
                "benchmarks_as_of": bench_as_of,
                "price_source": price_source,
                "tickers_covered": meta_payload["tickers_count"],
                "snapshot_dates_count": snap_count,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
