#!/usr/bin/env python3
"""One-time / on-demand 10-year (2016-2025) S&P 500 sector overview history backfill.

Pure Python standard-library implementation using free official sources:
- Wikipedia S&P 500 constituents (GICS sector + SEC CIK) + SEC company_tickers.json
- SEC EDGAR CompanyFacts API (10-K / 20-F annual Net Income & Shares Outstanding)
- Yahoo Finance v8 chart API (12-year monthly split-adjusted closes & split events)
- SPDR Select Sector ETFs (XLK..XLF) for survivorship-free 10Y annual returns
  (with constituent cap-weighted pro-forma returns for Communication Services 2016-2018).

Outputs: data/sp500_sector_10y_history.csv
"""
from __future__ import annotations

import csv
import gzip
import http.cookiejar
import json
import math
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_PATH = DATA_DIR / "sp500_sector_10y_history.csv"

YEARS = list(range(2016, 2026))  # 10 complete calendar years: 2016..2025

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

SECTOR_ETFS = {
    "Information Technology": "XLK",
    "Communication Services": "XLC",
    "Consumer Discretionary": "XLY",
    "Consumer Staples": "XLP",
    "Health Care": "XLV",
    "Industrials": "XLI",
    "Materials": "XLB",
    "Energy": "XLE",
    "Utilities": "XLU",
    "Real Estate": "XLRE",
    "Financials": "XLF",
}

DUAL_CLASS_PRIMARY = {
    "GOOG": "GOOGL",
    "FOX": "FOXA",
    "NWS": "NWSA",
}

# Known share-class multiplier between SEC weighted-average shares (reported in
# primary/Class-A equivalents) and the S&P 500 traded share class on Yahoo Finance.
SHARE_CLASS_MULTIPLIER = {
    "BRK-B": 1500.0,  # SEC reports Class A equivalents; BRK-B is 1/1500th of Class A
}

SEC_HEADERS = {
    "User-Agent": "CodercooderResearch analytics@codercooder.dev",
    "Accept-Encoding": "gzip",
}
YF_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept-Encoding": "gzip",
}


class _SecRateLimiter:
    """Thread-safe token bucket staying comfortably below SEC EDGAR's 10 req/s limit."""

    def __init__(self, min_interval: float = 0.12):
        self._lock = threading.Lock()
        self._min_interval = min_interval
        self._next_time = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now < self._next_time:
                sleep_s = self._next_time - now
                self._next_time += self._min_interval
            else:
                sleep_s = 0.0
                self._next_time = now + self._min_interval
        if sleep_s > 0:
            time.sleep(sleep_s)


SEC_LIMITER = _SecRateLimiter(0.12)
YF_LIMITER = _SecRateLimiter(0.06)


def _fetch_text(url: str, headers: dict[str, str], retries: int = 3, timeout: int = 18) -> str:
    last_exc = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                if resp.headers.get("Content-Encoding", "").lower() == "gzip" or raw[:2] == b"\x1f\x8b":
                    raw = gzip.decompress(raw)
                return raw.decode("utf-8", errors="replace")
        except Exception as exc:
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"GET {url} failed: {last_exc}")


def _fetch_json(url: str, headers: dict[str, str], retries: int = 3, timeout: int = 25) -> dict:
    return json.loads(_fetch_text(url, headers=headers, retries=retries, timeout=timeout))


class _WikiTableParser(HTMLParser):
    """Lightweight stdlib HTML table parser for Wikipedia's #constituents table."""

    def __init__(self):
        super().__init__()
        self.in_table = False
        self.table_depth = 0
        self.in_tr = False
        self.in_cell = False
        self.rows: list[list[str]] = []
        self._cur_row: list[str] = []
        self._cur_cell: list[str] = []

    def handle_starttag(self, tag, attrs):
        attr_d = dict(attrs)
        if tag == "table" and not self.in_table and attr_d.get("id") == "constituents":
            self.in_table = True
            self.table_depth = 1
            return
        if self.in_table:
            if tag == "table":
                self.table_depth += 1
            elif tag == "tr" and self.table_depth == 1:
                self.in_tr = True
                self._cur_row = []
            elif tag in ("td", "th") and self.in_tr and self.table_depth == 1:
                self.in_cell = True
                self._cur_cell = []

    def handle_endtag(self, tag):
        if not self.in_table:
            return
        if tag == "table":
            self.table_depth -= 1
            if self.table_depth == 0:
                self.in_table = False
        elif tag in ("td", "th") and self.in_cell and self.table_depth == 1:
            self.in_cell = False
            text = re.sub(r"\s+", " ", "".join(self._cur_cell)).strip()
            self._cur_row.append(text)
        elif tag == "tr" and self.in_tr and self.table_depth == 1:
            self.in_tr = False
            if self._cur_row:
                self.rows.append(self._cur_row)

    def handle_data(self, data):
        if self.in_cell:
            self._cur_cell.append(data)


def get_sp500_constituents() -> list[dict]:
    html_text = _fetch_text(
        "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
        headers={"User-Agent": "AIEquityDashboard/1.0"},
    )
    parser = _WikiTableParser()
    parser.feed(html_text)
    if len(parser.rows) < 450:
        raise RuntimeError(f"Unexpected Wikipedia constituents rows: {len(parser.rows)}")

    header = [h.lower() for h in parser.rows[0]]
    cik_idx = next((i for i, h in enumerate(header) if "cik" in h), 6)

    # Supplement with SEC's official ticker -> CIK map
    sec_cik_map: dict[str, str] = {}
    try:
        ct = _fetch_json("https://www.sec.gov/files/company_tickers.json", SEC_HEADERS)
        for item in ct.values():
            t = str(item.get("ticker") or "").upper().replace(".", "-")
            cik_num = item.get("cik_str")
            if t and cik_num is not None:
                sec_cik_map[t] = f"{int(cik_num):010d}"
    except Exception as exc:
        print(f"WARN SEC company_tickers fallback unavailable: {exc}")

    seen: set[str] = set()
    out: list[dict] = []
    for cells in parser.rows[1:]:
        if len(cells) < 4:
            continue
        ticker = cells[0].replace(".", "-").strip().upper()
        sector = cells[2].strip()
        if sector not in SECTOR_ORDER or ticker in seen:
            continue
        seen.add(ticker)
        raw_cik = cells[cik_idx].strip() if len(cells) > cik_idx else ""
        digits = re.sub(r"\D", "", raw_cik)
        cik = f"{int(digits):010d}" if digits else sec_cik_map.get(ticker, "")
        out.append({
            "ticker": ticker,
            "security": cells[1].strip(),
            "sector": sector,
            "cik": cik,
        })

    # Deduplicate dual-class issuers when primary class is present
    present = {r["ticker"] for r in out}
    deduped = [
        r for r in out
        if not (r["ticker"] in DUAL_CLASS_PRIMARY and DUAL_CLASS_PRIMARY[r["ticker"]] in present)
    ]
    print(f"Loaded {len(out)} constituents -> {len(deduped)} unique issuers ({sum(1 for r in deduped if r['cik'])} with CIK)")
    return deduped


def fetch_yahoo_monthly_and_splits(symbol: str) -> dict:
    """Fetch 12Y monthly closes (exact Dec year-end closes) and split events from Yahoo v8."""
    qsym = urllib.parse.quote(symbol)
    hosts = ("query1.finance.yahoo.com", "query2.finance.yahoo.com")
    host = hosts[sum(ord(c) for c in symbol) % 2]
    url = f"https://{host}/v8/finance/chart/{qsym}?range=12y&interval=1mo&events=splits"
    YF_LIMITER.wait()
    try:
        payload = _fetch_json(url, YF_HEADERS, retries=2, timeout=15)
        res = (payload.get("chart") or {}).get("result") or []
        if not res:
            return {"year_end_close": {}, "splits": [], "last_close": None}
        r0 = res[0]
        ts_list = r0.get("timestamp") or []
        closes = ((r0.get("indicators") or {}).get("quote") or [{}])[0].get("close") or []
        ye_close: dict[int, float] = {}
        last_close = None
        for ts, px in zip(ts_list, closes):
            if px is None:
                continue
            try:
                px_f = float(px)
            except Exception:
                continue
            if not (math.isfinite(px_f) and px_f > 0):
                continue
            last_close = px_f
            dt = datetime.fromtimestamp(int(ts), timezone.utc)
            if dt.month == 12:
                ye_close[dt.year] = px_f

        splits_raw = (r0.get("events") or {}).get("splits") or {}
        splits: list[tuple[str, float]] = []
        for s_obj in splits_raw.values():
            dt_s = datetime.fromtimestamp(int(s_obj["date"]), timezone.utc).strftime("%Y-%m-%d")
            num = float(s_obj.get("numerator") or 1.0)
            den = float(s_obj.get("denominator") or 1.0)
            if den > 0 and num > 0:
                splits.append((dt_s, num / den))
        splits.sort(key=lambda x: x[0])
        return {"year_end_close": ye_close, "splits": splits, "last_close": last_close}
    except Exception:
        return {"year_end_close": {}, "splits": [], "last_close": None}


def _split_factor_after(splits: list[tuple[str, float]], ref_date: str) -> float:
    """Product of all split ratios occurring strictly after ref_date (YYYY-MM-DD)."""
    factor = 1.0
    for dt_s, ratio in splits:
        if dt_s > ref_date:
            factor *= ratio
    return factor


def _extract_annual_sec_series(
    facts_root: dict,
    tag_specs: list[tuple[str, str, str, bool]],
    splits: list[tuple[str, float]] | None = None,
    adjust_splits: bool = False,
) -> dict[int, float]:
    """Extract {calendar_year: value} from SEC CompanyFacts prioritizing latest filed 10-K/20-F."""
    best: dict[int, tuple[int, str, float]] = {}  # yr -> (priority_rank, filed_date, val)
    annual_forms = {"10-K", "10-K/A", "20-F", "20-F/A", "40-F", "40-F/A"}

    for prio, (ns, tag, unit_key, is_duration) in enumerate(tag_specs):
        ns_obj = facts_root.get(ns) or {}
        tag_obj = ns_obj.get(tag) or {}
        units = tag_obj.get("units") or {}
        items = units.get(unit_key) or []
        if not items:
            continue
        for it in items:
            form = str(it.get("form") or "")
            if form not in annual_forms:
                continue
            val = it.get("val")
            end_s = it.get("end")
            filed_s = str(it.get("filed") or "")
            if val is None or not end_s or not filed_s:
                continue
            try:
                val_f = float(val)
                d_end = datetime.strptime(end_s[:10], "%Y-%m-%d")
            except Exception:
                continue
            if not math.isfinite(val_f):
                continue

            if is_duration:
                start_s = it.get("start")
                if not start_s:
                    continue
                try:
                    d_start = datetime.strptime(start_s[:10], "%Y-%m-%d")
                except Exception:
                    continue
                days = (d_end - d_start).days
                if not (325 <= days <= 395):
                    continue

            # Map Jan/Feb fiscal year-ends (e.g. NVDA, WMT, COST, HD ending Jan 2026) to prior calendar year (2025)
            cal_yr = d_end.year - 1 if d_end.month <= 2 else d_end.year
            if cal_yr < 2015 or cal_yr > 2026:
                continue

            if adjust_splits:
                if val_f <= 0:
                    continue
                # Facts filed on filed_s are expressed in the share basis as of filed_s
                val_f = val_f * _split_factor_after(splits or [], filed_s[:10])

            # Prefer higher-priority tag (lower prio index); within same tag prefer latest filed restatement
            prev = best.get(cal_yr)
            if prev is None:
                best[cal_yr] = (prio, filed_s, val_f)
            elif prio < prev[0]:
                best[cal_yr] = (prio, filed_s, val_f)
            elif prio == prev[0] and filed_s >= prev[1]:
                best[cal_yr] = (prio, filed_s, val_f)

    return {yr: triple[2] for yr, triple in best.items()}


def fetch_sec_company_history(ticker: str, cik: str, splits: list[tuple[str, float]]) -> dict:
    """Fetch 2016-2025 annual Net Income (USD) and split-adjusted Shares from SEC EDGAR."""
    if not cik:
        return {"net_income": {}, "shares": {}}
    SEC_LIMITER.wait()
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    try:
        payload = _fetch_json(url, SEC_HEADERS, retries=3, timeout=30)
    except Exception:
        return {"net_income": {}, "shares": {}}

    facts = payload.get("facts") or {}

    ni_specs = [
        ("us-gaap", "NetIncomeLoss", "USD", True),
        ("us-gaap", "NetIncomeLossAvailableToCommonStockholdersBasic", "USD", True),
        ("us-gaap", "ProfitLoss", "USD", True),
        ("ifrs-full", "ProfitLossAttributableToOwnersOfParent", "USD", True),
        ("ifrs-full", "ProfitLoss", "USD", True),
    ]
    sh_specs = [
        ("us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding", "shares", True),
        ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic", "shares", True),
        ("us-gaap", "WeightedAverageNumberOfShareOutstandingBasicAndDiluted", "shares", True),
        ("us-gaap", "CommonStockSharesOutstanding", "shares", False),
        ("dei", "EntityCommonStockSharesOutstanding", "shares", False),
        ("ifrs-full", "WeightedAverageShares", "shares", True),
        ("ifrs-full", "AdjustedWeightedAverageShares", "shares", True),
    ]

    ni_map = _extract_annual_sec_series(facts, ni_specs, adjust_splits=False)
    sh_map = _extract_annual_sec_series(facts, sh_specs, splits=splits, adjust_splits=True)

    mult = SHARE_CLASS_MULTIPLIER.get(ticker, 1.0)
    if mult != 1.0:
        sh_map = {yr: v * mult for yr, v in sh_map.items()}

    return {"net_income": ni_map, "shares": sh_map}


def _clean_share_series(sh_map: dict[int, float]) -> dict[int, float]:
    """Smooth out isolated 1-year tag-switch or split-timing spikes (>3.5x or <0.28x jump)."""
    if len(sh_map) < 3:
        return dict(sh_map)
    yrs = sorted(sh_map.keys())
    vals = [sh_map[y] for y in yrs]
    med = sorted(vals)[len(vals) // 2]
    if med <= 0:
        return dict(sh_map)
    cleaned = {}
    for y in yrs:
        v = sh_map[y]
        # Reject extreme 10x+ unit errors (e.g. filing accidentally tagged in thousands vs units)
        if 0.12 * med <= v <= 8.0 * med:
            cleaned[y] = v
    return cleaned


def fetch_yahoo_implied_shares(tickers: list[str]) -> dict[str, float]:
    """Fetch exact consolidated implied share counts (marketCap / regularMarketPrice) via Yahoo v7 batch quotes."""
    cj = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
    opener.addheaders = [("User-Agent", "Mozilla/5.0"), ("Accept-Encoding", "gzip")]
    try:
        opener.open("https://fc.yahoo.com", timeout=12).read()
    except urllib.error.HTTPError:
        pass
    except Exception as exc:
        print(f"WARN Yahoo cookie init: {exc}")
        return {}

    try:
        crumb = opener.open(
            "https://query1.finance.yahoo.com/v1/test/getcrumb",
            timeout=12,
        ).read().decode("utf-8", errors="replace").strip()
    except Exception as exc:
        print(f"WARN Yahoo crumb fetch: {exc}")
        return {}
    if not crumb:
        return {}

    implied: dict[str, float] = {}
    hosts = ("query1.finance.yahoo.com", "query2.finance.yahoo.com")
    for i in range(0, len(tickers), 50):
        chunk = tickers[i : i + 50]
        host = hosts[(i // 50) % 2]
        url = (
            f"https://{host}/v7/finance/quote"
            f"?symbols={urllib.parse.quote(','.join(chunk))}&crumb={urllib.parse.quote(crumb)}"
        )
        try:
            with opener.open(url, timeout=18) as resp:
                raw = resp.read()
                if resp.headers.get("Content-Encoding", "").lower() == "gzip" or raw[:2] == b"\x1f\x8b":
                    raw = gzip.decompress(raw)
                payload = json.loads(raw.decode("utf-8", errors="replace"))
            for q in (payload.get("quoteResponse") or {}).get("result") or []:
                sym = str(q.get("symbol") or "").upper()
                mc = q.get("marketCap")
                px = q.get("regularMarketPrice")
                sh = q.get("sharesOutstanding")
                if sym and mc and px and float(mc) > 0 and float(px) > 0:
                    implied[sym] = float(mc) / float(px)
                elif sym and sh and float(sh) > 0:
                    implied[sym] = float(sh)
        except Exception as exc:
            print(f"WARN Yahoo v7 batch {i // 50 + 1}: {exc}")
        time.sleep(0.20)
    print(f"Yahoo v7 implied shares matched: {len(implied)}/{len(tickers)}")
    return implied


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    constituents = get_sp500_constituents()
    tickers = [c["ticker"] for c in constituents]
    etf_tickers = list(SECTOR_ETFS.values())

    print("Step 1/3: Fetching consolidated share counts via Yahoo v7 batch quotes...")
    yahoo_implied_shares = fetch_yahoo_implied_shares(tickers)

    print("Step 2/3: Fetching 12Y monthly closes & splits from Yahoo v8...")
    yahoo_data: dict[str, dict] = {}
    all_syms = tickers + [t for t in etf_tickers if t not in tickers]
    yf_hits = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(fetch_yahoo_monthly_and_splits, sym): sym for sym in all_syms}
        for i, fut in enumerate(as_completed(futs), start=1):
            sym = futs[fut]
            res = fut.result()
            yahoo_data[sym] = res
            if res.get("year_end_close"):
                yf_hits += 1
            if i % 100 == 0 or i == len(all_syms):
                print(f"  Yahoo charts: {i}/{len(all_syms)} (hits={yf_hits})")
    if yf_hits < 400:
        raise RuntimeError(f"Yahoo chart hits too low ({yf_hits}/{len(all_syms)}); aborting")

    print("Step 3/3: Fetching 10Y 10-K Net Income & Shares from SEC EDGAR...")
    sec_data: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {
            pool.submit(
                fetch_sec_company_history,
                c["ticker"],
                c["cik"],
                yahoo_data.get(c["ticker"], {}).get("splits", []),
            ): c["ticker"]
            for c in constituents
        }
        for i, fut in enumerate(as_completed(futs), start=1):
            tkr = futs[fut]
            sec_data[tkr] = fut.result()
            if i % 50 == 0 or i == len(constituents):
                print(f"  SEC EDGAR: {i}/{len(constituents)}")

    # Calibrate every company's SEC share trajectory to Yahoo consolidated implied_shares (marketCap/price)
    # so multi-class issuers (BRK-B, GOOGL, META, V) and custom-tag/20-F filers have exact 10Y market caps.
    company_mcap: dict[str, dict[int, float]] = {}
    company_ni: dict[str, dict[int, float]] = {}
    anomalies = []

    for c in constituents:
        t = c["ticker"]
        y_info = yahoo_data.get(t, {})
        ye_px = y_info.get("year_end_close", {})
        s_info = sec_data.get(t, {})
        ni_map = s_info.get("net_income", {})
        sh_map = _clean_share_series(s_info.get("shares", {}))
        imp_sh = yahoo_implied_shares.get(t)

        company_ni[t] = ni_map
        cal_sh_map: dict[int, float] = {}
        if sh_map and imp_sh and imp_sh > 0:
            latest_yr = max(sh_map.keys())
            ref_sh = sh_map[latest_yr]
            if ref_sh > 0:
                scale = imp_sh / ref_sh
                cal_sh_map = {yr: val * scale for yr, val in sh_map.items()}
        elif sh_map:
            cal_sh_map = dict(sh_map)

        mcap_map: dict[int, float] = {}
        sh_yrs = sorted(cal_sh_map.keys())
        for yr in [2015] + YEARS:
            px = ye_px.get(yr)
            if px is None or px <= 0:
                continue
            if yr in cal_sh_map:
                sh = cal_sh_map[yr]
            elif sh_yrs:
                nearest_yr = min(sh_yrs, key=lambda y: abs(y - yr))
                sh = cal_sh_map[nearest_yr]
            elif imp_sh and imp_sh > 0:
                sh = imp_sh
            else:
                sh = 0.0
            if sh > 0:
                mcap_map[yr] = sh * px

        mc25 = mcap_map.get(2025)
        ni25 = ni_map.get(2025)
        if mc25 and ni25 and ni25 > 1e9:
            pe25 = mc25 / ni25
            if pe25 < 2.5 or pe25 > 400.0:
                anomalies.append((t, c["sector"], round(mc25 / 1e9, 1), round(ni25 / 1e9, 1), round(pe25, 1)))
        company_mcap[t] = mcap_map

    if anomalies:
        print("Anomalies flagged (ticker, sector, mcap25_B, ni25_B, pe25):", anomalies[:20])

    # Aggregate 2016..2025 across all 11 sectors
    out_rows = []
    for yr in YEARS:
        sec_cap = {s: 0.0 for s in SECTOR_ORDER}
        sec_cap_n = {s: 0 for s in SECTOR_ORDER}
        sec_ni = {s: 0.0 for s in SECTOR_ORDER}
        sec_ni_n = {s: 0 for s in SECTOR_ORDER}

        for c in constituents:
            t = c["ticker"]
            s = c["sector"]
            mc = company_mcap.get(t, {}).get(yr)
            ni = company_ni.get(t, {}).get(yr)
            if mc is not None and math.isfinite(mc) and mc > 0:
                sec_cap[s] += mc
                sec_cap_n[s] += 1
            if ni is not None and math.isfinite(ni):
                sec_ni[s] += ni
                sec_ni_n[s] += 1

        tot_cap = sum(sec_cap.values())
        tot_ni = sum(sec_ni.values())

        for s in SECTOR_ORDER:
            weight = sec_cap[s] / tot_cap if tot_cap > 0 else None
            earn_sh = sec_ni[s] / tot_ni if tot_ni > 0 else None

            # Annual return: SPDR ETF first; fallback to constituent BoY cap-weighted return (e.g. XLC 2016-2018)
            etf = SECTOR_ETFS[s]
            etf_px = yahoo_data.get(etf, {}).get("year_end_close", {})
            p_end = etf_px.get(yr)
            p_prev = etf_px.get(yr - 1)
            ret_src = etf
            if p_end and p_prev and p_prev > 0:
                ann_ret = p_end / p_prev - 1.0
            else:
                sum_boy = 0.0
                sum_eoy = 0.0
                for c in constituents:
                    if c["sector"] != s:
                        continue
                    t = c["ticker"]
                    ye_px = yahoo_data.get(t, {}).get("year_end_close", {})
                    px0 = ye_px.get(yr - 1)
                    px1 = ye_px.get(yr)
                    mc0 = company_mcap.get(t, {}).get(yr - 1)
                    if px0 and px1 and px0 > 0 and mc0 and mc0 > 0:
                        ret_i = px1 / px0 - 1.0
                        if -0.98 <= ret_i <= 15.0:
                            sum_boy += mc0
                            sum_eoy += mc0 * (1.0 + ret_i)
                ann_ret = (sum_eoy / sum_boy - 1.0) if sum_boy > 0 else None
                ret_src = "constituents_pro_forma"

            out_rows.append({
                "year": yr,
                "sector": s,
                "sp500_weight": round(weight, 6) if weight is not None else "",
                "earnings_share": round(earn_sh, 6) if earn_sh is not None else "",
                "annual_return": round(ann_ret, 6) if ann_ret is not None else "",
                "sector_market_cap_b": round(sec_cap[s] / 1e9, 2),
                "sector_net_income_b": round(sec_ni[s] / 1e9, 2),
                "weight_constituents": sec_cap_n[s],
                "earnings_constituents": sec_ni_n[s],
                "return_source": ret_src,
            })

    fieldnames = [
        "year",
        "sector",
        "sp500_weight",
        "earnings_share",
        "annual_return",
        "sector_market_cap_b",
        "sector_net_income_b",
        "weight_constituents",
        "earnings_constituents",
        "return_source",
    ]
    with open(OUT_PATH, "w", newline="\n", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"\nWrote {len(out_rows)} rows to {OUT_PATH}")
    print(f"\n{'Sector':24s} {'W_5Y':>6s} {'W_10Y':>6s} {'E_5Y':>6s} {'E_10Y':>6s} {'R_5Y':>7s} {'R_10Y':>7s}  Coverage(2016/2025)")
    print("-" * 100)
    def _mean(xs):
        nums = [float(x) for x in xs if isinstance(x, (int, float))]
        return sum(nums) / len(nums) if nums else float("nan")
    for s in SECTOR_ORDER:
        s_rows = [r for r in out_rows if r["sector"] == s]
        r5 = [r for r in s_rows if r["year"] >= 2021]
        w5, w10 = _mean([r["sp500_weight"] for r in r5]), _mean([r["sp500_weight"] for r in s_rows])
        e5, e10 = _mean([r["earnings_share"] for r in r5]), _mean([r["earnings_share"] for r in s_rows])
        ret5, ret10 = _mean([r["annual_return"] for r in r5]), _mean([r["annual_return"] for r in s_rows])
        c16 = f"W:{s_rows[0]['weight_constituents']}/E:{s_rows[0]['earnings_constituents']}"
        c25 = f"W:{s_rows[-1]['weight_constituents']}/E:{s_rows[-1]['earnings_constituents']}"
        print(f"{s:24s} {w5:6.1%} {w10:6.1%} {e5:6.1%} {e10:6.1%} {ret5:+7.1%} {ret10:+7.1%}  2016({c16}) 2025({c25})")


if __name__ == "__main__":
    main()
