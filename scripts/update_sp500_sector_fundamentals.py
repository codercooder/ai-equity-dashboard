from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SUMMARY_PATH = DATA_DIR / "sp500_sector_fundamentals.csv"
HISTORY_PATH = DATA_DIR / "sp500_sector_fundamentals_history.csv"
SNAPSHOTS_PATH = DATA_DIR / "sp500_sector_fundamentals_snapshots.csv"
BANK_HISTORY_PATH = DATA_DIR / "financials_bank_regulatory_history.csv"
META_PATH = DATA_DIR / "sp500_sector_fundamentals_meta.json"
BENCHMARKS_PATH = DATA_DIR / "market_benchmarks_eod.csv.gz"

MIN_HISTORY_WEIGHT_COVERAGE = 0.70
MIN_HISTORY_CONSTITUENT_COVERAGE = 0.50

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

# Secondary share classes of dual-class S&P 500 issuers whose consolidated
# market_cap and net_income in Yahoo Finance duplicate the primary share class.
DUAL_CLASS_PRIMARY = {
    "GOOG": "GOOGL",
    "FOX": "FOXA",
    "NWS": "NWSA",
}

FDIC_API = "https://api.fdic.gov/banks"
BANK_SUBINDUSTRIES = {
    "Diversified Banks",
    "Regional Banks",
    "Consumer Finance",
    "Asset Management & Custody Banks",
}
# Verified primary FDIC-insured bank subsidiary CERT numbers for S&P 500
# Financials constituents. Using explicit CERTs avoids fuzzy-search false
# matches (e.g. matching regional banks or asset managers to JPM/WFC).
BANK_FDIC_CERTS = {
    "JPM": 628,     # JPMorgan Chase Bank, National Association
    "BAC": 3510,    # Bank of America, National Association
    "WFC": 3511,    # Wells Fargo Bank, National Association
    "C": 7213,      # Citibank, National Association
    "USB": 6548,    # U.S. Bank National Association
    "PNC": 6384,    # PNC Bank, National Association
    "TFC": 9846,    # Truist Bank
    "BNY": 639,     # The Bank of New York Mellon
    "BK": 639,      # Legacy ticker alias for BNY
    "STT": 14,      # State Street Bank and Trust Company
    "NTRS": 913,    # The Northern Trust Company
    "COF": 4297,    # Capital One, National Association
    "AXP": 27471,   # American Express National Bank
    "AMP": 58303,   # Ameriprise Bank, FSB
    "SYF": 27314,   # Synchrony Bank
    "FITB": 6672,   # Fifth Third Bank, National Association
    "CFG": 57957,   # Citizens Bank, National Association
    "RF": 12368,    # Regions Bank
    "HBAN": 6560,   # The Huntington National Bank
    "KEY": 17534,   # KeyBank National Association
    "MTB": 588,     # Manufacturers and Traders Trust Company
    "CMA": 983,     # Comerica Bank
    "ZION": 2270,   # Zions Bancorporation, National Association
    "EWBC": 31628,  # East West Bank
    "WAL": 57512,   # Western Alliance Bank
    "FHN": 4977,    # First Horizon Bank
    "DFS": 5649,    # Discover Bank
    "GS": 33124,    # Goldman Sachs Bank USA
    "MS": 32992,    # Morgan Stanley Bank, National Association
    "SCHW": 57450,  # Charles Schwab Bank, SSB
}

ALIASES = {
    "revenue": ["TotalRevenue", "OperatingRevenue"],
    "net_income": ["NetIncome", "NetIncomeCommonStockholders"],
    "ebit": ["EBIT", "OperatingIncome"],
    "ebitda": ["EBITDA", "NormalizedEBITDA"],
    "tax": ["TaxProvision"],
    "pretax": ["PretaxIncome"],
    "cfo": ["OperatingCashFlow", "TotalCashFromOperatingActivities"],
    "capex": ["CapitalExpenditure"],
    "depr": [
        "DepreciationAndAmortization",
        "Depreciation",
        "DepreciationAmortizationDepletion",
    ],
    "dividends_paid": [
        "CashDividendsPaid",
        "CommonStockDividendPaid",
        "CommonStockDividendPaidAndDistributions",
    ],
    "debt": ["TotalDebt"],
    "cash": [
        "CashCashEquivalentsAndShortTermInvestments",
        "CashAndCashEquivalents",
    ],
    "equity": ["StockholdersEquity", "TotalStockholderEquity"],
    "assets": ["TotalAssets"],
    "goodwill": ["Goodwill"],
    "intangibles": [
        "OtherIntangibleAssets",
        "OtherIntangibleAssetsNet",
        "IntangibleAssets",
        "FiniteLivedIntangibleAssetsNet",
    ],
    "goodwill_intangibles": [
        "GoodwillAndOtherIntangibleAssets",
        "GoodwillAndOtherIntangibleAssetsNet",
    ],
    "interest_expense": ["InterestExpense", "InterestExpenseNonOperating"],
    "invested": ["InvestedCapital"],
    "shares": ["OrdinarySharesNumber", "ShareIssued"],
    "repurchase": [
        "RepurchaseOfCapitalStock",
        "CommonStockPayments",
    ],
    "issuance": [
        "IssuanceOfCapitalStock",
        "CommonStockIssuance",
        "ProceedsFromIssuanceOfCommonStock",
    ],
    "net_stock_issuance": ["NetCommonStockIssuance"],
}


def finite(x):
    try:
        x = float(x)
        return x if np.isfinite(x) else np.nan
    except Exception:
        return np.nan


def safe_div(a, b):
    a, b = finite(a), finite(b)
    if not np.isfinite(a) or not np.isfinite(b) or b == 0:
        return np.nan
    return a / b


def _compute_net_buyback(repurchase_raw, issuance_raw, net_common_raw):
    """Compute net stock buyback cash outflow (>0 = net buyback, <0 = net dilution)."""
    rep_f = finite(repurchase_raw)
    iss_f = finite(issuance_raw)
    net_f = finite(net_common_raw)
    if np.isfinite(rep_f) or np.isfinite(iss_f):
        rep_out = abs(rep_f) if np.isfinite(rep_f) else 0.0
        iss_in = max(0.0, iss_f) if np.isfinite(iss_f) else 0.0
        return rep_out - iss_in
    if np.isfinite(net_f):
        return -net_f
    return np.nan


def _load_tnx_yields(prices: pd.DataFrame) -> tuple[float, dict[int, float]]:
    """Return (latest_10y_decimal, {year: year_end_10y_decimal}) from local benchmarks + fresh ^TNX."""
    series_list = []
    if BENCHMARKS_PATH.exists():
        try:
            bm = pd.read_csv(BENCHMARKS_PATH, usecols=["Date", "^TNX"])
            bm["Date"] = pd.to_datetime(bm["Date"], errors="coerce")
            bm["^TNX"] = pd.to_numeric(bm["^TNX"], errors="coerce")
            bm = bm.dropna(subset=["Date", "^TNX"]).set_index("Date")["^TNX"]
            if not bm.empty:
                series_list.append(bm)
        except Exception:
            pass
    if isinstance(prices, pd.DataFrame) and "^TNX" in prices.columns:
        px_tnx = pd.to_numeric(prices["^TNX"], errors="coerce").dropna()
        if not px_tnx.empty:
            series_list.append(px_tnx)

    if not series_list:
        return np.nan, {}

    combined = pd.concat(series_list).sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]
    combined = combined[(combined > 0.0) & (combined < 25.0)]
    if combined.empty:
        return np.nan, {}

    latest_dec = float(combined.iloc[-1]) / 100.0
    by_year: dict[int, float] = {}
    for yr, grp in combined.groupby(combined.index.year):
        if not grp.empty:
            by_year[int(yr)] = float(grp.iloc[-1]) / 100.0
    return latest_dec, by_year


def get_constituents() -> pd.DataFrame:
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    r = requests.get(
        url,
        headers={"User-Agent": "AIEquityDashboard/1.0"},
        timeout=30,
    )
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    table = soup.find("table", id="constituents")
    if table is None:
        raise RuntimeError("Could not find S&P 500 constituents table")

    rows = []
    for tr in table.find_all("tr")[1:]:
        cells = [
            td.get_text(" ", strip=True)
            for td in tr.find_all(["td", "th"])
        ]
        if len(cells) < 4:
            continue
        rows.append(
            {
                "ticker": cells[0].replace(".", "-"),
                "security": cells[1],
                "sector": cells[2],
                "sub_industry": cells[3],
            }
        )

    df = pd.DataFrame(rows)
    df = (
        df[df["sector"].isin(SECTOR_ORDER)]
        .drop_duplicates("ticker")
        .reset_index(drop=True)
    )
    if len(df) < 450:
        raise RuntimeError(f"Unexpected S&P 500 universe size: {len(df)}")
    return df


def _fdic_json(endpoint: str, params: dict, timeout: int = 30) -> dict:
    """Small resilient wrapper around the official FDIC BankFind Suite API."""
    last_exc = None
    for attempt in range(3):
        try:
            r = requests.get(
                f"{FDIC_API}/{endpoint}",
                params=params,
                headers={"User-Agent": "AIEquityDashboard/1.0"},
                timeout=timeout,
            )
            r.raise_for_status()
            payload = r.json()
            return payload if isinstance(payload, dict) else {}
        except Exception as exc:
            last_exc = exc
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"FDIC API {endpoint} failed: {last_exc}")


def _payload_rows(payload: dict) -> list[dict]:
    rows = []
    for item in payload.get("data", []) if isinstance(payload, dict) else []:
        if isinstance(item, dict):
            row = item.get("data") if isinstance(item.get("data"), dict) else item
            if isinstance(row, dict):
                rows.append(row)
    return rows


def _bank_search_tokens(security: str) -> list[str]:
    cleaned = re.sub(
        r"\b(Corporation|Corp\.?|Incorporated|Inc\.?|Company|Co\.?|Bancorp|Bancshares|Financial|Group|Holdings?|Services|The|Of|And)\b",
        " ",
        str(security),
        flags=re.I,
    )
    return [tok.lower() for tok in re.findall(r"[A-Za-z0-9]+", cleaned) if len(tok) >= 3]


def _resolve_primary_fdic_bank(ticker: str, security: str, sub_industry: str) -> dict | None:
    cert_override = BANK_FDIC_CERTS.get(ticker)
    if cert_override is not None:
        payload = _fdic_json(
            "institutions",
            {
                "filters": f"CERT:{int(cert_override)}",
                "fields": "NAME,CERT,ACTIVE,ASSET,REPDTE,FED_RSSD",
                "limit": 5,
                "format": "json",
            },
        )
        for row in _payload_rows(payload):
            active = str(row.get("ACTIVE", "")).strip()
            cert = finite(row.get("CERT"))
            if active in {"1", "1.0", "True", "true"} and np.isfinite(cert):
                return row
        return None

    # Only attempt name fallback for actual banks; asset managers without an
    # explicit bank CERT mapping must not fuzzy-match unrelated institutions.
    if sub_industry not in {"Diversified Banks", "Regional Banks"}:
        return None

    tokens = _bank_search_tokens(security)
    if not tokens:
        return None
    hint = " ".join(tokens)
    payload = _fdic_json(
        "institutions",
        {
            "search": f'NAME:"{hint}"',
            "fields": "NAME,CERT,ACTIVE,ASSET,REPDTE,FED_RSSD",
            "limit": 25,
            "sort_by": "ASSET",
            "sort_order": "DESC",
            "format": "json",
        },
    )
    candidates = []
    for row in _payload_rows(payload):
        active = str(row.get("ACTIVE", "")).strip()
        cert = finite(row.get("CERT"))
        asset = finite(row.get("ASSET"))
        name_lower = str(row.get("NAME", "")).lower()
        if active not in {"1", "1.0", "True", "true"} or not np.isfinite(cert):
            continue
        # Require every distinctive token from the listed issuer name to appear
        # in the FDIC institution name so generic words never match mega-banks.
        if not all(re.search(rf"\b{re.escape(tok)}\b", name_lower) for tok in tokens):
            continue
        candidates.append((asset if np.isfinite(asset) else -1.0, row))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def _fetch_fdic_bank_history(cert: int, limit: int = 24) -> pd.DataFrame:
    fields = "NAME,CERT,REPDTE,ASSET,LNLSGR,NIMY,NCLNLSR,IDT1CER"
    payload = _fdic_json(
        "financials",
        {
            "filters": f"CERT:{int(cert)}",
            "fields": fields,
            "limit": max(24, min(int(limit), 100)),
            "sort_by": "REPDTE",
            "sort_order": "DESC",
            "format": "json",
        },
        timeout=45,
    )
    rows = _payload_rows(payload)
    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    if "REPDTE" not in df.columns:
        return pd.DataFrame()
    df["report_date"] = pd.to_datetime(
        df["REPDTE"].astype(str),
        format="%Y%m%d",
        errors="coerce",
    )
    for col in ["ASSET", "LNLSGR", "NIMY", "NCLNLSR", "IDT1CER"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan
    return (
        df.dropna(subset=["report_date"])
        .sort_values("report_date")
        .drop_duplicates("report_date", keep="last")
        .tail(limit)
        .reset_index(drop=True)
    )


def build_financial_bank_metrics(constituents: pd.DataFrame) -> dict:
    """Build bank-only NIM, NPL and CET1 metrics from FDIC Call Report data.

    Scope: current S&P 500 Financials constituents whose GICS sub-industry is
    bank-like (or explicitly mapped to a verified primary FDIC-insured bank
    subsidiary). Each FDIC CERT is counted at most once. NIM and CET1 are
    asset-weighted; NPL is gross-loan-weighted. All FDIC ratios arrive in
    percentage points and are converted to unit fractions for the dashboard.
    """
    bank_universe = constituents.loc[
        (constituents["sector"] == "Financials")
        & (
            constituents["sub_industry"].isin(BANK_SUBINDUSTRIES)
            | constituents["ticker"].isin(BANK_FDIC_CERTS)
        ),
        ["ticker", "security", "sub_industry"],
    ].copy()

    resolved = []
    histories = []
    seen_certs: set[int] = set()
    for _, rec in bank_universe.iterrows():
        ticker = str(rec["ticker"])
        security = str(rec["security"])
        sub_industry = str(rec["sub_industry"])
        try:
            bank = _resolve_primary_fdic_bank(ticker, security, sub_industry)
            if not bank:
                continue
            cert = int(float(bank["CERT"]))
            if cert in seen_certs:
                print(f"WARN FDIC duplicate CERT {cert} skipped for {ticker}")
                continue
            hist = _fetch_fdic_bank_history(cert, limit=24)
            if hist.empty:
                print(f"WARN FDIC no financials: {ticker} CERT {cert}")
                continue
            seen_certs.add(cert)
            hist["ticker"] = ticker
            hist["security"] = security
            hist["fdic_name"] = bank.get("NAME")
            hist["cert"] = cert
            histories.append(hist)
            resolved.append({
                "ticker": ticker,
                "security": security,
                "sub_industry": sub_industry,
                "fdic_name": bank.get("NAME"),
                "cert": cert,
            })
            time.sleep(0.15)
        except Exception as exc:
            print(f"WARN FDIC {ticker}: {exc}")

    if not histories:
        return {
            "ok": False,
            "matched": resolved,
            "candidate_count": int(len(bank_universe)),
            "quarterly_history": pd.DataFrame(),
        }

    panel = pd.concat(histories, ignore_index=True)
    dates = sorted(panel["report_date"].dropna().unique())
    quarter_rows = []
    for dt in dates:
        q = panel.loc[panel["report_date"] == dt].copy()
        if q.empty:
            continue

        nim_rows = q.dropna(subset=["NIMY", "ASSET"])
        cet1_rows = q.dropna(subset=["IDT1CER", "ASSET"])
        npl_rows = q.dropna(subset=["NCLNLSR", "LNLSGR"])

        nim = (
            np.average(nim_rows["NIMY"], weights=nim_rows["ASSET"]) / 100.0
            if len(nim_rows) and nim_rows["ASSET"].sum() > 0
            else np.nan
        )
        cet1 = (
            np.average(cet1_rows["IDT1CER"], weights=cet1_rows["ASSET"]) / 100.0
            if len(cet1_rows) and cet1_rows["ASSET"].sum() > 0
            else np.nan
        )
        npl = (
            np.average(npl_rows["NCLNLSR"], weights=npl_rows["LNLSGR"]) / 100.0
            if len(npl_rows) and npl_rows["LNLSGR"].sum() > 0
            else np.nan
        )

        quarter_rows.append({
            "report_date": pd.Timestamp(dt),
            "nim": nim,
            "npl_ratio": npl,
            "cet1_ratio": cet1,
            "nim_count": int(len(nim_rows)),
            "npl_count": int(len(npl_rows)),
            "cet1_count": int(len(cet1_rows)),
        })

    qdf = pd.DataFrame(quarter_rows).dropna(
        how="all",
        subset=["nim", "npl_ratio", "cet1_ratio"],
    )
    if qdf.empty:
        return {
            "ok": False,
            "matched": resolved,
            "candidate_count": int(len(bank_universe)),
            "quarterly_history": pd.DataFrame(),
        }

    qdf = qdf.sort_values("report_date").reset_index(drop=True)
    # Require the latest quarter to have broad bank participation so an early
    # partial Call Report filing by 1-2 banks does not distort the headline.
    min_latest_banks = max(3, int(len(resolved) * 0.5))
    complete_q = qdf.loc[qdf[["nim_count", "npl_count", "cet1_count"]].max(axis=1) >= min_latest_banks]
    if not complete_q.empty:
        qdf = complete_q.reset_index(drop=True)

    latest = qdf.iloc[-1]
    trailing = qdf.tail(20).copy()
    avg = {
        key: float(pd.to_numeric(trailing[key], errors="coerce").dropna().mean())
        if pd.to_numeric(trailing[key], errors="coerce").notna().any()
        else np.nan
        for key in ["nim", "npl_ratio", "cet1_ratio"]
    }
    history_out = trailing.copy()
    history_out["report_date"] = pd.to_datetime(history_out["report_date"]).dt.strftime("%Y-%m-%d")
    return {
        "ok": True,
        "report_date": pd.Timestamp(latest["report_date"]).strftime("%Y-%m-%d"),
        "nim": finite(latest["nim"]),
        "npl_ratio": finite(latest["npl_ratio"]),
        "cet1_ratio": finite(latest["cet1_ratio"]),
        "nim_5y_avg": avg["nim"],
        "npl_ratio_5y_avg": avg["npl_ratio"],
        "cet1_ratio_5y_avg": avg["cet1_ratio"],
        "history_quarters": int(len(trailing)),
        "matched_count": int(len(resolved)),
        "candidate_count": int(len(bank_universe)),
        "latest_counts": {
            "nim": int(latest["nim_count"]),
            "npl": int(latest["npl_count"]),
            "cet1": int(latest["cet1_count"]),
        },
        "matched": resolved,
        "quarterly_history": history_out,
    }


def stmt(obj, kind: str, freq: str) -> pd.DataFrame:
    try:
        getter = {
            "income": obj.get_income_stmt,
            "cashflow": obj.get_cash_flow,
            "balance": obj.get_balance_sheet,
        }[kind]
        df = getter(freq=freq)
        return df if isinstance(df, pd.DataFrame) else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def series(df: pd.DataFrame, key: str) -> pd.Series:
    if df is None or df.empty:
        return pd.Series(dtype=float)
    for name in ALIASES[key]:
        if name in df.index:
            s = pd.to_numeric(df.loc[name], errors="coerce")
            s.index = pd.to_datetime(s.index, errors="coerce")
            return s.dropna().sort_index(ascending=False)
    return pd.Series(dtype=float)


def nearest_value(s: pd.Series, date: pd.Timestamp, days: int = 75):
    if s is None or s.empty:
        return np.nan
    idx = pd.to_datetime(s.index, errors="coerce")
    diffs = np.abs((idx - pd.Timestamp(date)).days)
    if len(diffs) == 0:
        return np.nan
    pos = int(np.argmin(diffs))
    if diffs[pos] > days:
        return np.nan
    return finite(s.iloc[pos])


def ttm(s: pd.Series):
    if s is None or s.empty:
        return np.nan
    vals = (
        pd.to_numeric(s, errors="coerce")
        .dropna()
        .sort_index(ascending=False)
        .head(4)
    )
    if len(vals) < 4:
        return np.nan
    idx = pd.to_datetime(vals.index, errors="coerce")
    if idx.isna().any():
        return np.nan
    span_days = int((idx.max() - idx.min()).days)
    # Four consecutive quarterly reports span ~270 days (3 intervals of ~91d).
    # Reject gaps (e.g. missing quarter or semi-annual rows spanning >400d).
    if span_days < 240 or span_days > 400:
        return np.nan
    return float(vals.sum())


def latest(s: pd.Series):
    if s is None or s.empty:
        return np.nan
    vals = pd.to_numeric(s, errors="coerce").dropna().sort_index(ascending=False)
    return finite(vals.iloc[0]) if len(vals) else np.nan


def tax_rate(tax, pretax):
    r = safe_div(tax, pretax)
    if not np.isfinite(r):
        return 0.21
    return min(max(r, 0.0), 0.40)


def price_on_or_before(price_series: pd.Series, date: pd.Timestamp):
    if price_series is None or price_series.empty:
        return np.nan
    s = price_series.dropna().copy()
    s.index = pd.to_datetime(s.index).tz_localize(None)
    eligible = s.loc[s.index <= pd.Timestamp(date).tz_localize(None)]
    if eligible.empty:
        return np.nan
    return finite(eligible.iloc[-1])


def extract_company(ticker: str, sector_name: str, prices: pd.DataFrame) -> dict:
    obj = yf.Ticker(ticker)

    ia = stmt(obj, "income", "yearly")
    ca = stmt(obj, "cashflow", "yearly")
    ba = stmt(obj, "balance", "yearly")
    iq = stmt(obj, "income", "quarterly")
    cq = stmt(obj, "cashflow", "quarterly")
    bq = stmt(obj, "balance", "quarterly")

    try:
        fi = obj.fast_info
        mcap = finite(
            fi.get("market_cap")
            if hasattr(fi, "get")
            else fi.market_cap
        )
        current_price = finite(
            fi.get("last_price")
            if hasattr(fi, "get")
            else fi.last_price
        )
    except Exception:
        mcap, current_price = np.nan, np.nan

    q = {
        k: series(
            iq
            if k in {"revenue", "net_income", "ebit", "ebitda", "tax", "pretax", "interest_expense"}
            else cq
            if k in {"cfo", "capex", "depr", "dividends_paid", "repurchase", "issuance", "net_stock_issuance"}
            else bq,
            k,
        )
        for k in ALIASES
    }
    a = {
        k: series(
            ia
            if k in {"revenue", "net_income", "ebit", "ebitda", "tax", "pretax", "interest_expense"}
            else ca
            if k in {"cfo", "capex", "depr", "dividends_paid", "repurchase", "issuance", "net_stock_issuance"}
            else ba,
            k,
        )
        for k in ALIASES
    }

    revenue = ttm(q["revenue"])
    net_income = ttm(q["net_income"])
    ebit = ttm(q["ebit"])
    ebitda = ttm(q["ebitda"])
    depr = ttm(q["depr"])
    if not np.isfinite(ebitda) and np.isfinite(ebit) and np.isfinite(depr):
        ebitda = ebit + abs(depr)

    cfo = ttm(q["cfo"])
    capex_raw = ttm(q["capex"])
    capex = abs(capex_raw) if np.isfinite(capex_raw) else np.nan
    dividends_raw = ttm(q["dividends_paid"])
    dividends_paid = abs(dividends_raw) if np.isfinite(dividends_raw) else np.nan
    net_buyback = _compute_net_buyback(
        ttm(q["repurchase"]),
        ttm(q["issuance"]),
        ttm(q["net_stock_issuance"]),
    )

    debt = latest(q["debt"])
    cash = latest(q["cash"])
    equity = latest(q["equity"])
    assets = latest(q["assets"])
    goodwill = latest(q["goodwill"])
    intangibles = latest(q["intangibles"])
    goodwill_intangibles = latest(q["goodwill_intangibles"])
    interest_expense = ttm(q["interest_expense"])
    invested = latest(q["invested"])

    if not np.isfinite(debt):
        debt = latest(a["debt"])
    if not np.isfinite(cash):
        cash = latest(a["cash"])
    if not np.isfinite(equity):
        equity = latest(a["equity"])
    if not np.isfinite(assets):
        assets = latest(a["assets"])
    if not np.isfinite(goodwill):
        goodwill = latest(a["goodwill"])
    if not np.isfinite(intangibles):
        intangibles = latest(a["intangibles"])
    if not np.isfinite(goodwill_intangibles):
        goodwill_intangibles = latest(a["goodwill_intangibles"])
    if not np.isfinite(dividends_paid):
        div_y = latest(a["dividends_paid"])
        dividends_paid = abs(div_y) if np.isfinite(div_y) else np.nan
    if not np.isfinite(net_buyback):
        net_buyback = _compute_net_buyback(
            latest(a["repurchase"]),
            latest(a["issuance"]),
            latest(a["net_stock_issuance"]),
        )
    if not np.isfinite(interest_expense):
        interest_expense = nearest_value(a["interest_expense"], a["interest_expense"].index[0]) if not a["interest_expense"].empty else np.nan
    if np.isfinite(debt) and np.isfinite(equity):
        invested = debt + equity - (cash if np.isfinite(cash) else 0.0)
    elif not np.isfinite(invested):
        invested = latest(a["invested"])

    tr = tax_rate(ttm(q["tax"]), ttm(q["pretax"]))
    nopat = ebit * (1.0 - tr) if np.isfinite(ebit) else np.nan

    if np.isfinite(goodwill_intangibles):
        intangible_total = goodwill_intangibles
    else:
        intangible_total = (
            (goodwill if np.isfinite(goodwill) else 0.0)
            + (intangibles if np.isfinite(intangibles) else 0.0)
        )
    tangible_equity = (
        equity - intangible_total
        if np.isfinite(equity)
        else np.nan
    )

    current_shares = latest(q["shares"])
    if not np.isfinite(current_shares):
        current_shares = latest(a["shares"])
    if (
        not np.isfinite(current_shares)
        and np.isfinite(mcap)
        and np.isfinite(current_price)
        and current_price > 0
    ):
        current_shares = mcap / current_price

    # fast_info can be incomplete/rate-limited in GitHub Actions. Use the
    # already-downloaded bulk close history as a deterministic price fallback,
    # then infer market cap from the latest reported share count.
    if (not np.isfinite(current_price)) and ticker in prices.columns:
        px_vals = pd.to_numeric(prices[ticker], errors="coerce").dropna()
        if not px_vals.empty:
            current_price = finite(px_vals.iloc[-1])
    if (
        not np.isfinite(mcap)
        and np.isfinite(current_shares)
        and np.isfinite(current_price)
        and current_price > 0
    ):
        mcap = current_shares * current_price

    current = {
        "ticker": ticker,
        "sector": sector_name,
        "market_cap": mcap,
        "shares": current_shares,
        "revenue": revenue,
        "net_income": net_income,
        "forward_net_income": np.nan,
        "peg_ratio": np.nan,
        "ebitda": ebitda,
        "ebit": ebit,
        "cfo": cfo,
        "capex": capex,
        "debt": debt,
        "cash": cash,
        "equity": equity,
        "assets": assets,
        "tangible_equity": tangible_equity,
        "dividends_paid": dividends_paid,
        "net_buyback": net_buyback,
        "interest_expense": abs(interest_expense) if np.isfinite(interest_expense) else np.nan,
        "depreciation": abs(depr) if np.isfinite(depr) else np.nan,
        "ffo_proxy": (
            net_income + abs(depr)
            if np.isfinite(net_income) and np.isfinite(depr)
            else np.nan
        ),
        "invested_capital": invested,
        "nopat": nopat,
    }

    years = []
    annual_dates = set()
    for key in [
        "revenue",
        "net_income",
        "ebit",
        "ebitda",
        "cfo",
        "capex",
        "dividends_paid",
        "repurchase",
        "issuance",
        "net_stock_issuance",
        "debt",
        "equity",
        "assets",
        "goodwill",
        "intangibles",
        "goodwill_intangibles",
        "interest_expense",
        "depr",
    ]:
        annual_dates.update(
            pd.to_datetime(a[key].index, errors="coerce").dropna().tolist()
        )
    annual_dates = sorted(annual_dates, reverse=True)[:6]
    price_series = (
        prices[ticker]
        if ticker in prices.columns
        else pd.Series(dtype=float)
    )

    for d in annual_dates:
        rev = nearest_value(a["revenue"], d)
        ni = nearest_value(a["net_income"], d)
        eb = nearest_value(a["ebit"], d)
        ebitda_y = nearest_value(a["ebitda"], d)
        dep_y = nearest_value(a["depr"], d)
        if (
            not np.isfinite(ebitda_y)
            and np.isfinite(eb)
            and np.isfinite(dep_y)
        ):
            ebitda_y = eb + abs(dep_y)

        cfo_y = nearest_value(a["cfo"], d)
        cap_y_raw = nearest_value(a["capex"], d)
        cap_y = abs(cap_y_raw) if np.isfinite(cap_y_raw) else np.nan
        div_y_raw = nearest_value(a["dividends_paid"], d)
        div_y = abs(div_y_raw) if np.isfinite(div_y_raw) else np.nan
        net_buyback_y = _compute_net_buyback(
            nearest_value(a["repurchase"], d),
            nearest_value(a["issuance"], d),
            nearest_value(a["net_stock_issuance"], d),
        )
        debt_y = nearest_value(a["debt"], d)
        cash_y = nearest_value(a["cash"], d)
        eq_y = nearest_value(a["equity"], d)
        assets_y = nearest_value(a["assets"], d)
        goodwill_y = nearest_value(a["goodwill"], d)
        intangibles_y = nearest_value(a["intangibles"], d)
        goodwill_intangibles_y = nearest_value(a["goodwill_intangibles"], d)
        if np.isfinite(goodwill_intangibles_y):
            intangible_total_y = goodwill_intangibles_y
        else:
            intangible_total_y = (
                (goodwill_y if np.isfinite(goodwill_y) else 0.0)
                + (intangibles_y if np.isfinite(intangibles_y) else 0.0)
            )
        tangible_equity_y = (
            eq_y - intangible_total_y
            if np.isfinite(eq_y)
            else np.nan
        )
        interest_y = nearest_value(a["interest_expense"], d)
        if np.isfinite(debt_y) and np.isfinite(eq_y):
            inv_y = debt_y + eq_y - (
                cash_y if np.isfinite(cash_y) else 0.0
            )
        else:
            inv_y = nearest_value(a["invested"], d)

        tr_y = tax_rate(
            nearest_value(a["tax"], d),
            nearest_value(a["pretax"], d),
        )
        nopat_y = eb * (1.0 - tr_y) if np.isfinite(eb) else np.nan
        shares_y = nearest_value(a["shares"], d)
        if not np.isfinite(shares_y):
            shares_y = current_shares

        px_y = price_on_or_before(price_series, pd.Timestamp(d))
        mcap_y = (
            shares_y * px_y
            if np.isfinite(shares_y) and np.isfinite(px_y)
            else np.nan
        )

        years.append(
            {
                "ticker": ticker,
                "sector": sector_name,
                "year": int(pd.Timestamp(d).year),
                "market_cap": mcap_y,
                "shares": shares_y,
                "revenue": rev,
                "net_income": ni,
                "ebitda": ebitda_y,
                "ebit": eb,
                "cfo": cfo_y,
                "capex": cap_y,
                "debt": debt_y,
                "cash": cash_y,
                "equity": eq_y,
                "assets": assets_y,
                "tangible_equity": tangible_equity_y,
                "dividends_paid": div_y,
                "net_buyback": net_buyback_y,
                "interest_expense": abs(interest_y) if np.isfinite(interest_y) else np.nan,
                "depreciation": abs(dep_y) if np.isfinite(dep_y) else np.nan,
                "ffo_proxy": (
                    ni + abs(dep_y)
                    if np.isfinite(ni) and np.isfinite(dep_y)
                    else np.nan
                ),
                "invested_capital": inv_y,
                "nopat": nopat_y,
            }
        )

    time.sleep(0.05)
    return {"current": current, "history": years}


def aggregate(
    rows: list[dict],
    sector_name: str,
    *,
    sector_cap_map: dict[str, float] | None = None,
    sector_total_cap: float | None = None,
    sector_constituent_count: int | None = None,
    tnx_yield: float | None = None,
) -> dict:
    def eligible(*fields):
        return [
            r
            for r in rows
            if all(np.isfinite(finite(r.get(f))) for f in fields)
        ]

    def s(rs, field):
        if not rs:
            return np.nan
        return float(np.nansum([finite(r.get(field)) for r in rs]))

    def pos_div(num, den):
        den_f = finite(den)
        return safe_div(num, den_f) if np.isfinite(den_f) and den_f > 0 else np.nan

    total_cap_rows = eligible("market_cap")
    total_cap = s(total_cap_rows, "market_cap")
    core_rows = eligible("market_cap", "revenue", "cfo")
    if sector_cap_map and sector_total_cap and np.isfinite(sector_total_cap) and sector_total_cap > 0:
        covered_current_cap = float(
            np.nansum([finite(sector_cap_map.get(str(r.get("ticker")))) for r in core_rows])
        )
        coverage = safe_div(covered_current_cap, sector_total_cap)
    else:
        coverage = safe_div(s(core_rows, "market_cap"), total_cap)

    constituent_coverage = (
        safe_div(len(core_rows), sector_constituent_count)
        if sector_constituent_count and sector_constituent_count > 0
        else np.nan
    )

    pe_rows = eligible("market_cap", "net_income")
    pe = pos_div(s(pe_rows, "market_cap"), s(pe_rows, "net_income"))

    fwd_rows = eligible("market_cap", "forward_net_income")
    forward_pe = pos_div(
        s(fwd_rows, "market_cap"),
        s(fwd_rows, "forward_net_income"),
    )
    # Apples-to-apples Non-GAAP consensus FY1 -> FY2 growth (eliminates GAAP vs Non-GAAP distortion)
    fy1_fg_rows = eligible("market_cap", "fy1_net_income", "forward_net_income")
    fy1_ni_fg = s(fy1_fg_rows, "fy1_net_income")
    fy2_ni_fg = s(fy1_fg_rows, "forward_net_income")
    if (
        fy1_fg_rows
        and np.isfinite(fy1_ni_fg)
        and fy1_ni_fg > 0
        and np.isfinite(fy2_ni_fg)
        and fy2_ni_fg > 0
    ):
        forward_eps_growth = fy2_ni_fg / fy1_ni_fg - 1.0
    else:
        fg_rows = eligible("market_cap", "net_income", "forward_net_income")
        ttm_ni_fg = s(fg_rows, "net_income")
        fwd_ni_fg = s(fg_rows, "forward_net_income")
        forward_eps_growth = (
            (fwd_ni_fg / ttm_ni_fg - 1.0)
            if np.isfinite(ttm_ni_fg) and ttm_ni_fg > 0 and np.isfinite(fwd_ni_fg) and fwd_ni_fg > 0
            else np.nan
        )

    # Sector PEG: prefer market-cap-weighted 5Y consensus PEG when coverage >= 30%,
    # else compute Forward P/E divided by apples-to-apples consensus FY1->FY2 growth (%).
    peg_rows = [
        r
        for r in eligible("market_cap", "peg_ratio")
        if 0.05 <= finite(r.get("peg_ratio")) <= 15.0 and finite(r.get("market_cap")) > 0
    ]
    peg_cap = s(peg_rows, "market_cap")
    if peg_rows and np.isfinite(total_cap) and total_cap > 0 and peg_cap >= 0.30 * total_cap:
        peg_ratio = float(
            np.nansum([finite(r["market_cap"]) * finite(r["peg_ratio"]) for r in peg_rows]) / peg_cap
        )
    elif (
        np.isfinite(forward_pe)
        and forward_pe > 0
        and np.isfinite(forward_eps_growth)
        and forward_eps_growth >= 0.02
    ):
        cand_peg = forward_pe / (forward_eps_growth * 100.0)
        peg_ratio = cand_peg if 0.10 <= cand_peg <= 15.0 else np.nan
    else:
        peg_ratio = np.nan

    tnx_f = finite(tnx_yield)
    erp_10y = (
        (1.0 / pe) - tnx_f
        if np.isfinite(pe) and pe > 0 and np.isfinite(tnx_f)
        else np.nan
    )

    ev_sales_rows = eligible("market_cap", "debt", "cash", "revenue")
    ev_sales_num = (
        s(ev_sales_rows, "market_cap")
        + s(ev_sales_rows, "debt")
        - s(ev_sales_rows, "cash")
        if ev_sales_rows
        else np.nan
    )
    ev_sales = pos_div(ev_sales_num, s(ev_sales_rows, "revenue"))

    ev_ebit_rows = eligible("market_cap", "debt", "cash", "ebit")
    ev_ebit_num = (
        s(ev_ebit_rows, "market_cap")
        + s(ev_ebit_rows, "debt")
        - s(ev_ebit_rows, "cash")
        if ev_ebit_rows
        else np.nan
    )
    ev_ebit = pos_div(ev_ebit_num, s(ev_ebit_rows, "ebit"))

    ev_rows = eligible("market_cap", "debt", "cash", "ebitda")
    ev = (
        s(ev_rows, "market_cap")
        + s(ev_rows, "debt")
        - s(ev_rows, "cash")
        if ev_rows
        else np.nan
    )
    ev_ebitda = pos_div(ev, s(ev_rows, "ebitda"))

    ev_fcf_rows = eligible("market_cap", "debt", "cash", "cfo", "capex")
    ev_fcf_num = (
        s(ev_fcf_rows, "market_cap")
        + s(ev_fcf_rows, "debt")
        - s(ev_fcf_rows, "cash")
        if ev_fcf_rows
        else np.nan
    )
    ev_fcf_den = (
        s(ev_fcf_rows, "cfo") - s(ev_fcf_rows, "capex")
        if ev_fcf_rows
        else np.nan
    )
    ev_fcf = pos_div(ev_fcf_num, ev_fcf_den)

    lev_rows = eligible("debt", "cash", "ebitda")
    net_debt_ebitda = pos_div(
        s(lev_rows, "debt") - s(lev_rows, "cash"),
        s(lev_rows, "ebitda"),
    )

    cfo_rows = eligible("cfo", "revenue")
    cfo_margin = pos_div(
        s(cfo_rows, "cfo"),
        s(cfo_rows, "revenue"),
    )

    cap_rows = eligible("capex", "cfo")
    capex_cfo = pos_div(
        s(cap_rows, "capex"),
        s(cap_rows, "cfo"),
    )

    fcf_rows = eligible("cfo", "capex", "revenue")
    fcf = (
        s(fcf_rows, "cfo") - s(fcf_rows, "capex")
        if fcf_rows
        else np.nan
    )
    fcf_margin = pos_div(fcf, s(fcf_rows, "revenue"))

    fcfy_rows = eligible("cfo", "capex", "market_cap")
    fcf_yield = pos_div(
        s(fcfy_rows, "cfo") - s(fcfy_rows, "capex"),
        s(fcfy_rows, "market_cap"),
    )

    roic_rows = eligible("nopat", "invested_capital")
    roic = pos_div(
        s(roic_rows, "nopat"),
        s(roic_rows, "invested_capital"),
    )

    margin_rows = eligible("ebitda", "revenue")
    ebitda_margin = pos_div(
        s(margin_rows, "ebitda"),
        s(margin_rows, "revenue"),
    )

    roe_rows = eligible("net_income", "equity")
    roe = pos_div(
        s(roe_rows, "net_income"),
        s(roe_rows, "equity"),
    )

    roa_rows = eligible("net_income", "assets")
    roa = pos_div(
        s(roa_rows, "net_income"),
        s(roa_rows, "assets"),
    )

    margin_rows_fin = eligible("net_income", "revenue")
    net_margin = pos_div(
        s(margin_rows_fin, "net_income"),
        s(margin_rows_fin, "revenue"),
    )

    mcap_assets_rows = eligible("market_cap", "assets")
    market_cap_assets = pos_div(
        s(mcap_assets_rows, "market_cap"),
        s(mcap_assets_rows, "assets"),
    )

    revenue_assets_rows = eligible("revenue", "assets")
    revenue_assets = pos_div(
        s(revenue_assets_rows, "revenue"),
        s(revenue_assets_rows, "assets"),
    )

    pb_rows = eligible("market_cap", "equity")
    p_book = pos_div(s(pb_rows, "market_cap"), s(pb_rows, "equity"))

    ptbv_rows = eligible("market_cap", "tangible_equity")
    p_tbv = pos_div(s(ptbv_rows, "market_cap"), s(ptbv_rows, "tangible_equity"))

    rotce_rows = eligible("net_income", "tangible_equity")
    rotce = pos_div(s(rotce_rows, "net_income"), s(rotce_rows, "tangible_equity"))

    div_rows = eligible("dividends_paid", "market_cap")
    dividend_yield = pos_div(
        s(div_rows, "dividends_paid"),
        s(div_rows, "market_cap"),
    )

    nb_rows = eligible("market_cap", "cfo")
    if not nb_rows:
        nb_rows = eligible("market_cap", "net_buyback")
    has_nb = any(np.isfinite(finite(r.get("net_buyback"))) for r in nb_rows)
    if nb_rows and has_nb:
        nb_total = float(
            np.nansum([
                finite(r.get("net_buyback")) if np.isfinite(finite(r.get("net_buyback"))) else 0.0
                for r in nb_rows
            ])
        )
        net_buyback_yield = pos_div(nb_total, s(nb_rows, "market_cap"))
    else:
        net_buyback_yield = np.nan

    if np.isfinite(dividend_yield) and np.isfinite(net_buyback_yield):
        shareholder_yield = dividend_yield + net_buyback_yield
    elif np.isfinite(dividend_yield):
        shareholder_yield = dividend_yield
    elif np.isfinite(net_buyback_yield):
        shareholder_yield = net_buyback_yield
    else:
        shareholder_yield = np.nan

    # Specialized disclosure metrics populated via dedicated regulatory APIs.
    nim = np.nan
    npl_ratio = np.nan
    cet1_ratio = np.nan

    asset_rows = eligible("debt", "assets")
    debt_assets = pos_div(
        s(asset_rows, "debt"),
        s(asset_rows, "assets"),
    )

    equity_asset_rows = eligible("equity", "assets")
    equity_assets = pos_div(
        s(equity_asset_rows, "equity"),
        s(equity_asset_rows, "assets"),
    )
    assets_equity = pos_div(
        s(equity_asset_rows, "assets"),
        s(equity_asset_rows, "equity"),
    )

    intcov_rows = eligible("ebit", "interest_expense")
    interest_coverage = pos_div(
        s(intcov_rows, "ebit"),
        s(intcov_rows, "interest_expense"),
    )

    ffo_rows = eligible("ffo_proxy", "market_cap")
    ffo_proxy_total = s(ffo_rows, "ffo_proxy")
    ffo_proxy_yield = pos_div(
        ffo_proxy_total,
        s(ffo_rows, "market_cap"),
    )
    p_ffo_proxy = pos_div(s(ffo_rows, "market_cap"), ffo_proxy_total)

    if sector_name == "Financials":
        ev_sales = np.nan
        ev_ebit = np.nan
        ev_ebitda = np.nan
        ev_fcf = np.nan
        net_debt_ebitda = np.nan
        cfo_margin = np.nan
        capex_cfo = np.nan
        fcf_margin = np.nan
        fcf_yield = np.nan
        roic = np.nan
        ebitda_margin = np.nan

    return {
        "pe_ttm": pe,
        "forward_pe": forward_pe,
        "peg_ratio": peg_ratio,
        "forward_eps_growth": forward_eps_growth,
        "erp_10y": erp_10y,
        "ev_sales": ev_sales,
        "ev_ebit": ev_ebit,
        "ev_ebitda": ev_ebitda,
        "ev_fcf": ev_fcf,
        "fcf_yield": fcf_yield,
        "net_debt_ebitda": net_debt_ebitda,
        "cfo_margin": cfo_margin,
        "capex_cfo": capex_cfo,
        "fcf_margin": fcf_margin,
        "roic": roic,
        "ebitda_margin": ebitda_margin,
        "roe": roe,
        "roa": roa,
        "net_margin": net_margin,
        "market_cap_assets": market_cap_assets,
        "revenue_assets": revenue_assets,
        "p_book": p_book,
        "p_tbv": p_tbv,
        "nim": nim,
        "npl_ratio": npl_ratio,
        "cet1_ratio": cet1_ratio,
        "dividend_yield": dividend_yield,
        "net_buyback_yield": net_buyback_yield,
        "shareholder_yield": shareholder_yield,
        "rotce": rotce,
        "debt_assets": debt_assets,
        "equity_assets": equity_assets,
        "assets_equity": assets_equity,
        "interest_coverage": interest_coverage,
        "ffo_proxy_yield": ffo_proxy_yield,
        "p_ffo_proxy": p_ffo_proxy,
        "coverage_pct": coverage,
        "constituent_coverage_pct": constituent_coverage,
        "core_constituents": int(len(core_rows)),
    }


def download_prices(tickers: list[str]) -> pd.DataFrame:
    frames = []
    for i in range(0, len(tickers), 100):
        chunk = tickers[i : i + 100]
        data = yf.download(
            chunk,
            period="7y",
            interval="1d",
            auto_adjust=False,
            progress=False,
            group_by="column",
            threads=True,
        )
        if data.empty:
            continue
        if isinstance(data.columns, pd.MultiIndex):
            close = data["Close"].copy()
        else:
            close = data[["Close"]].rename(columns={"Close": chunk[0]})
        if isinstance(close, pd.Series):
            close = close.to_frame(name=chunk[0])
        frames.append(close)

    if not frames:
        return pd.DataFrame()

    out = pd.concat(frames, axis=1)
    out = out.loc[:, ~out.columns.duplicated()]
    out.index = pd.to_datetime(out.index).tz_localize(None)
    return out.sort_index()


def _dedupe_dual_class(
    rows: list[dict],
    required_fields: tuple[str, ...] = (),
) -> list[dict]:
    """Exclude secondary share classes (e.g. GOOG) when primary class (GOOGL) has valid data."""
    valid_tickers = {
        str(r.get("ticker"))
        for r in rows
        if all(np.isfinite(finite(r.get(f))) for f in required_fields)
    }
    out = []
    for r in rows:
        t = str(r.get("ticker"))
        primary = DUAL_CLASS_PRIMARY.get(t)
        if primary and primary in valid_tickers:
            continue
        out.append(r)
    return out


def _year_end_close(price_series: pd.Series, year: int) -> float:
    """Return December year-end close for a given calendar year, else NaN."""
    if price_series is None or price_series.empty:
        return np.nan
    s = pd.to_numeric(price_series, errors="coerce").dropna().sort_index()
    if s.empty:
        return np.nan
    s.index = pd.to_datetime(s.index).tz_localize(None)
    yr_s = s.loc[s.index.year == int(year)]
    if yr_s.empty or int(pd.Timestamp(yr_s.index[-1]).month) < 12:
        return np.nan
    px = finite(yr_s.iloc[-1])
    return px if np.isfinite(px) and px > 0 else np.nan


def _compute_ytd_return(
    price_series: pd.Series,
    ref_latest_dt: pd.Timestamp | None = None,
) -> float:
    """Return split-adjusted YTD price return using prior calendar year-end close."""
    if price_series is None or price_series.empty:
        return np.nan
    s = pd.to_numeric(price_series, errors="coerce").dropna().sort_index()
    if s.empty:
        return np.nan
    s.index = pd.to_datetime(s.index).tz_localize(None)
    last_dt = pd.Timestamp(s.index[-1])
    last_px = finite(s.iloc[-1])
    if not (np.isfinite(last_px) and last_px > 0):
        return np.nan
    if ref_latest_dt is not None and (pd.Timestamp(ref_latest_dt) - last_dt).days > 14:
        return np.nan
    ytd_year = int(pd.Timestamp(ref_latest_dt).year) if ref_latest_dt is not None else int(last_dt.year)
    base_px = _year_end_close(s, ytd_year - 1)
    if not (np.isfinite(base_px) and base_px > 0):
        return np.nan
    ret = last_px / base_px - 1.0
    return float(ret) if -0.98 <= ret <= 15.0 else np.nan


def _summarize_year_map(yr_map: dict[str, float]) -> tuple[float, float, float, int, str]:
    """Return (avg, low, high, count, compact_json) for a {year_str: float} dict."""
    clean = {
        str(k): round(float(v), 4)
        for k, v in sorted(yr_map.items(), key=lambda kv: int(kv[0]))
        if np.isfinite(finite(v))
    }
    if not clean:
        return np.nan, np.nan, np.nan, 0, "{}"
    vals = list(clean.values())
    return (
        float(np.mean(vals)),
        float(np.min(vals)),
        float(np.max(vals)),
        int(len(vals)),
        json.dumps(clean, ensure_ascii=False, separators=(",", ":")),
    )


def _compute_sector_overview(
    current_rows: list[dict],
    history_rows: list[dict],
    hist_df: pd.DataFrame,
    prices: pd.DataFrame,
    security_map: dict[str, str],
) -> tuple[dict[str, dict], dict]:
    """Compute S&P 500 sector weight, TTM earnings share, sector YTD, 5Y histories, and top/bottom 3 YTD stocks."""
    ref_latest_dt: pd.Timestamp | None = None
    if isinstance(prices, pd.DataFrame) and not prices.empty:
        ref_latest_dt = pd.Timestamp(prices.index.max()).tz_localize(None)
    ytd_year = int(ref_latest_dt.year) if ref_latest_dt is not None else datetime.now(timezone.utc).year

    for r in current_rows:
        t = str(r.get("ticker") or "")
        r["security"] = security_map.get(t, t)
        if isinstance(prices, pd.DataFrame) and t in prices.columns:
            r["ytd_return"] = _compute_ytd_return(prices[t], ref_latest_dt)
        else:
            r["ytd_return"] = np.nan

    # Deduplicate dual-class issuers so Alphabet/Fox/News Corp are never double-counted
    cap_rows = [
        r
        for r in _dedupe_dual_class(current_rows, ("market_cap",))
        if np.isfinite(finite(r.get("market_cap"))) and finite(r.get("market_cap")) > 0
    ]
    ni_rows = [
        r
        for r in _dedupe_dual_class(current_rows, ("market_cap", "net_income"))
        if np.isfinite(finite(r.get("market_cap")))
        and finite(r.get("market_cap")) > 0
        and np.isfinite(finite(r.get("net_income")))
    ]

    sec_caps: dict[str, float] = {
        sec: float(sum(finite(r["market_cap"]) for r in cap_rows if r.get("sector") == sec))
        for sec in SECTOR_ORDER
    }
    sec_nis: dict[str, float] = {
        sec: float(sum(finite(r["net_income"]) for r in ni_rows if r.get("sector") == sec))
        for sec in SECTOR_ORDER
    }
    sp500_total_cap = float(sum(sec_caps.values()))
    sp500_total_ni = float(sum(sec_nis.values()))

    # 1) 5Y historical S&P 500 weights (prior 5 calendar year-ends using split-adjusted year-end close * shares)
    hist_shares_by_ticker: dict[str, dict[int, float]] = {}
    for hr in history_rows:
        t = str(hr.get("ticker") or "")
        yr = hr.get("year")
        sh = finite(hr.get("shares"))
        if t and yr is not None and np.isfinite(sh) and sh > 0:
            hist_shares_by_ticker.setdefault(t, {})[int(yr)] = sh

    weight_hist_by_sec: dict[str, dict[str, float]] = {sec: {} for sec in SECTOR_ORDER}
    prior_5_years = list(range(ytd_year - 5, ytd_year))
    if isinstance(prices, pd.DataFrame) and not prices.empty:
        for yr in prior_5_years:
            sec_ye_caps: dict[str, float] = {sec: 0.0 for sec in SECTOR_ORDER}
            valid_n = 0
            for r in cap_rows:
                t = str(r.get("ticker") or "")
                sec = str(r.get("sector") or "")
                if sec not in sec_ye_caps or t not in prices.columns:
                    continue
                px_ye = _year_end_close(prices[t], yr)
                if not np.isfinite(px_ye):
                    continue
                sh_map = hist_shares_by_ticker.get(t, {})
                if yr in sh_map:
                    sh_ye = sh_map[yr]
                elif sh_map:
                    nearest_yr = min(sh_map.keys(), key=lambda y: abs(y - yr))
                    sh_ye = sh_map[nearest_yr]
                else:
                    sh_ye = finite(r.get("shares"))
                if np.isfinite(sh_ye) and sh_ye > 0:
                    sec_ye_caps[sec] += sh_ye * px_ye
                    valid_n += 1
            tot_ye_cap = float(sum(sec_ye_caps.values()))
            if valid_n >= 400 and tot_ye_cap > 0 and all(sec_ye_caps[s] > 0 for s in SECTOR_ORDER):
                for sec in SECTOR_ORDER:
                    weight_hist_by_sec[sec][str(yr)] = sec_ye_caps[sec] / tot_ye_cap

    # 2) Historical earnings share across complete fiscal years where all 11 sectors passed coverage gates
    earn_hist_by_sec: dict[str, dict[str, float]] = {sec: {} for sec in SECTOR_ORDER}
    if isinstance(hist_df, pd.DataFrame) and not hist_df.empty and {"year", "sector"}.issubset(hist_df.columns):
        complete_all_years = sorted(
            int(yr)
            for yr, grp in hist_df.groupby("year")
            if grp["sector"].nunique() == len(SECTOR_ORDER)
        )[-5:]
        for yr in complete_all_years:
            yr_rows = [r for r in history_rows if r.get("year") == yr]
            yr_ni_rows = [
                r
                for r in _dedupe_dual_class(yr_rows, ("market_cap", "net_income"))
                if np.isfinite(finite(r.get("market_cap")))
                and finite(r.get("market_cap")) > 0
                and np.isfinite(finite(r.get("net_income")))
            ]
            sec_yr_nis = {
                sec: float(sum(finite(r["net_income"]) for r in yr_ni_rows if r.get("sector") == sec))
                for sec in SECTOR_ORDER
            }
            tot_yr_ni = float(sum(sec_yr_nis.values()))
            if tot_yr_ni > 0:
                for sec in SECTOR_ORDER:
                    earn_hist_by_sec[sec][str(yr)] = sec_yr_nis[sec] / tot_yr_ni

    overview_by_sector: dict[str, dict] = {}
    for sec in SECTOR_ORDER:
        sp500_weight = safe_div(sec_caps[sec], sp500_total_cap) if sp500_total_cap > 0 else np.nan
        earnings_share = safe_div(sec_nis[sec], sp500_total_ni) if sp500_total_ni > 0 else np.nan

        etf_ticker = SECTOR_ETFS.get(sec, "")
        etf_ytd = (
            _compute_ytd_return(prices[etf_ticker], ref_latest_dt)
            if isinstance(prices, pd.DataFrame) and etf_ticker in prices.columns
            else np.nan
        )

        # 3) 5Y historical annual returns from SPDR Select Sector ETF (zero survivorship bias)
        ytd_hist_map: dict[str, float] = {}
        if isinstance(prices, pd.DataFrame) and etf_ticker in prices.columns:
            etf_s = prices[etf_ticker]
            for yr in prior_5_years:
                px_end = _year_end_close(etf_s, yr)
                px_prev = _year_end_close(etf_s, yr - 1)
                if np.isfinite(px_end) and np.isfinite(px_prev) and px_prev > 0:
                    ytd_hist_map[str(yr)] = px_end / px_prev - 1.0

        sec_ytd_rows = [
            r
            for r in _dedupe_dual_class(
                [row for row in current_rows if row.get("sector") == sec],
                ("market_cap", "ytd_return"),
            )
            if finite(r.get("market_cap")) > 0 and np.isfinite(finite(r.get("ytd_return")))
        ]

        # Beginning-of-year market-cap weighted constituent YTD (= uncapped GICS sector price return)
        valid_cw = [
            r for r in sec_ytd_rows if (1.0 + finite(r["ytd_return"])) > 0.05
        ]
        sum_now = float(sum(finite(r["market_cap"]) for r in valid_cw))
        sum_y0 = float(
            sum(finite(r["market_cap"]) / (1.0 + finite(r["ytd_return"])) for r in valid_cw)
        )
        if sec_caps[sec] > 0 and sum_now >= 0.70 * sec_caps[sec] and sum_y0 > 0:
            sector_ytd = sum_now / sum_y0 - 1.0
        else:
            sector_ytd = etf_ytd

        ranked_desc = sorted(
            sec_ytd_rows,
            key=lambda r: finite(r["ytd_return"]),
            reverse=True,
        )
        ranked_asc = sorted(
            sec_ytd_rows,
            key=lambda r: finite(r["ytd_return"]),
        )
        top3 = [
            {
                "ticker": str(r["ticker"]),
                "name": str(r.get("security") or r["ticker"]),
                "ytd": round(float(r["ytd_return"]), 4),
            }
            for r in ranked_desc[:3]
        ]
        bottom3 = [
            {
                "ticker": str(r["ticker"]),
                "name": str(r.get("security") or r["ticker"]),
                "ytd": round(float(r["ytd_return"]), 4),
            }
            for r in ranked_asc[:3]
        ]

        w_avg, w_lo, w_hi, w_n, w_json = _summarize_year_map(weight_hist_by_sec[sec])
        e_avg, e_lo, e_hi, e_n, e_json = _summarize_year_map(earn_hist_by_sec[sec])
        y_avg, y_lo, y_hi, y_n, y_json = _summarize_year_map(ytd_hist_map)

        overview_by_sector[sec] = {
            "sp500_weight": sp500_weight,
            "sp500_weight_5y_avg": w_avg,
            "sp500_weight_5y_low": w_lo,
            "sp500_weight_5y_high": w_hi,
            "sp500_weight_history_years": w_n,
            "sp500_weight_history_json": w_json,
            "earnings_share": earnings_share,
            "earnings_share_5y_avg": e_avg,
            "earnings_share_5y_low": e_lo,
            "earnings_share_5y_high": e_hi,
            "earnings_share_history_years": e_n,
            "earnings_share_history_json": e_json,
            "sector_ytd_return": sector_ytd,
            "sector_ytd_5y_avg": y_avg,
            "sector_ytd_5y_low": y_lo,
            "sector_ytd_5y_high": y_hi,
            "sector_ytd_history_years": y_n,
            "sector_ytd_history_json": y_json,
            "sector_etf_ticker": etf_ticker,
            "sector_etf_ytd_return": etf_ytd,
            "sector_market_cap_b": sec_caps[sec] / 1e9 if sec_caps[sec] > 0 else np.nan,
            "sector_net_income_b": sec_nis[sec] / 1e9 if np.isfinite(sec_nis[sec]) else np.nan,
            "top3_ytd_json": json.dumps(top3, ensure_ascii=False, separators=(",", ":")),
            "bottom3_ytd_json": json.dumps(bottom3, ensure_ascii=False, separators=(",", ":")),
        }

    overview_meta = {
        "ytd_year": ytd_year,
        "ytd_as_of": ref_latest_dt.strftime("%Y-%m-%d") if ref_latest_dt is not None else None,
        "sp500_total_market_cap_b": round(sp500_total_cap / 1e9, 2) if sp500_total_cap > 0 else None,
        "sp500_total_net_income_b": round(sp500_total_ni / 1e9, 2) if sp500_total_ni > 0 else None,
    }
    return overview_by_sector, overview_meta


def _upsert_snapshots(summary_df: pd.DataFrame) -> pd.DataFrame:
    snapshot_cols = [
        "as_of",
        "sector",
        "constituents",
        "coverage_pct",
        "sp500_weight",
        "earnings_share",
        "sector_ytd_return",
        "pe_ttm",
        "forward_pe",
        "peg_ratio",
        "forward_eps_growth",
        "erp_10y",
        "ev_sales",
        "ev_ebit",
        "ev_ebitda",
        "ev_fcf",
        "fcf_yield",
        "net_debt_ebitda",
        "cfo_margin",
        "capex_cfo",
        "fcf_margin",
        "roic",
        "ebitda_margin",
        "roe",
        "roa",
        "net_margin",
        "p_book",
        "p_tbv",
        "rotce",
        "nim",
        "npl_ratio",
        "cet1_ratio",
        "dividend_yield",
        "net_buyback_yield",
        "shareholder_yield",
        "debt_assets",
        "equity_assets",
        "interest_coverage",
        "ffo_proxy_yield",
        "p_ffo_proxy",
    ]
    cols = [c for c in snapshot_cols if c in summary_df.columns]
    fresh = summary_df[cols].copy()
    if SNAPSHOTS_PATH.exists():
        try:
            existing = pd.read_csv(SNAPSHOTS_PATH)
        except Exception:
            existing = pd.DataFrame(columns=cols)
    else:
        existing = pd.DataFrame(columns=cols)

    combined = pd.concat([existing, fresh], ignore_index=True)
    combined = (
        combined.drop_duplicates(subset=["as_of", "sector"], keep="last")
        .sort_values(["as_of", "sector"])
        .reset_index(drop=True)
    )
    combined.to_csv(SNAPSHOTS_PATH, index=False)
    return combined


def _enrich_forward_metrics(current_rows: list[dict]) -> None:
    """Phase 2: enrich current_rows with fy1_net_income, forward_net_income & peg_ratio via batched quotes.

    Runs strictly AFTER statement extraction so crumb/quote endpoints can never
    rate-limit or degrade Phase 1 financial statement coverage.
    """
    row_by_ticker = {str(r["ticker"]): r for r in current_rows if r.get("ticker")}
    tickers = list(row_by_ticker.keys())
    if not tickers:
        return

    def _apply_quote(
        r: dict,
        f_pe,
        f_eps,
        raw_peg,
        fy1_pe=None,
        fy1_eps=None,
        trail_pe=None,
    ) -> bool:
        mcap = finite(r.get("market_cap"))
        shares = finite(r.get("shares"))
        updated = False
        f_pe = finite(f_pe)
        f_eps = finite(f_eps)
        fy1_pe = finite(fy1_pe)
        fy1_eps = finite(fy1_eps)
        trail_pe = finite(trail_pe)

        # FY1 (current fiscal year) consensus earnings on Non-GAAP basis
        fy1_ni = np.nan
        if np.isfinite(mcap) and mcap > 0 and np.isfinite(fy1_pe) and 3.5 <= fy1_pe <= 200.0:
            fy1_ni = mcap / fy1_pe
        elif np.isfinite(fy1_eps) and fy1_eps > 0 and np.isfinite(shares) and shares > 0:
            cand_fy1 = fy1_eps * shares
            if np.isfinite(mcap) and mcap > 0 and (mcap / cand_fy1) >= 3.5 and (mcap / cand_fy1) <= 200.0:
                fy1_ni = cand_fy1
        if np.isfinite(fy1_ni):
            r["fy1_net_income"] = fy1_ni

        # FY2 / Forward consensus earnings with strict outlier & split-mismatch guards
        fwd_ni = np.nan
        if np.isfinite(mcap) and mcap > 0 and np.isfinite(f_pe) and 3.5 <= f_pe <= 200.0:
            if not (np.isfinite(trail_pe) and trail_pe > 0 and f_pe < 6.0 and f_pe < 0.25 * trail_pe):
                fwd_ni = mcap / f_pe
        elif np.isfinite(f_eps) and f_eps > 0 and np.isfinite(shares) and shares > 0:
            cand_fni = f_eps * shares
            if np.isfinite(mcap) and mcap > 0 and (mcap / cand_fni) >= 3.5 and (mcap / cand_fni) <= 200.0:
                fwd_ni = cand_fni

        # Reject extreme FY2/FY1 single-stock ratio distortions (>2.5x or <0.35x jump)
        if np.isfinite(fwd_ni) and np.isfinite(fy1_ni) and fy1_ni > 0:
            ratio = fwd_ni / fy1_ni
            if ratio > 2.5 or ratio < 0.35:
                fwd_ni = np.nan

        if np.isfinite(fwd_ni):
            r["forward_net_income"] = fwd_ni
            updated = True

        raw_peg = finite(raw_peg)
        if np.isfinite(raw_peg) and 0.10 <= raw_peg <= 15.0:
            r["peg_ratio"] = raw_peg
        return updated

    # Step 2a: Yahoo v7 batch quote (~11 requests total for all 503 S&P 500 stocks)
    batch_hits = 0
    it_fwd_samples: list[tuple[float, str, float]] = []
    try:
        from yfinance.data import YfData

        yf_data = YfData()
        hosts = [
            "https://query1.finance.yahoo.com/v7/finance/quote",
            "https://query2.finance.yahoo.com/v7/finance/quote",
        ]
        # Warm up cookie/crumb once with gentle retry before batching
        for attempt in range(3):
            try:
                _ = yf_data.get_raw_json(hosts[attempt % 2], params={"symbols": "AAPL"})
                break
            except Exception as exc:
                print(f"WARN forward warmup attempt {attempt + 1}: {exc}")
                for attr in ("_crumb", "_cookie"):
                    if hasattr(yf_data, attr):
                        try:
                            setattr(yf_data, attr, None)
                        except Exception:
                            pass
                time.sleep(2.5 * (attempt + 1))

        for i in range(0, len(tickers), 50):
            chunk = tickers[i : i + 50]
            raw = None
            for attempt in range(2):
                url = hosts[(i // 50 + attempt) % 2]
                try:
                    raw = yf_data.get_raw_json(url, params={"symbols": ",".join(chunk)})
                    if raw:
                        break
                except Exception as exc:
                    if attempt == 0:
                        for attr in ("_crumb", "_cookie"):
                            if hasattr(yf_data, attr):
                                try:
                                    setattr(yf_data, attr, None)
                                except Exception:
                                    pass
                        time.sleep(2.0)
                    else:
                        print(f"WARN forward batch {i // 50 + 1}: {exc}")
            results = (raw or {}).get("quoteResponse", {}).get("result", []) or []
            for q in results:
                sym = str(q.get("symbol") or "").upper()
                if sym in row_by_ticker:
                    row_ref = row_by_ticker[sym]
                    if _apply_quote(
                        row_ref,
                        q.get("forwardPE"),
                        q.get("epsForward"),
                        q.get("pegRatio"),
                        fy1_pe=q.get("priceEpsCurrentYear"),
                        fy1_eps=q.get("epsCurrentYear"),
                        trail_pe=q.get("trailingPE"),
                    ):
                        batch_hits += 1
                        if row_ref.get("sector") == "Information Technology":
                            m_i = finite(row_ref.get("market_cap"))
                            f_i = finite(row_ref.get("forward_net_income"))
                            if np.isfinite(m_i) and np.isfinite(f_i) and f_i > 0:
                                it_fwd_samples.append((m_i / f_i, sym, m_i / 1e9))
            time.sleep(0.35)
    except Exception as exc:
        print(f"WARN forward batch init: {exc}")

    print(f"Phase 2 batch forward quotes matched: {batch_hits}/{len(tickers)}")
    if it_fwd_samples:
        it_fwd_samples.sort(key=lambda x: x[2], reverse=True)
        top_str = ", ".join(f"{s}={pe:.1f}x(${mc:.0f}B)" for pe, s, mc in it_fwd_samples[:8])
        print(f"IT top-8 forwardPE: {top_str}")
    if batch_hits >= int(0.60 * len(tickers)):
        return

    # Step 2b: Polite low-rate fallback for largest-cap missing tickers (with circuit breaker)
    missing = [
        r for r in current_rows
        if not np.isfinite(finite(r.get("forward_net_income")))
        and np.isfinite(finite(r.get("market_cap")))
        and finite(r.get("market_cap")) > 0
    ]
    missing.sort(key=lambda r: finite(r.get("market_cap")), reverse=True)
    fallback_hits = 0
    consecutive_errors = 0
    for r in missing[:160]:
        try:
            info = yf.Ticker(str(r["ticker"])).info or {}
            raw_peg = info.get("trailingPegRatio")
            if raw_peg is None:
                raw_peg = info.get("pegRatio")
            if _apply_quote(
                r,
                info.get("forwardPE"),
                info.get("forwardEps"),
                raw_peg,
                fy1_pe=info.get("priceEpsCurrentYear"),
                fy1_eps=info.get("epsCurrentYear"),
                trail_pe=info.get("trailingPE"),
            ):
                fallback_hits += 1
                consecutive_errors = 0
            else:
                consecutive_errors += 1
        except Exception:
            consecutive_errors += 1
        if consecutive_errors >= 8:
            print("WARN Phase 2 fallback circuit-breaker triggered after 8 consecutive misses")
            break
        time.sleep(0.30)
    print(f"Phase 2 fallback forward quotes matched: {fallback_hits}")


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    constituents = get_constituents()
    existing_summary = (
        pd.read_csv(SUMMARY_PATH)
        if SUMMARY_PATH.exists()
        else pd.DataFrame()
    )
    existing_history = (
        pd.read_csv(HISTORY_PATH)
        if HISTORY_PATH.exists()
        else pd.DataFrame()
    )
    fdic_bank_metrics = build_financial_bank_metrics(constituents)
    tickers = constituents["ticker"].tolist()
    etf_tickers = [t for t in SECTOR_ETFS.values() if t not in tickers]
    prices = download_prices(tickers + ["^TNX"] + etf_tickers)
    tnx_latest, tnx_by_year = _load_tnx_yields(prices)
    sector_map = dict(
        zip(constituents["ticker"], constituents["sector"])
    )
    security_map = dict(
        zip(constituents["ticker"], constituents["security"])
    )
    wiki_sector_counts = constituents["sector"].value_counts().to_dict()

    company_results = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {
            pool.submit(
                extract_company,
                ticker,
                sector_map[ticker],
                prices,
            ): ticker
            for ticker in tickers
        }
        for n, future in enumerate(as_completed(futures), start=1):
            ticker = futures[future]
            try:
                company_results.append(future.result())
            except Exception as exc:
                print(f"WARN {ticker}: {exc}")
            if n % 50 == 0:
                print(f"Processed {n}/{len(tickers)}")

    if len(company_results) < 300:
        raise RuntimeError(
            f"Only {len(company_results)} companies returned usable payloads; "
            "refusing to overwrite snapshot"
        )

    current_rows = [r["current"] for r in company_results]
    history_rows = [
        h
        for r in company_results
        for h in r["history"]
    ]

    # Phase 2: enrich forward multiples AFTER all statements succeed
    _enrich_forward_metrics(current_rows)

    sector_cap_maps: dict[str, dict[str, float]] = {}
    sector_total_caps: dict[str, float] = {}
    sector_counts: dict[str, int] = {}
    for sector_name in SECTOR_ORDER:
        cur_members = [r for r in current_rows if r["sector"] == sector_name]
        cap_map = {
            str(r["ticker"]): finite(r.get("market_cap"))
            for r in cur_members
            if np.isfinite(finite(r.get("market_cap"))) and finite(r.get("market_cap")) > 0
        }
        sector_cap_maps[sector_name] = cap_map
        sector_total_caps[sector_name] = float(sum(cap_map.values()))
        sector_counts[sector_name] = int(wiki_sector_counts.get(sector_name, len(cur_members)))

    annual_out = []
    excluded_years: dict[str, list[dict]] = {}
    for sector_name in SECTOR_ORDER:
        sector_hist = [
            r
            for r in history_rows
            if r["sector"] == sector_name
        ]
        all_years = sorted({r["year"] for r in sector_hist}, reverse=True)
        complete_year_rows = []
        for year in all_years:
            year_members = [r for r in sector_hist if r["year"] == year]
            row = aggregate(
                year_members,
                sector_name,
                sector_cap_map=sector_cap_maps[sector_name],
                sector_total_cap=sector_total_caps[sector_name],
                sector_constituent_count=sector_counts[sector_name],
                tnx_yield=tnx_by_year.get(int(year)),
            )
            w_cov = finite(row.get("coverage_pct"))
            c_cov = finite(row.get("constituent_coverage_pct"))
            core_n = int(row.get("core_constituents") or 0)
            is_complete = (
                core_n >= 5
                and np.isfinite(w_cov)
                and w_cov >= MIN_HISTORY_WEIGHT_COVERAGE
                and np.isfinite(c_cov)
                and c_cov >= MIN_HISTORY_CONSTITUENT_COVERAGE
            )
            if not is_complete:
                excluded_years.setdefault(sector_name, []).append({
                    "year": int(year),
                    "core_constituents": core_n,
                    "weight_coverage": round(w_cov, 4) if np.isfinite(w_cov) else None,
                    "constituent_coverage": round(c_cov, 4) if np.isfinite(c_cov) else None,
                })
                continue
            row.update(
                {
                    "sector": sector_name,
                    "year": year,
                }
            )
            complete_year_rows.append(row)

        if complete_year_rows:
            annual_out.extend(sorted(complete_year_rows[:5], key=lambda x: x["year"]))
        elif not existing_history.empty and "sector" in existing_history.columns:
            prev_hist = existing_history.loc[
                existing_history["sector"].astype(str) == sector_name
            ]
            if not prev_hist.empty:
                annual_out.extend(prev_hist.to_dict("records"))
                print(f"WARN {sector_name}: no complete history years; preserved prior history")

    hist_df = pd.DataFrame(annual_out)
    overview_by_sector, overview_meta = _compute_sector_overview(
        current_rows,
        history_rows,
        hist_df,
        prices,
        security_map,
    )
    metric_cols = [
        "pe_ttm",
        "forward_pe",
        "peg_ratio",
        "erp_10y",
        "ev_sales",
        "ev_ebit",
        "ev_ebitda",
        "ev_fcf",
        "fcf_yield",
        "net_debt_ebitda",
        "cfo_margin",
        "capex_cfo",
        "fcf_margin",
        "roic",
        "ebitda_margin",
        "roe",
        "roa",
        "net_margin",
        "market_cap_assets",
        "revenue_assets",
        "p_book",
        "p_tbv",
        "nim",
        "npl_ratio",
        "cet1_ratio",
        "dividend_yield",
        "net_buyback_yield",
        "shareholder_yield",
        "rotce",
        "debt_assets",
        "equity_assets",
        "assets_equity",
        "interest_coverage",
        "ffo_proxy_yield",
        "p_ffo_proxy",
    ]

    summary_rows = []
    as_of = datetime.now(timezone.utc).date().isoformat()
    preserved_sectors: list[str] = []
    for sector_name in SECTOR_ORDER:
        cur_members = [
            r
            for r in current_rows
            if r["sector"] == sector_name
        ]
        cur = aggregate(
            cur_members,
            sector_name,
            sector_cap_map=sector_cap_maps[sector_name],
            sector_total_cap=sector_total_caps[sector_name],
            sector_constituent_count=sector_counts[sector_name],
            tnx_yield=tnx_latest,
        )
        cur_cov = finite(cur.get("coverage_pct"))
        cur_const_cov = finite(cur.get("constituent_coverage_pct"))
        if (
            (not np.isfinite(cur_cov) or cur_cov < 0.50 or not np.isfinite(cur_const_cov) or cur_const_cov < 0.70)
            and not existing_summary.empty
            and "sector" in existing_summary.columns
        ):
            prev_sec = existing_summary.loc[
                existing_summary["sector"].astype(str) == sector_name
            ]
            if not prev_sec.empty:
                prev_dict = prev_sec.iloc[0].to_dict()
                ov_fresh = overview_by_sector.get(sector_name, {})
                for ov_k, ov_v in ov_fresh.items():
                    if ov_k.endswith("_json"):
                        if ov_v and ov_v not in ("[]", "{}"):
                            prev_dict[ov_k] = ov_v
                    elif ov_k == "sector_etf_ticker":
                        if ov_v:
                            prev_dict[ov_k] = ov_v
                    elif np.isfinite(finite(ov_v)) and not np.isfinite(finite(prev_dict.get(ov_k))):
                        prev_dict[ov_k] = ov_v
                summary_rows.append(prev_dict)
                preserved_sectors.append(sector_name)
                print(
                    f"WARN {sector_name}: low current coverage "
                    f"(weight={cur_cov}, constituents={cur_const_cov}); preserved prior snapshot"
                )
                continue

        # Preserve prior forward multiples if Phase 2 was transiently rate-limited
        if (
            not np.isfinite(finite(cur.get("forward_pe")))
            and not existing_summary.empty
            and "sector" in existing_summary.columns
        ):
            prev_sec = existing_summary.loc[
                existing_summary["sector"].astype(str) == sector_name
            ]
            if not prev_sec.empty:
                prev_row = prev_sec.iloc[0]
                for f_col in ("forward_pe", "peg_ratio", "forward_eps_growth"):
                    if not np.isfinite(finite(cur.get(f_col))) and np.isfinite(finite(prev_row.get(f_col))):
                        cur[f_col] = finite(prev_row.get(f_col))

        h = (
            hist_df.loc[hist_df["sector"] == sector_name]
            .sort_values("year")
            .tail(5)
            if not hist_df.empty and "sector" in hist_df.columns
            else pd.DataFrame()
        )
        ov = overview_by_sector.get(sector_name, {})
        row = {
            "sector": sector_name,
            "as_of": as_of,
            "constituents": len(cur_members),
            **ov,
            **cur,
        }
        for col in metric_cols:
            vals = (
                pd.to_numeric(h[col], errors="coerce").dropna()
                if col in h.columns
                else pd.Series(dtype=float)
            )
            row[f"{col}_5y_avg"] = (
                float(vals.mean())
                if len(vals)
                else np.nan
            )
            row[f"{col}_history_years"] = int(len(vals))

        if sector_name == "Financials":
            if fdic_bank_metrics.get("ok"):
                for field in ["nim", "npl_ratio", "cet1_ratio"]:
                    row[field] = fdic_bank_metrics.get(field, np.nan)
                    row[f"{field}_5y_avg"] = fdic_bank_metrics.get(
                        f"{field}_5y_avg",
                        np.nan,
                    )
                    row[f"{field}_history_years"] = fdic_bank_metrics.get(
                        "history_quarters",
                        0,
                    )
                row["bank_reg_report_date"] = fdic_bank_metrics.get("report_date")
                row["bank_reg_matched_count"] = fdic_bank_metrics.get("matched_count")
                row["bank_reg_candidate_count"] = fdic_bank_metrics.get("candidate_count")
            elif not existing_summary.empty and "sector" in existing_summary.columns:
                prev = existing_summary.loc[
                    existing_summary["sector"].astype(str) == "Financials"
                ]
                if not prev.empty:
                    prev = prev.iloc[0]
                    for field in ["nim", "npl_ratio", "cet1_ratio"]:
                        row[field] = finite(prev.get(field))
                        row[f"{field}_5y_avg"] = finite(prev.get(f"{field}_5y_avg"))
                        row[f"{field}_history_years"] = int(
                            finite(prev.get(f"{field}_history_years"))
                            if np.isfinite(finite(prev.get(f"{field}_history_years")))
                            else 0
                        )
                    row["bank_reg_report_date"] = prev.get("bank_reg_report_date")
                    row["bank_reg_matched_count"] = prev.get("bank_reg_matched_count")
                    row["bank_reg_candidate_count"] = prev.get("bank_reg_candidate_count")
                    print("WARN FDIC unavailable; preserved prior Financials bank metrics")

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(SUMMARY_PATH, index=False)
    hist_df.to_csv(HISTORY_PATH, index=False)
    snapshots_df = _upsert_snapshots(summary_df)

    bank_hist = fdic_bank_metrics.get("quarterly_history")
    if isinstance(bank_hist, pd.DataFrame) and not bank_hist.empty:
        bank_hist.to_csv(BANK_HISTORY_PATH, index=False)

    meta = {
        "as_of": as_of,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "tnx_10y_yield": round(float(tnx_latest), 5) if np.isfinite(tnx_latest) else None,
        "overview": overview_meta,
        "source": (
            "S&P 500 constituents from Wikipedia; company financial statements, "
            "consensus forward multiples, market cap and prices from Yahoo Finance via yfinance; "
            "10Y Treasury yield (^TNX) for ERP; bank regulatory ratios from the FDIC BankFind Suite API"
        ),
        "universe_method": (
            "Current S&P 500 constituents backcast to their complete annual "
            "financial history"
        ),
        "companies_requested": len(tickers),
        "companies_processed": len(company_results),
        "preserved_sectors": preserved_sectors,
        "snapshot_dates_count": int(snapshots_df["as_of"].nunique()) if not snapshots_df.empty else 0,
        "history_window": (
            f"latest up to 5 complete fiscal years "
            f"(>= {int(MIN_HISTORY_WEIGHT_COVERAGE * 100)}% sector market-cap weight "
            f"and >= {int(MIN_HISTORY_CONSTITUENT_COVERAGE * 100)}% constituent coverage)"
        ),
        "excluded_incomplete_years": excluded_years,
        "financials_bank_regulatory": {
            "source": "FDIC BankFind Suite API (explicit verified CERT mapping)",
            "report_date": fdic_bank_metrics.get("report_date"),
            "matched_count": fdic_bank_metrics.get("matched_count", 0),
            "candidate_count": fdic_bank_metrics.get("candidate_count", 0),
            "history_quarters": fdic_bank_metrics.get("history_quarters", 0),
            "matched": fdic_bank_metrics.get("matched", []),
        },
        "notes": [
            (
                "Sector ratios are aggregated from numerator/denominator totals, "
                "not simple averages of company ratios."
            ),
            (
                "Forward P/E aggregates sector market cap divided by consensus forward earnings; "
                "PEG prefers market-cap-weighted 5Y consensus PEG (falling back to Forward P/E / implied 1Y EPS growth %)."
            ),
            (
                "ERP (vs 10Y) is Earnings Yield (1 / TTM P/E) minus 10Y US Treasury yield (^TNX), "
                "using each historical year's year-end 10Y yield for the 5Y benchmark range."
            ),
            (
                "Historical fiscal years with incomplete reporting coverage "
                "(e.g. partial non-calendar fiscal year filings) are excluded from "
                "annual history and 5Y averages so minority-sample distortions do not skew benchmarks."
            ),
            (
                "Historical market cap uses fiscal-date close multiplied by "
                "reported shares outstanding when available; current shares are a fallback."
            ),
            (
                "Invested Capital is computed consistently as Total Debt + Stockholders' Equity - Cash "
                "whenever debt and equity are available."
            ),
            (
                "Financials excludes corporate-style EV multiples, net debt/EBITDA, FCF, ROIC "
                "and EBITDA margin as non-comparable. P/TBV and ROTCE use a tangible "
                "common equity proxy defined as book equity less goodwill and identifiable intangibles."
            ),
            (
                "Financials NIM, NPL Ratio and CET1 Ratio use S&P 500 bank constituents "
                "mapped to verified primary active FDIC-insured bank CERTs (deduplicated by CERT). "
                "NIM and CET1 are asset-weighted; NPL is weighted by gross loans. "
                "Their 5Y Avg uses the latest up to 20 quarterly aggregate observations, "
                "persisted in financials_bank_regulatory_history.csv."
            ),
            (
                "Point-in-time sector snapshots are appended idempotently to "
                "sp500_sector_fundamentals_snapshots.csv for historical backtracking (including Forward P/E and PEG)."
            ),
            (
                "Dividend Yield is trailing cash dividends / market cap; Net Buyback Yield is "
                "(stock repurchases - stock issuances) / market cap; Shareholder Yield = Dividend Yield + Net Buyback Yield."
            ),
            (
                "Real Estate FFO is a proxy defined as net income plus depreciation "
                "and amortization; it does not adjust for property-sale gains/losses "
                "and is therefore not official NAREIT FFO/AFFO."
            ),
        ],
    }
    META_PATH.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print_cols = [
        c
        for c in [
            "sector",
            "sp500_weight",
            "earnings_share",
            "sector_ytd_return",
            "pe_ttm",
            "forward_pe",
            "erp_10y",
            "coverage_pct",
        ]
        if c in summary_df.columns
    ]
    print(summary_df[print_cols].to_string(index=False))


if __name__ == "__main__":
    main()
