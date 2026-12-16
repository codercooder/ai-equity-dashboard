"""Central schema registry and shared extraction helpers for the offline data store.

Both the GitHub Actions EOD updater (scripts/update_market_eod.py) and the
Streamlit data layer (data_layer.py) import paths, dataset metadata, and
financial-statement extraction logic from here so adding new datasets or
indicators requires editing only one place.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"

# -----------------------------------------------------------------------------
# Single-source-of-truth paths for all offline datasets
# -----------------------------------------------------------------------------
EOD_STOCKS_ADJ_PATH = DATA_DIR / "ai_stocks_eod_close.csv.gz"
EOD_STOCKS_REG_PATH = DATA_DIR / "ai_stocks_eod_regular.csv.gz"
EOD_STOCKS_VOL_PATH = DATA_DIR / "ai_stocks_eod_volume.csv.gz"
EOD_BENCHMARKS_PATH = DATA_DIR / "market_benchmarks_eod.csv.gz"
EOD_META_PATH = DATA_DIR / "ai_universe_meta.json"
EOD_SNAPSHOTS_PATH = DATA_DIR / "ai_universe_snapshots.csv"
EOD_VALUATION_ANCHORS_PATH = DATA_DIR / "ai_valuation_anchors.json.gz"
EOD_VALUATION_DAILY_PATH = DATA_DIR / "ai_valuation_daily_snapshots.csv"
EOD_EPS_REVISION_PATH = DATA_DIR / "ai_eps_revision_snapshots.csv"
EOD_FINANCIALS_PATH = DATA_DIR / "ai_financials_history.json.gz"
STORE_MANIFEST_PATH = DATA_DIR / "store_manifest.json"

DATASET_REGISTRY: dict[str, dict[str, Any]] = {
    "ai_stocks_eod_close": {
        "path": "data/ai_stocks_eod_close.csv.gz",
        "format": "csv.gz",
        "cadence": "daily_us_close",
        "primary_key": ["date"],
        "sources": ["alpaca_iex_adjusted", "yahoo_fallback"],
        "description": "Adjusted EOD closing prices for all 56 AI universe tickers.",
    },
    "ai_stocks_eod_regular": {
        "path": "data/ai_stocks_eod_regular.csv.gz",
        "format": "csv.gz",
        "cadence": "daily_us_close",
        "primary_key": ["date"],
        "sources": ["alpaca_iex_raw", "yahoo_fallback"],
        "description": "Unadjusted regular EOD closing prices for all 56 AI universe tickers.",
    },
    "ai_stocks_eod_volume": {
        "path": "data/ai_stocks_eod_volume.csv.gz",
        "format": "csv.gz",
        "cadence": "daily_us_close",
        "primary_key": ["date"],
        "sources": ["alpaca_iex", "yahoo_fallback"],
        "description": "Daily trading volume matrix (rolling 220 trading days).",
    },
    "market_benchmarks_eod": {
        "path": "data/market_benchmarks_eod.csv.gz",
        "format": "csv.gz",
        "cadence": "daily_us_close",
        "primary_key": ["date"],
        "sources": ["yahoo"],
        "description": "Macro & equity benchmarks (^DJI, ^GSPC, ^IXIC, ^NDX, IWD, IWF, ^NBI, ^BKX, ^TNX, ^VIX, BTC, Gold, Brent, Copper, DXY).",
    },
    "ai_universe_meta": {
        "path": "data/ai_universe_meta.json",
        "format": "json",
        "cadence": "daily_us_close",
        "primary_key": ["ticker"],
        "sources": ["finnhub_profile2", "finnhub_metric", "yahoo_info", "ai_financials_history"],
        "description": "Per-ticker USD market cap, trailing/forward P/E & P/S, growth rates, margins, next earnings date, and EOD print.",
    },
    "ai_universe_snapshots": {
        "path": "data/ai_universe_snapshots.csv",
        "format": "csv",
        "cadence": "daily_us_close",
        "primary_key": ["as_of"],
        "sources": ["derived_from_eod"],
        "description": "Daily universe-level summary snapshots for historical audit & replay.",
    },
    "ai_valuation_anchors": {
        "path": "data/ai_valuation_anchors.json.gz",
        "format": "json.gz",
        "cadence": "daily_us_close",
        "primary_key": ["ticker"],
        "sources": ["finnhub_metric_series", "yahoo_valuation_measures", "yahoo_earnings_dates", "derived_financials_ps"],
        "description": "Multi-year quarterly valuation anchors (pe_ttm, pe_fwd, ps_ttm) and historical earnings release dates.",
    },
    "ai_valuation_daily_snapshots": {
        "path": "data/ai_valuation_daily_snapshots.csv",
        "format": "csv",
        "cadence": "daily_us_close",
        "primary_key": ["as_of", "ticker"],
        "sources": ["ai_universe_meta"],
        "description": "Daily idempotent archive of trailing & forward P/E and P/S per ticker.",
    },
    "ai_eps_revision_snapshots": {
        "path": "data/ai_eps_revision_snapshots.csv",
        "format": "csv",
        "cadence": "daily_us_close",
        "primary_key": ["as_of", "ticker"],
        "sources": ["yahoo_eps_trend", "yahoo_earnings_estimate"],
        "description": "Daily idempotent archive of FY0 actual and FY1/FY2 consensus EPS estimates.",
    },
    "ai_financials_history": {
        "path": "data/ai_financials_history.json.gz",
        "format": "json.gz",
        "cadence": "weekly_rolling_7d",
        "primary_key": ["ticker"],
        "sources": ["yahoo_statements", "yahoo_calendar"],
        "description": "5-year annual & recent quarterly income/cashflow/balance-sheet metrics plus next earnings date/estimate.",
    },
}


# -----------------------------------------------------------------------------
# Financial statement field aliases & shared extraction logic
# -----------------------------------------------------------------------------
FINANCIAL_ALIASES: dict[str, list[str]] = {
    "revenue": ["TotalRevenue", "OperatingRevenue"],
    "gross_profit": ["GrossProfit"],
    "cost_of_revenue": ["CostOfRevenue", "ReconciledCostOfRevenue"],
    "operating_income": ["OperatingIncome", "TotalOperatingIncomeAsReported", "EBIT"],
    "net_income": ["NetIncome", "NetIncomeCommonStockholders"],
    "cfo": ["OperatingCashFlow", "TotalCashFromOperatingActivities"],
    "capex": ["CapitalExpenditure"],
    "ebitda": ["EBITDA", "NormalizedEBITDA"],
    "ebit": ["EBIT", "OperatingIncome"],
    "depr": [
        "DepreciationAndAmortization",
        "Depreciation",
        "DepreciationAmortizationDepletion",
    ],
    "debt": ["TotalDebt"],
    "cash": [
        "CashCashEquivalentsAndShortTermInvestments",
        "CashAndCashEquivalents",
    ],
    "assets": ["TotalAssets"],
    "shares": ["DilutedAverageShares", "BasicAverageShares", "OrdinarySharesNumber"],
}


def _finite_float(val: Any) -> float | None:
    try:
        x = float(val)
        return x if np.isfinite(x) else None
    except Exception:
        return None


def _safe_div(a: Any, b: Any) -> float | None:
    fa = _finite_float(a)
    fb = _finite_float(b)
    if fa is None or fb is None or fb == 0:
        return None
    val = fa / fb
    return val if np.isfinite(val) else None


def _stmt_series(df: pd.DataFrame | None, key: str) -> pd.Series:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.Series(dtype=float)
    for name in FINANCIAL_ALIASES.get(key, []):
        if name in df.index:
            s = pd.to_numeric(df.loc[name], errors="coerce")
            s.index = pd.to_datetime(s.index, errors="coerce")
            s = s[~s.index.isna()].dropna()
            try:
                s.index = s.index.tz_localize(None)
            except Exception:
                pass
            return s[~s.index.duplicated(keep="last")].sort_index(ascending=False)
    return pd.Series(dtype=float)


def _nearest_val(s: pd.Series, dt: pd.Timestamp, days: int = 120) -> float | None:
    if s is None or s.empty:
        return None
    idx = pd.to_datetime(s.index, errors="coerce")
    diffs = np.abs((idx - pd.Timestamp(dt)).days)
    if len(diffs) == 0:
        return None
    pos = int(np.argmin(diffs))
    if diffs[pos] > days:
        return None
    return _finite_float(s.iloc[pos])


def _round_opt(val: float | None, digits: int = 2) -> float | None:
    if val is None or not np.isfinite(val):
        return None
    return round(float(val), digits)


def extract_financials_from_yfinance(obj: Any, *, fx_to_usd: float = 1.0) -> dict[str, Any]:
    """Extract normalized 5Y annual + recent quarterly statements from a yfinance Ticker.

    Monetary amounts are divided by ``fx_to_usd`` (units of financialCurrency per 1 USD)
    when ``fx_to_usd > 0`` so all stored dollar figures are comparable in USD.
    """
    scale = (1.0 / fx_to_usd) if (fx_to_usd and fx_to_usd > 0) else 1.0

    def _scaled(v: float | None) -> float | None:
        return (v * scale) if v is not None else None

    try:
        income_a = obj.get_income_stmt(freq="yearly")
        cash_a = obj.get_cash_flow(freq="yearly")
        balance_a = obj.get_balance_sheet(freq="yearly")
        income_q = obj.get_income_stmt(freq="quarterly")
        cash_q = obj.get_cash_flow(freq="quarterly")
        balance_q = obj.get_balance_sheet(freq="quarterly")
    except Exception:
        return {}

    def _collect(inc: pd.DataFrame, cf: pd.DataFrame, bs: pd.DataFrame, *, quarterly: bool) -> list[dict[str, Any]]:
        smap = {
            "revenue": _stmt_series(inc, "revenue"),
            "gross_profit": _stmt_series(inc, "gross_profit"),
            "cost_of_revenue": _stmt_series(inc, "cost_of_revenue"),
            "operating_income": _stmt_series(inc, "operating_income"),
            "net_income": _stmt_series(inc, "net_income"),
            "ebitda": _stmt_series(inc, "ebitda"),
            "ebit": _stmt_series(inc, "ebit"),
            "cfo": _stmt_series(cf, "cfo"),
            "capex": _stmt_series(cf, "capex"),
            "depr": _stmt_series(cf, "depr"),
            "debt": _stmt_series(bs, "debt"),
            "cash": _stmt_series(bs, "cash"),
            "assets": _stmt_series(bs, "assets"),
            "shares": _stmt_series(inc, "shares"),
        }
        anchor = smap["revenue"]
        if anchor.empty:
            anchor = smap["cfo"]
        if anchor.empty:
            anchor = smap["assets"]
        if anchor.empty:
            return []

        raw_dates = [pd.Timestamp(d).tz_localize(None) for d in pd.to_datetime(anchor.index, errors="coerce") if pd.notna(d)]
        limit = 8 if quarterly else 5
        dates = sorted(set(raw_dates), reverse=True)[:limit]
        match_days = 45 if quarterly else 120

        records: list[dict[str, Any]] = []
        for dt in sorted(dates):
            rev = _scaled(_nearest_val(smap["revenue"], dt, match_days))
            gp = _scaled(_nearest_val(smap["gross_profit"], dt, match_days))
            if gp is None and rev is not None:
                cor = _scaled(_nearest_val(smap["cost_of_revenue"], dt, match_days))
                if cor is not None:
                    gp = rev - abs(cor)
            op_inc = _scaled(_nearest_val(smap["operating_income"], dt, match_days))
            net_inc = _scaled(_nearest_val(smap["net_income"], dt, match_days))
            cfo = _scaled(_nearest_val(smap["cfo"], dt, match_days))
            capex_raw = _scaled(_nearest_val(smap["capex"], dt, match_days))
            capex = abs(capex_raw) if capex_raw is not None else None
            fcf = (cfo - capex) if (cfo is not None and capex is not None) else None

            ebitda = _scaled(_nearest_val(smap["ebitda"], dt, match_days))
            if ebitda is None:
                ebit = _scaled(_nearest_val(smap["ebit"], dt, match_days))
                depr = _scaled(_nearest_val(smap["depr"], dt, match_days))
                if ebit is not None and depr is not None:
                    ebitda = ebit + abs(depr)

            debt = _scaled(_nearest_val(smap["debt"], dt, match_days))
            cash = _scaled(_nearest_val(smap["cash"], dt, match_days))
            assets = _scaled(_nearest_val(smap["assets"], dt, match_days))
            net_debt = (debt - (cash if cash is not None else 0.0)) if debt is not None else None
            shares = _nearest_val(smap["shares"], dt, match_days)

            q_num = (dt.month - 1) // 3 + 1
            period_label = f"{dt.year}Q{q_num}" if quarterly else str(dt.year)
            records.append(
                {
                    "period": period_label,
                    "as_of": dt.date().isoformat(),
                    "revenue": _round_opt(rev, 0),
                    "gross_profit": _round_opt(gp, 0),
                    "operating_income": _round_opt(op_inc, 0),
                    "net_income": _round_opt(net_inc, 0),
                    "cfo": _round_opt(cfo, 0),
                    "capex": _round_opt(capex, 0),
                    "fcf": _round_opt(fcf, 0),
                    "ebitda": _round_opt(ebitda, 0),
                    "gross_debt": _round_opt(debt, 0),
                    "cash": _round_opt(cash, 0),
                    "net_debt": _round_opt(net_debt, 0),
                    "total_assets": _round_opt(assets, 0),
                    "shares": _round_opt(shares, 0),
                }
            )
        return records

    annual_rows = _collect(income_a, cash_a, balance_a, quarterly=False)
    quarterly_rows = _collect(income_q, cash_q, balance_q, quarterly=True)

    # Next upcoming earnings date & consensus estimate (best-effort)
    next_earnings_date: str | None = None
    next_earnings_estimate: float | None = None
    today_d = datetime.now(timezone.utc).date()
    try:
        cal = obj.calendar
        if isinstance(cal, dict):
            ed_vals = cal.get("Earnings Date")
            if not isinstance(ed_vals, (list, tuple)):
                ed_vals = [ed_vals] if ed_vals is not None else []
            future_dates = []
            for v in ed_vals:
                parsed = pd.to_datetime(v, errors="coerce")
                if pd.notna(parsed):
                    d_iso = pd.Timestamp(parsed).date()
                    if d_iso >= today_d:
                        future_dates.append(d_iso)
            if future_dates:
                next_earnings_date = min(future_dates).isoformat()
            est = _finite_float(cal.get("Earnings Average"))
            if est is not None:
                next_earnings_estimate = round(est, 4)
    except Exception:
        pass

    return {
        "refreshed_at": today_d.isoformat(),
        "currency": "USD",
        "next_earnings_date": next_earnings_date,
        "next_earnings_estimate": next_earnings_estimate,
        "annual": annual_rows,
        "quarterly": quarterly_rows,
    }


def summarize_financial_kpis(fin_record: dict[str, Any] | None) -> dict[str, float | str | None]:
    """Compute summary growth & margin KPIs from a ticker's stored financial record."""
    out: dict[str, float | str | None] = {
        "revenue_yoy": None,
        "gross_margin": None,
        "operating_margin": None,
        "fcf_margin": None,
        "next_earnings_date": None,
        "next_earnings_estimate": None,
    }
    if not isinstance(fin_record, dict):
        return out

    out["next_earnings_date"] = fin_record.get("next_earnings_date")
    out["next_earnings_estimate"] = _finite_float(fin_record.get("next_earnings_estimate"))

    annual = fin_record.get("annual") or []
    quarterly = fin_record.get("quarterly") or []

    # Prefer TTM from latest 4 quarters for margins; fall back to latest annual.
    ttm_rev = ttm_gp = ttm_op = ttm_fcf = None
    if len(quarterly) >= 4:
        last4 = quarterly[-4:]
        revs = [_finite_float(r.get("revenue")) for r in last4]
        if all(v is not None for v in revs):
            ttm_rev = sum(revs)  # type: ignore[arg-type]
            gps = [_finite_float(r.get("gross_profit")) for r in last4]
            ops = [_finite_float(r.get("operating_income")) for r in last4]
            fcfs = [_finite_float(r.get("fcf")) for r in last4]
            if all(v is not None for v in gps):
                ttm_gp = sum(gps)  # type: ignore[arg-type]
            if all(v is not None for v in ops):
                ttm_op = sum(ops)  # type: ignore[arg-type]
            if all(v is not None for v in fcfs):
                ttm_fcf = sum(fcfs)  # type: ignore[arg-type]

    latest_a = annual[-1] if annual else {}
    rev_base = ttm_rev if (ttm_rev is not None and ttm_rev > 0) else _finite_float(latest_a.get("revenue"))
    gp_base = ttm_gp if ttm_gp is not None else _finite_float(latest_a.get("gross_profit"))
    op_base = ttm_op if ttm_op is not None else _finite_float(latest_a.get("operating_income"))
    fcf_base = ttm_fcf if ttm_fcf is not None else _finite_float(latest_a.get("fcf"))

    out["gross_margin"] = _round_opt(_safe_div(gp_base, rev_base), 4)
    out["operating_margin"] = _round_opt(_safe_div(op_base, rev_base), 4)
    out["fcf_margin"] = _round_opt(_safe_div(fcf_base, rev_base), 4)

    # Revenue YoY: compare latest quarter vs 4 quarters ago if available, else TTM vs prev annual, else last 2 annuals
    rev_yoy = None
    if len(quarterly) >= 5:
        r_now = _finite_float(quarterly[-1].get("revenue"))
        r_prev = _finite_float(quarterly[-5].get("revenue"))
        if r_now is not None and r_prev is not None and r_prev > 0:
            rev_yoy = (r_now - r_prev) / r_prev
    if rev_yoy is None and len(annual) >= 2:
        r_now = _finite_float(annual[-1].get("revenue"))
        r_prev = _finite_float(annual[-2].get("revenue"))
        if r_now is not None and r_prev is not None and r_prev > 0:
            rev_yoy = (r_now - r_prev) / r_prev
    out["revenue_yoy"] = _round_opt(rev_yoy, 4)
    return out


def derive_ps_anchors_from_financials(
    fin_record: dict[str, Any] | None,
    price_series: pd.Series | None,
    *,
    fallback_shares: float | None = None,
) -> list[tuple[str, float]]:
    """Derive historical P/S (TTM) anchors from stored revenue + shares + EOD price.

    Used as a clean fallback for tickers (such as ARM or JPM) whose Finnhub /
    Yahoo valuation_measures endpoints omit historical Price/Sales points.
    """
    if not isinstance(fin_record, dict) or price_series is None or price_series.empty:
        return []
    px = pd.to_numeric(price_series, errors="coerce").dropna().sort_index()
    if px.empty:
        return []
    try:
        px.index = pd.to_datetime(px.index, errors="coerce").tz_localize(None)
    except Exception:
        px.index = pd.to_datetime(px.index, errors="coerce")
    px = px[~px.index.isna()]

    pairs: list[tuple[str, float]] = []
    # 1) Annual points
    for row in fin_record.get("annual") or []:
        dt_s = row.get("as_of")
        rev = _finite_float(row.get("revenue"))
        sh = _finite_float(row.get("shares")) or fallback_shares
        if not dt_s or rev is None or rev <= 0 or sh is None or sh <= 0:
            continue
        ts = pd.Timestamp(dt_s)
        sub = px.loc[px.index <= ts]
        if sub.empty:
            continue
        p = float(sub.iloc[-1])
        ps_val = (p * sh) / rev
        if 0.05 <= ps_val <= 300.0:
            pairs.append((dt_s, round(ps_val, 4)))

    # 2) Rolling 4-quarter TTM points
    q_rows = fin_record.get("quarterly") or []
    for i in range(3, len(q_rows)):
        window = q_rows[i - 3 : i + 1]
        revs = [_finite_float(r.get("revenue")) for r in window]
        if any(v is None for v in revs):
            continue
        ttm_rev = sum(revs)  # type: ignore[arg-type]
        if ttm_rev <= 0:
            continue
        dt_s = window[-1].get("as_of")
        sh = _finite_float(window[-1].get("shares")) or fallback_shares
        if not dt_s or sh is None or sh <= 0:
            continue
        ts = pd.Timestamp(dt_s)
        sub = px.loc[px.index <= ts]
        if sub.empty:
            continue
        p = float(sub.iloc[-1])
        ps_val = (p * sh) / ttm_rev
        if 0.05 <= ps_val <= 300.0:
            pairs.append((dt_s, round(ps_val, 4)))
    return pairs


def write_store_manifest(
    *,
    stocks_as_of: str | None,
    benchmarks_as_of: str | None,
    tickers_count: int,
    extra_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write data/store_manifest.json documenting all active offline datasets."""
    datasets_out: dict[str, Any] = {}
    for key, spec in DATASET_REGISTRY.items():
        fpath = ROOT_DIR / spec["path"]
        entry = dict(spec)
        entry["exists"] = fpath.exists()
        entry["size_bytes"] = fpath.stat().st_size if fpath.exists() else 0
        datasets_out[key] = entry

    payload = {
        "schema_version": 1,
        "updated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "stocks_as_of": stocks_as_of,
        "benchmarks_as_of": benchmarks_as_of,
        "tickers_count": tickers_count,
        "stats": extra_stats or {},
        "datasets": datasets_out,
    }
    STORE_MANIFEST_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload
