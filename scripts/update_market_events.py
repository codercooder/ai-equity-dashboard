from __future__ import annotations

import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "auto_market_events.json"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; AIEquityDashboardEventBot/1.0; +https://github.com/)"
}
TIMEOUT = 20

PRIORITY_SOURCES = (
    "reuters", "bloomberg", "financial times", "wall street journal", "wsj", "cnbc",
    "associated press", "ap news", "white house", "federal reserve", "bls",
    "bureau of labor statistics", "commerce department", "federal register",
    "nvidia", "openai", "deepseek", "european commission",
)

# Exclude commentary, previews, explainers, live-blogs and routine punditry
# from being stamped onto historical price charts as discrete shock events.
NOISE_HEADLINE_RE = re.compile(
    r"\b("
    r"explained|live\s+news|live\s+updates|latest\s+live|await|awaits|waiting|"
    r"what\s+.*means|how\s+.*could|sees\s+no\s+need|tells\s+traders|"
    r"watch\s+the\s+data|markets?\s+in\s+flux|opinion|commentary|analysis|"
    r"could\s+shift|faces\s+two|how['’]s\s+the|settle\s+mixed|steadies|"
    r"slips\s+from|edges\s+up|preview|ahead\s+of"
    r")\b",
    flags=re.I,
)

HIGH_IMPACT_WORDS = (
    "launch", "launches", "launched", "unveil", "unveils", "unveiled", "release", "released",
    "rate cut", "cuts rates", "rate hike", "raises rates", "hikes rates", "rate decision",
    "executive order", "final rule", "export control", "export controls", "ban", "bans",
    "sanction", "sanctions", "tariff", "tariffs", "curb", "curbs",
    "attack", "attacks", "strike", "strikes", "invasion", "ceasefire", "hormuz", "blockade",
    "oil surge", "oil surges", "oil jumps", "oil spikes", "supply disruption", "production cut",
    "hotter than expected", "cooler than expected", "inflation surprise", "cpi surprise",
)

# Minimum spacing (days) between auto-discovered events of the same label so
# prolonged conflicts/themes do not stamp vertical lines every single day.
DEFAULT_COOLDOWN_DAYS = 10
THEME_COOLDOWN_DAYS = {
    "NVIDIA 重要新品 / 架构发布": 3,
    "DeepSeek 重要发布 / 市场冲击": 5,
    "AI监管 / 出口管制重大变化": 10,
    "FOMC 利率政策重大变化": 14,
    "美国 CPI shock": 20,
    "中东地缘 / 油价重大冲击": 14,
    "俄乌战争重大升级 / 缓和": 14,
    "贸易 / 关税 / 出口管制冲击": 10,
}


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def stable_id(category: str, event_date: str, label: str) -> str:
    raw = f"{category}|{event_date}|{label}".lower().encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def strip_publisher_suffix(headline: str) -> str:
    text = re.sub(r"\s+", " ", str(headline or "")).strip()
    return re.sub(r"\s+-\s+[^-]{2,60}$", "", text).strip()


def headline_fingerprint(headline: str) -> str:
    core = strip_publisher_suffix(headline).lower()
    return re.sub(r"[^a-z0-9]+", " ", core).strip()


def is_priority_source(source: str) -> bool:
    src = str(source or "").lower()
    return any(p in src for p in PRIORITY_SOURCES)


def _has_phrase(text: str, phrase: str) -> bool:
    return bool(re.search(rf"\b{re.escape(phrase.lower())}\b", text))


def request_text(url: str, *, params: dict[str, Any] | None = None) -> str:
    r = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT)
    r.raise_for_status()
    return r.text


def request_bytes(url: str, *, params: dict[str, Any] | None = None) -> bytes:
    r = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT)
    r.raise_for_status()
    return r.content


def load_existing() -> dict[str, Any]:
    if not DATA_PATH.exists():
        return {"updated_at": None, "events": [], "scheduled_events": []}
    try:
        payload = json.loads(DATA_PATH.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError
        payload.setdefault("events", [])
        payload.setdefault("scheduled_events", [])
        return payload
    except Exception:
        return {"updated_at": None, "events": [], "scheduled_events": []}


def google_news_items(query: str, days: int = 2) -> list[dict[str, Any]]:
    q = f"({query}) when:{days}d"
    try:
        content = request_bytes(
            "https://news.google.com/rss/search",
            params={"q": q, "hl": "en-US", "gl": "US", "ceid": "US:en"},
        )
        root = ET.fromstring(content)
    except Exception:
        return []

    out = []
    for item in root.findall(".//item"):
        title = re.sub(r"\s+", " ", (item.findtext("title") or "").strip())
        if not title:
            continue
        source_node = item.find("source")
        source = (source_node.text or "Google News").strip() if source_node is not None else "Google News"
        link = (item.findtext("link") or "").strip()
        pub_raw = item.findtext("pubDate") or ""
        try:
            pub = parsedate_to_datetime(pub_raw).astimezone(timezone.utc)
        except Exception:
            pub = datetime.now(timezone.utc)
        out.append({"title": title, "source": source, "url": link, "published": pub})
    return out


def news_score(title: str, source: str, extra_keywords: tuple[str, ...] = ()) -> int:
    # Only authoritative sources may generate chart-level high-impact events.
    if not is_priority_source(source):
        return 0
    core_title = strip_publisher_suffix(title)
    if not core_title or NOISE_HEADLINE_RE.search(core_title):
        return 0

    text = core_title.lower()
    impact_hits = sum(1 for x in HIGH_IMPACT_WORDS if _has_phrase(text, x))
    theme_hits = sum(1 for x in extra_keywords if _has_phrase(text, x))
    if impact_hits == 0 or theme_hits == 0:
        return 0

    score = 45 + min(30, 15 * impact_hits) + min(25, 10 * theme_hits)
    return min(score, 100)


def choose_one_per_day(
    items: list[dict[str, Any]],
    *,
    category: str,
    label: str,
    extra_keywords: tuple[str, ...],
) -> list[dict[str, Any]]:
    best: dict[str, tuple[int, dict[str, Any]]] = {}
    for item in items:
        score = news_score(item["title"], item["source"], extra_keywords)
        if score < 85:
            continue
        day = item["published"].date().isoformat()
        if day not in best or score > best[day][0]:
            best[day] = (score, item)

    events = []
    for day, (score, item) in best.items():
        events.append({
            "event_id": stable_id(category, day, label),
            "kind": "point",
            "date": day,
            "label": label,
            "category": category,
            "importance": "High",
            "status": "auto_high",
            "confidence": round(score / 100.0, 2),
            "auto_generated": True,
            "source": item["source"],
            "source_url": item["url"],
            "headline": item["title"],
            "detected_at": now_iso(),
        })
    return events


def discover_news_events() -> list[dict[str, Any]]:
    themes = [
        {
            "query": 'DeepSeek model launch release R1 V3 artificial intelligence',
            "category": "AI",
            "label": "DeepSeek 重要发布 / 市场冲击",
            "keywords": ("deepseek", "r1", "v3", "model"),
        },
        {
            "query": 'NVIDIA new AI chip GPU Blackwell Rubin launch unveil',
            "category": "AI",
            "label": "NVIDIA 重要新品 / 架构发布",
            "keywords": ("nvidia", "blackwell", "rubin", "gpu", "chip"),
        },
        {
            "query": 'AI regulation export control chips executive order AI Act final rule',
            "category": "AI监管",
            "label": "AI监管 / 出口管制重大变化",
            "keywords": ("regulation", "rule", "export", "control", "ai act", "executive order", "curb"),
        },
        {
            "query": 'Federal Reserve FOMC rate cut hike interest rates decision',
            "category": "利率",
            "label": "FOMC 利率政策重大变化",
            "keywords": ("federal reserve", "fomc", "rate cut", "rate hike", "rate decision"),
        },
        {
            "query": 'US CPI hotter colder than expected inflation surprise markets',
            "category": "宏观",
            "label": "美国 CPI shock",
            "keywords": ("cpi", "inflation", "hotter", "cooler", "surprise"),
        },
        {
            "query": 'Iran Israel US war attack Hormuz oil supply disruption Brent',
            "category": "地缘政治",
            "label": "中东地缘 / 油价重大冲击",
            "keywords": ("iran", "israel", "hormuz", "oil", "attack", "strike"),
        },
        {
            "query": 'Russia Ukraine war sanctions energy oil escalation ceasefire',
            "category": "地缘政治",
            "label": "俄乌战争重大升级 / 缓和",
            "keywords": ("russia", "ukraine", "sanction", "ceasefire", "attack"),
        },
        {
            "query": 'US China tariffs trade war semiconductors export controls',
            "category": "贸易",
            "label": "贸易 / 关税 / 出口管制冲击",
            "keywords": ("tariff", "trade", "china", "export control", "semiconductor", "curb"),
        },
    ]

    events: list[dict[str, Any]] = []
    for theme in themes:
        items = google_news_items(theme["query"], days=2)
        events.extend(
            choose_one_per_day(
                items,
                category=theme["category"],
                label=theme["label"],
                extra_keywords=theme["keywords"],
            )
        )
    return events


def discover_nvidia_official() -> list[dict[str, Any]]:
    """Official NVIDIA Newsroom releases; only product/architecture launches qualify."""
    try:
        root = ET.fromstring(request_bytes("https://nvidianews.nvidia.com/releases.xml"))
    except Exception:
        return []

    product_words = ("blackwell", "rubin", "gpu", "platform", "accelerator", "ai factory", "dgx", "grace")
    action_words = ("launch", "unveil", "introduc", "announce")
    cutoff = datetime.now(timezone.utc).timestamp() - 4 * 86400
    out = []
    for item in root.findall(".//item"):
        title = re.sub(r"\s+", " ", (item.findtext("title") or "").strip())
        lower = title.lower()
        if not title or not any(x in lower for x in product_words) or not any(x in lower for x in action_words):
            continue
        pub_raw = item.findtext("pubDate") or ""
        try:
            pub = parsedate_to_datetime(pub_raw).astimezone(timezone.utc)
        except Exception:
            continue
        if pub.timestamp() < cutoff:
            continue
        day = pub.date().isoformat()
        out.append({
            "event_id": stable_id("AI", day, "NVIDIA 重要新品 / 架构发布"),
            "kind": "point",
            "date": day,
            "label": "NVIDIA 重要新品 / 架构发布",
            "category": "AI",
            "importance": "High",
            "status": "confirmed",
            "confidence": 0.98,
            "auto_generated": True,
            "source": "NVIDIA Newsroom",
            "source_url": (item.findtext("link") or "https://nvidianews.nvidia.com/").strip(),
            "headline": title,
            "detected_at": now_iso(),
        })
    return out


def parse_fomc_schedule() -> list[dict[str, Any]]:
    """Store upcoming FOMC decision dates from the official Fed calendar.

    Uses the structured ``.fomc-meeting`` HTML containers so minutes-release
    dates (which appear in sibling columns) are never mistaken for meetings.
    """
    url = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
    try:
        soup = BeautifulSoup(request_text(url), "html.parser")
    except Exception:
        return []

    now_d = datetime.now(timezone.utc).date()
    valid_years = {now_d.year, now_d.year + 1}
    months = {
        "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
        "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6,
        "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9, "sep": 9,
        "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
    }
    out = []
    seen_dates: set[str] = set()

    for panel in soup.select("div.panel"):
        heading = panel.select_one(".panel-heading")
        if not heading:
            continue
        m_year = re.search(r"\b(20\d{2})\s+FOMC\s+Meetings\b", heading.get_text(" ", strip=True))
        if not m_year:
            continue
        year = int(m_year.group(1))
        if year not in valid_years:
            continue

        for row in panel.select("div.fomc-meeting"):
            m_el = row.select_one(".fomc-meeting__month")
            d_el = row.select_one(".fomc-meeting__date")
            if not m_el or not d_el:
                continue
            month_raw = m_el.get_text(" ", strip=True).lower()
            date_raw = d_el.get_text(" ", strip=True)
            # Handle split-month meetings such as "April/May" -> end month is May.
            month_parts = [p.strip().rstrip(".") for p in month_raw.split("/") if p.strip()]
            if not month_parts or month_parts[-1] not in months:
                continue
            end_month = months[month_parts[-1]]
            nums = [int(n) for n in re.findall(r"\d{1,2}", date_raw)]
            if not nums:
                continue
            end_day = nums[-1]
            try:
                d = date(year, end_month, end_day)
            except ValueError:
                continue
            if d < now_d:
                continue
            date_str = d.isoformat()
            if date_str in seen_dates:
                continue
            seen_dates.add(date_str)
            out.append({
                "event_id": stable_id("利率", date_str, "FOMC 决议日"),
                "kind": "point",
                "date": date_str,
                "label": "FOMC 决议日",
                "category": "利率",
                "importance": "High",
                "status": "scheduled",
                "confidence": 1.0,
                "auto_generated": True,
                "source": "Federal Reserve",
                "source_url": url,
            })

    return out


def parse_cpi_schedule() -> list[dict[str, Any]]:
    url = "https://www.bls.gov/schedule/news_release/cpi.htm"
    try:
        soup = BeautifulSoup(request_text(url), "html.parser")
    except Exception:
        return []
    now_d = datetime.now(timezone.utc).date()
    out = []
    for row in soup.find_all("tr"):
        cells = [re.sub(r"\s+", " ", c.get_text(" ", strip=True)) for c in row.find_all(["th", "td"])]
        if len(cells) < 3 or "Release Date" in cells:
            continue
        date_text = cells[1]
        parsed = None
        for fmt in ("%b. %d, %Y", "%B %d, %Y", "%b %d, %Y"):
            try:
                parsed = datetime.strptime(date_text, fmt).date()
                break
            except ValueError:
                pass
        if parsed is None or parsed < now_d:
            continue
        date_str = parsed.isoformat()
        out.append({
            "event_id": stable_id("宏观", date_str, "美国 CPI 发布"),
            "kind": "point",
            "date": date_str,
            "label": "美国 CPI 发布",
            "category": "宏观",
            "importance": "Medium",
            "status": "scheduled",
            "confidence": 1.0,
            "auto_generated": True,
            "source": "U.S. Bureau of Labor Statistics",
            "source_url": url,
        })
    return out


def _parse_iso_date(value: Any) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def _passes_quality_filter(event: dict[str, Any]) -> bool:
    if not isinstance(event, dict):
        return False
    status = str(event.get("status", "")).lower()
    if status == "confirmed":
        return True
    source = str(event.get("source", ""))
    headline = str(event.get("headline", ""))
    if not is_priority_source(source):
        return False
    if headline and NOISE_HEADLINE_RE.search(strip_publisher_suffix(headline)):
        return False
    conf = float(event.get("confidence") or 0)
    return conf >= 0.85


def merge_and_prune_events(
    old_events: list[dict[str, Any]],
    new_events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    # 1. Merge by event_id, keeping higher-confidence version and preserving original detected_at.
    by_id: dict[str, dict[str, Any]] = {}
    for event in old_events + new_events:
        if not _passes_quality_filter(event):
            continue
        key = str(
            event.get("event_id")
            or stable_id(
                str(event.get("category")),
                str(event.get("date") or event.get("start")),
                str(event.get("label")),
            )
        )
        if key not in by_id:
            by_id[key] = dict(event)
            continue
        old_ev = by_id[key]
        old_conf = float(old_ev.get("confidence") or 0)
        new_conf = float(event.get("confidence") or 0)
        if new_conf > old_conf or (
            str(event.get("status", "")).lower() == "confirmed"
            and str(old_ev.get("status", "")).lower() != "confirmed"
        ):
            merged_ev = {**old_ev, **event}
            if old_ev.get("detected_at"):
                merged_ev["detected_at"] = old_ev["detected_at"]
            by_id[key] = merged_ev

    # 2. Enforce headline deduplication and per-label cooldown chronologically.
    ordered = sorted(
        by_id.values(),
        key=lambda e: (
            str(e.get("date") or e.get("start") or ""),
            0 if str(e.get("status", "")).lower() == "confirmed" else 1,
            -float(e.get("confidence") or 0),
        ),
    )
    kept: list[dict[str, Any]] = []
    seen_headlines: set[str] = set()
    last_date_by_label: dict[str, date] = {}

    for ev in ordered:
        fp = headline_fingerprint(ev.get("headline", ""))
        if fp and fp in seen_headlines:
            continue
        ev_date = _parse_iso_date(ev.get("date") or ev.get("start"))
        label = str(ev.get("label", ""))
        is_confirmed = str(ev.get("status", "")).lower() == "confirmed"
        cooldown = THEME_COOLDOWN_DAYS.get(label, DEFAULT_COOLDOWN_DAYS)
        prev_date = last_date_by_label.get(label)
        if not is_confirmed and ev_date and prev_date and (ev_date - prev_date).days < cooldown:
            continue
        kept.append(ev)
        if fp:
            seen_headlines.add(fp)
        if ev_date:
            last_date_by_label[label] = ev_date

    return kept


def merge_scheduled_events(
    old_scheduled: list[dict[str, Any]],
    new_scheduled: list[dict[str, Any]],
    *,
    today_utc: date | None = None,
) -> list[dict[str, Any]]:
    today_utc = today_utc or datetime.now(timezone.utc).date()
    # When fresh official calendar entries were fetched for a label (e.g. FOMC
    # or CPI), prefer the freshly parsed official schedule over stale rows so
    # previously mis-parsed dates (such as minutes release dates) are purged.
    refreshed_labels = {str(e.get("label", "")) for e in new_scheduled if isinstance(e, dict)}
    pool = [
        e for e in old_scheduled
        if isinstance(e, dict) and str(e.get("label", "")) not in refreshed_labels
    ] + [e for e in new_scheduled if isinstance(e, dict)]

    merged: dict[str, dict[str, Any]] = {}
    for event in pool:
        ev_date = _parse_iso_date(event.get("date") or event.get("start"))
        if ev_date is None or ev_date < today_utc:
            continue
        key = str(
            event.get("event_id")
            or stable_id(str(event.get("category")), str(event.get("date")), str(event.get("label")))
        )
        merged[key] = dict(event)
    return sorted(merged.values(), key=lambda e: str(e.get("date") or ""))


def _semantic_snapshot(events: list[dict[str, Any]], scheduled: list[dict[str, Any]]) -> str:
    def _strip_volatile(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for r in rows:
            item = {k: v for k, v in r.items() if k != "detected_at"}
            out.append(item)
        return out

    return json.dumps(
        {"events": _strip_volatile(events), "scheduled_events": _strip_volatile(scheduled)},
        ensure_ascii=False,
        sort_keys=True,
    )


def main() -> int:
    existing = load_existing()
    discovered = []
    failures = []

    try:
        discovered.extend(discover_nvidia_official())
    except Exception as exc:
        failures.append(f"nvidia:{exc}")
    try:
        discovered.extend(discover_news_events())
    except Exception as exc:
        failures.append(f"news:{exc}")

    scheduled = []
    try:
        scheduled.extend(parse_fomc_schedule())
    except Exception as exc:
        failures.append(f"fomc:{exc}")
    try:
        scheduled.extend(parse_cpi_schedule())
    except Exception as exc:
        failures.append(f"cpi:{exc}")

    old_events = existing.get("events", []) or []
    old_scheduled = existing.get("scheduled_events", []) or []
    final_events = merge_and_prune_events(old_events, discovered)
    final_scheduled = merge_scheduled_events(old_scheduled, scheduled)

    changed = _semantic_snapshot(old_events, old_scheduled) != _semantic_snapshot(final_events, final_scheduled)
    summary = {
        "changed": changed,
        "discovered_count": len(discovered),
        "scheduled_count": len(scheduled),
        "persisted_events": len(final_events),
        "persisted_scheduled": len(final_scheduled),
        "failures": failures,
    }
    if not changed and DATA_PATH.exists():
        print(json.dumps(summary, ensure_ascii=False))
        return 0

    payload = {
        "updated_at": now_iso(),
        "events": final_events,
        "scheduled_events": final_scheduled,
        "last_run": summary,
    }
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATA_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
