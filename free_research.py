"""
Free, keyless research sources for the forecasting bot.

Everything here is best-effort: every function catches its own errors and
returns an empty result, so a dead source never blocks a forecast.

Sources:
- Google News RSS search (dated headlines)
- GDELT DOC 2.0 API (dated headlines, max 1 request / 5 s)
- Wikipedia API (intro extract of the best-matching article)
- URLs named in the question's resolution criteria / fine print / background
  (plain-text page extract; FRED series fetched as keyless CSV)
- Prediction markets: Polymarket gamma API, Manifold API, Kalshi public search
"""

from __future__ import annotations

import asyncio
import html
import json
import logging
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

import httpx

logger = logging.getLogger(__name__)

UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36 metaculus-forecast-bot"
)
TIMEOUT = httpx.Timeout(20.0, connect=10.0)

_STOP = set(
    """a an the of in on at to for by with from and or not no will would be is are was were
    this that these those it its as than then before after between during until what which
    who whom how when where why any all each more most less least over under above below
    into out up down yes resolve resolves resolved question date dates value values number
    per according reported report reports official least greater higher lower 2025 2026 2027
    2028 2029 2030 january february march april may june july august september october
    november december""".split()
)


def _words(text: str) -> set[str]:
    return {
        w
        for w in re.findall(r"[a-z0-9][a-z0-9\-\.]+", (text or "").lower())
        if w not in _STOP and len(w) > 2
    }


def relevance(a: str, b: str) -> float:
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / min(len(wa), len(wb))


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        headers={"User-Agent": UA}, timeout=TIMEOUT, follow_redirects=True
    )


def _fmt_date(dt: datetime | None) -> str:
    return dt.strftime("%Y-%m-%d") if dt else "date?"


def _parse_iso(s) -> datetime | None:
    if s is None:
        return None
    try:
        if isinstance(s, (int, float)):
            # Manifold uses ms epoch
            return datetime.fromtimestamp(s / 1000 if s > 1e11 else s, tz=timezone.utc)
        s = str(s).replace("Z", "+00:00")
        return datetime.fromisoformat(s)
    except Exception:
        return None


# --------------------------------------------------------------------- news


async def google_news(
    query: str, max_items: int = 8, days: int | None = None, as_of: datetime | None = None
) -> list[dict]:
    """as_of (backtests): only headlines published before that moment (Google `before:`/`after:`
    operators are day-granular, so items are also filtered by their own pubDate)."""
    if as_of is not None:
        start = as_of - timedelta(days=days or 120)
        q = f"{query} after:{start:%Y-%m-%d} before:{as_of:%Y-%m-%d}"
    else:
        q = query + (f" when:{days}d" if days else "")
    url = (
        "https://news.google.com/rss/search?q="
        + urllib.parse.quote_plus(q)
        + "&hl=en-US&gl=US&ceid=US:en"
    )
    try:
        async with _client() as c:
            r = await c.get(url)
            r.raise_for_status()
        root = ET.fromstring(r.content)
        items = []
        for it in root.iter("item"):
            title = (it.findtext("title") or "").strip()
            src = (it.findtext("source") or "").strip()
            pub = it.findtext("pubDate")
            dt = None
            try:
                dt = parsedate_to_datetime(pub) if pub else None
            except Exception:
                pass
            items.append({"title": title, "source": src, "date": dt, "via": "GoogleNews"})
        if as_of is not None:
            items = [it for it in items if it["date"] is not None and it["date"] <= as_of]
        items.sort(key=lambda x: x["date"] or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
        return items[:max_items]
    except Exception as e:
        logger.warning(f"Google News failed for '{query}': {e}")
        return []


_gdelt_lock: asyncio.Lock | None = None
_gdelt_last = 0.0


async def gdelt(query: str, max_items: int = 8, timespan: str = "30d", as_of: datetime | None = None) -> list[dict]:
    global _gdelt_lock, _gdelt_last
    if _gdelt_lock is None:
        _gdelt_lock = asyncio.Lock()
    words = [w for w in re.findall(r"[A-Za-z0-9]+", query) if len(w) > 2][:6]
    if not words:
        return []
    q = " ".join(words)
    url = (
        "https://api.gdeltproject.org/api/v2/doc/doc?query="
        + urllib.parse.quote(q)
        + f"&mode=artlist&maxrecords={max_items}&format=json&sort=datedesc&sourcelang=english"
    )
    if as_of is not None:
        start = as_of - timedelta(days=30)
        url += f"&startdatetime={start:%Y%m%d%H%M%S}&enddatetime={as_of:%Y%m%d%H%M%S}"
    else:
        url += f"&timespan={timespan}"
    try:
        async with _gdelt_lock:
            wait = 5.5 - (time.time() - _gdelt_last)
            if wait > 0:
                await asyncio.sleep(wait)
            async with _client() as c:
                r = await c.get(url)
            _gdelt_last = time.time()
        if r.status_code != 200 or not r.text.strip().startswith("{"):
            return []
        arts = json.loads(r.text).get("articles", [])
        out = []
        for a in arts:
            dt = None
            try:
                dt = datetime.strptime(a.get("seendate", ""), "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
            except Exception:
                pass
            if as_of is not None and (dt is None or dt > as_of):
                continue
            out.append({"title": a.get("title", ""), "source": a.get("domain", ""), "date": dt, "via": "GDELT"})
        return out
    except Exception as e:
        logger.warning(f"GDELT failed for '{query}': {e}")
        return []


async def _wikipedia_as_of(c: httpx.AsyncClient, title: str, as_of: datetime, max_chars: int) -> str:
    r = await c.get(
        "https://en.wikipedia.org/w/api.php",
        params={"action": "query", "prop": "revisions", "titles": title, "rvlimit": 1, "rvdir": "older",
                "rvstart": as_of.strftime("%Y-%m-%dT%H:%M:%SZ"), "rvprop": "ids|timestamp", "format": "json"},
    )
    for p in r.json().get("query", {}).get("pages", {}).values():
        revs = p.get("revisions") or []
        if not revs:
            return ""
        r2 = await c.get(
            "https://en.wikipedia.org/w/api.php",
            params={"action": "parse", "oldid": revs[0]["revid"], "prop": "text", "section": 0, "format": "json"},
        )
        txt = _html_to_text(r2.json().get("parse", {}).get("text", {}).get("*", ""))
        txt = re.sub(r"\[\d+\]", "", txt).strip()
        if txt:
            return f"Wikipedia '{title}' (revision of {revs[0]['timestamp'][:10]}): {txt[:max_chars]}"
    return ""


async def wikipedia(query: str, max_chars: int = 1500, as_of: datetime | None = None) -> str:
    try:
        async with _client() as c:
            r = await c.get(
                "https://en.wikipedia.org/w/api.php",
                params={"action": "query", "list": "search", "srsearch": query, "format": "json", "srlimit": 1},
            )
            hits = r.json().get("query", {}).get("search", [])
            if not hits:
                return ""
            title = hits[0]["title"]
            if as_of is not None:
                return await _wikipedia_as_of(c, title, as_of, max_chars)
            r = await c.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query", "prop": "extracts|revisions", "exintro": 1, "explaintext": 1,
                    "titles": title, "format": "json", "rvprop": "timestamp",
                },
            )
            pages = r.json().get("query", {}).get("pages", {})
            for p in pages.values():
                ext = (p.get("extract") or "").strip()
                rev = (p.get("revisions") or [{}])[0].get("timestamp", "")[:10]
                if ext:
                    return f"Wikipedia '{title}' (last edited {rev}): {ext[:max_chars]}"
        return ""
    except Exception as e:
        logger.warning(f"Wikipedia failed for '{query}': {e}")
        return ""


# ---------------------------------------------------------- resolution URLs

URL_RE = re.compile(r"https?://[^\s\)\]\}\"'<>]+")


def extract_urls(*texts: str) -> list[str]:
    seen, out = set(), []
    for t in texts:
        for u in URL_RE.findall(t or ""):
            u = u.rstrip(".,;:")
            if "metaculus.com" in u or u in seen:
                continue
            seen.add(u)
            out.append(u)
    return out


def _html_to_text(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style|noscript|svg|nav|footer|header|form)[^>]*>.*?</\1>", " ", raw)
    raw = re.sub(r"(?s)<!--.*?-->", " ", raw)
    raw = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</li>|</tr>|</h\d>", "\n", raw)
    raw = re.sub(r"<[^>]+>", " ", raw)
    raw = html.unescape(raw)
    raw = re.sub(r"[ \t\r\f\v]+", " ", raw)
    raw = re.sub(r"\n\s*\n+", "\n", raw)
    return raw.strip()


async def fred_series(series_id: str) -> str:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    try:
        async with _client() as c:
            r = await c.get(url)
            r.raise_for_status()
        rows = [l.split(",") for l in r.text.strip().splitlines()[1:]]
        rows = [(d, v) for d, v in rows if v not in (".", "")]
        if not rows:
            return ""
        last = rows[-12:]
        vals = [float(v) for _, v in rows[-260:]]
        txt = ", ".join(f"{d}: {v}" for d, v in last)
        return (
            f"FRED {series_id} (fetched today): latest {rows[-1][0]} = {rows[-1][1]}; "
            f"last obs: {txt}; min/max of last {len(vals)} obs: {min(vals)} / {max(vals)}"
        )
    except Exception as e:
        logger.warning(f"FRED fetch failed for {series_id}: {e}")
        return ""


async def _wayback_snapshot(c: httpx.AsyncClient, url: str, as_of: datetime) -> str | None:
    """Latest archive.org snapshot taken at or before as_of (backtests only), or None."""
    r = await c.get(
        "https://web.archive.org/cdx/search/cdx",
        params={"url": url, "to": as_of.strftime("%Y%m%d%H%M%S"), "limit": "-1",
                "filter": "statuscode:200", "fl": "timestamp", "output": "json"},
    )
    rows = r.json() if r.status_code == 200 and r.text.strip().startswith("[") else []
    if len(rows) < 2:
        return None
    ts = rows[-1][0]
    if ts > as_of.strftime("%Y%m%d%H%M%S"):
        return None
    return ts


async def fetch_url_text(url: str, max_chars: int = 3500, as_of: datetime | None = None) -> str:
    """Plain-text extract of a page. With as_of (backtests) the page is read from the latest
    archive.org snapshot before that moment; no snapshot -> empty (never the live page)."""
    m = re.search(r"fred\.stlouisfed\.org/(?:series|graph)/(?:\?id=)?([A-Za-z0-9_]+)", url)
    if m and as_of is None:
        return await fred_series(m.group(1))
    try:
        async with _client() as c:
            label = "fetched today"
            target = url
            if as_of is not None:
                ts = await _wayback_snapshot(c, url, as_of)
                if not ts:
                    return ""
                target = f"https://web.archive.org/web/{ts}id_/{url}"
                label = f"archived {ts[:4]}-{ts[4:6]}-{ts[6:8]}"
            r = await c.get(target)
        if r.status_code >= 400:
            return ""
        ctype = r.headers.get("content-type", "")
        if "html" not in ctype and "text" not in ctype and "json" not in ctype:
            return ""
        text = _html_to_text(r.text) if "html" in ctype else r.text
        note = dynamic_page_note(r.text, text) if "html" in ctype else ""
        return f"Page {url} ({label}{note}): {text[:max_chars]}"
    except Exception as e:
        logger.warning(f"Fetch failed for {url}: {e}")
        return ""


_JS_HINTS = re.compile(
    r"enable javascript|javascript is required|you need to enable|loading\.\.\.|please wait|"
    r"__next_data__|id=\"root\"|id=\"app\"|ng-app|data-reactroot|window\.__",
    re.I,
)
_EMPTY_VALUE_HINTS = re.compile(r"\b(?:total[^\n]{0,30}?:\s*0\b|no (?:records|results|data|incidents) (?:found|available)|showing 0)", re.I)


def dynamic_page_note(raw_html: str, text: str) -> str:
    """Pages that fill their data in with JavaScript read as empty or as zero counts when fetched
    statically (e.g. UKMTO's incidents portal read as 'Total alerts: 0' on a question that resolved
    YES). Flag them so neither the summarizer nor the forecaster treats the blank as data."""
    words = len(text.split())
    js = bool(_JS_HINTS.search(raw_html[:200000]))
    zero = bool(_EMPTY_VALUE_HINTS.search(text))
    if zero or (js and words < 600) or words < 80:
        return (
            "; WARNING: this page likely loads its data with JavaScript, so this static copy may show empty "
            "tables or zero counts that are NOT the real values; do not treat missing/zero figures on it as evidence"
        )
    return ""


def relevant_excerpt(page: str, question_text: str, max_chars: int = 1800) -> str:
    """Keep the lines of a fetched page that share the most words with the question
    (pages usually open with menus/boilerplate), in their original order."""
    if not page:
        return ""
    head, _, body = page.partition("): ")
    lines = [l.strip() for l in body.splitlines() if len(l.strip()) > 25]
    if not lines:
        return page[:max_chars]
    qw = _words(question_text)
    scored = []
    for i, l in enumerate(lines):
        lw = _words(l)
        hit = len(lw & qw)
        has_num = 1 if re.search(r"\d", l) else 0
        scored.append((hit + 0.3 * has_num, i))
    keep, total = set(), 0
    for sc, i in sorted(scored, key=lambda x: (-x[0], x[1])):
        if sc <= 0 or total > max_chars:
            break
        keep.add(i)
        total += len(lines[i]) + 1
    if not keep:
        return ""
    out = "\n".join(lines[i][:400] for i in sorted(keep))
    return f"{head}):\n{out[:max_chars]}"


# ------------------------------------------------------- prediction markets


def _rank(rows: list[dict], limit: int, per_event: int = 2) -> list[dict]:
    """Most relevant first; within ties prefer informative (non-extreme) and liquid
    markets; at most `per_event` outcomes from one multi-outcome event."""
    def score(m):
        informative = 0.1 if 0.02 <= m.get("yes", 0.5) <= 0.98 else 0.0
        return (round(m["rel"], 2) + informative, m.get("yes", 0), m["volume"])
    rows = sorted(rows, key=score, reverse=True)
    out, per = [], {}
    for m in rows:
        k = m.get("event", m["title"])
        if per.get(k, 0) >= per_event:
            continue
        per[k] = per.get(k, 0) + 1
        out.append(m)
        if len(out) >= limit:
            break
    return out


async def polymarket(query: str, question_text: str, limit: int = 3) -> list[dict]:
    try:
        async with _client() as c:
            r = await c.get(
                "https://gamma-api.polymarket.com/public-search",
                params={"q": query, "limit_per_type": 8, "events_status": "active"},
            )
            data = r.json()
        out = []
        for ev in data.get("events", []) or []:
            if ev.get("closed"):
                continue
            for m in ev.get("markets", []) or []:
                if m.get("closed") or not m.get("active", True):
                    continue
                try:
                    outcomes = json.loads(m.get("outcomes") or "[]")
                    prices = json.loads(m.get("outcomePrices") or "[]")
                except Exception:
                    continue
                if not prices:
                    continue
                title = m.get("question") or ev.get("title", "")
                price_txt = ", ".join(f"{o} {float(p)*100:.0f}%" for o, p in zip(outcomes, prices))
                out.append({
                    "platform": "Polymarket",
                    "title": title,
                    "price": price_txt,
                    "close": _parse_iso(m.get("endDate") or ev.get("endDate")),
                    "volume": float(m.get("volume") or 0),
                    "rel": relevance(title + " " + ev.get("title", ""), question_text),
                    "event": "pm:" + str(ev.get("id")),
                    "yes": float(prices[0]),
                    "url": f"https://polymarket.com/event/{ev.get('slug','')}",
                })
        return _rank(out, limit)
    except Exception as e:
        logger.warning(f"Polymarket failed for '{query}': {e}")
        return []


async def manifold(query: str, question_text: str, limit: int = 3) -> list[dict]:
    try:
        async with _client() as c:
            r = await c.get(
                "https://api.manifold.markets/v0/search-markets",
                params={"term": query, "limit": 10, "filter": "open", "sort": "score"},
            )
            data = r.json()
        out = []
        for m in data or []:
            if m.get("isResolved") or m.get("probability") is None:
                continue
            title = m.get("question", "")
            out.append({
                "platform": "Manifold (play money)",
                "title": title,
                "price": f"Yes {m['probability']*100:.0f}%",
                "close": _parse_iso(m.get("closeTime")),
                "volume": float(m.get("volume") or 0),
                "rel": relevance(title, question_text),
                "event": "mf:" + str(m.get("id")),
                "yes": float(m["probability"]),
                "url": m.get("url", ""),
            })
        return _rank(out, limit)
    except Exception as e:
        logger.warning(f"Manifold failed for '{query}': {e}")
        return []


async def kalshi(query: str, question_text: str, limit: int = 3) -> list[dict]:
    try:
        async with _client() as c:
            r = await c.get(
                "https://api.elections.kalshi.com/v1/search/series",
                params={"query": query, "page_size": 5},
            )
            data = r.json()
        out = []
        for s in data.get("current_page", []) or []:
            for m in s.get("markets", []) or []:
                if m.get("result"):
                    continue
                title = m.get("title") or f"{s.get('event_title','')} {m.get('yes_subtitle','')}"
                lp = m.get("last_price")
                if lp is None:
                    continue
                out.append({
                    "platform": "Kalshi",
                    "title": f"{title} [{m.get('yes_subtitle','')}]",
                    "price": f"Yes {lp}% (bid {m.get('yes_bid')}/ask {m.get('yes_ask')})",
                    "close": _parse_iso(m.get("close_ts")),
                    "volume": float(s.get("total_volume") or 0),
                    "rel": relevance(title + " " + s.get("event_title", ""), question_text),
                    "event": "ks:" + str(s.get("event_ticker")),
                    "yes": float(lp) / 100,
                    "url": f"https://kalshi.com/markets/{s.get('series_ticker','').lower()}",
                })
        return _rank(out, limit)
    except Exception as e:
        logger.warning(f"Kalshi failed for '{query}': {e}")
        return []


async def market_anchors(query: str, question_text: str, min_rel: float = 0.3) -> str:
    results = await asyncio.gather(
        polymarket(query, question_text), manifold(query, question_text), kalshi(query, question_text),
        return_exceptions=True,
    )
    rows = []
    for res in results:
        if isinstance(res, BaseException):
            continue
        rows.extend(m for m in res if m["rel"] >= min_rel)
    rows = _rank(rows, 6)
    if not rows:
        return "Prediction markets: no matching market found on Polymarket/Manifold/Kalshi."
    lines = [
        "Possibly related prediction markets (auto-matched by keywords; may NOT match this "
        "question's exact criteria or dates; thin/play-money markets are weak evidence):"
    ]
    for m in rows:
        vol = f", volume ~{m['volume']:,.0f}" if m["volume"] else ""
        lines.append(
            f"- {m['platform']}: \"{m['title'][:140]}\" -> {m['price']}; closes {_fmt_date(m['close'])}{vol}"
        )
    return "\n".join(lines)


def format_headlines(items: list[dict], max_items: int = 14) -> str:
    seen, lines = set(), []
    items = sorted(items, key=lambda x: x["date"] or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
    for it in items:
        key = re.sub(r"\W+", "", it["title"].lower())[:60]
        if not it["title"] or key in seen:
            continue
        seen.add(key)
        lines.append(f"- [{_fmt_date(it['date'])}] {it['title']} ({it['source'] or it['via']})")
        if len(lines) >= max_items:
            break
    return "\n".join(lines)


def heuristic_query(question_text: str, n_words: int = 8) -> str:
    words = [w for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-\.']*", question_text) if w.lower() not in _STOP]
    return " ".join(words[:n_words])


# ------------------------------------------------------- Keenable web search (keyless by default)

import keenable  # noqa: E402

# Sizing (2026-12-23, "max Keenable within free-model headroom"): Keenable itself is not the limit
# (free key ~100k req/month ~ 3,300/day; this uses ~8 per question). The limit is what the free
# summarizer reads well: survey of bot results says 2-5 good sources beats flooding. So: 4 searches,
# read up to 4 full pages chosen by relevance + officialness, pass at most 7 results, block <= 9,000 chars.
KEENABLE_SEARCHES = 4     # per question (3 news queries + 1 official/primary-source query)
KEENABLE_FETCHES = 4      # full pages read per question (live only)
KEENABLE_KEEP = 7         # results passed on to the summarizer
KEENABLE_BLOCK_CHARS = 9000
KEENABLE_PAGE_CHARS = 1500  # excerpt per fully read page
_SKIP_HOSTS = ("news.google.com", "msn.com", "ainvest.com", "newsbreak.com", "biztoc.com", "ground.news",
               "flipboard.com", "reddit.com", "x.com", "twitter.com", "facebook.com", "youtube.com", "tiktok.com",
               "quora.com", "pinterest.com")


_OFFICIAL_SUFFIX = (".gov", ".mil", ".int", ".edu", ".gov.uk", ".gc.ca", ".gov.au", ".europa.eu", ".un.org",
                    ".who.int", ".imf.org", ".worldbank.org", ".oecd.org", ".federalreserve.gov", ".bls.gov",
                    ".census.gov", ".noaa.gov", ".nasa.gov", ".sec.gov", ".fda.gov", ".cdc.gov")
_MAJOR_NEWS = ("reuters.com", "apnews.com", "bloomberg.com", "ft.com", "wsj.com", "nytimes.com", "bbc.com",
               "bbc.co.uk", "theguardian.com", "economist.com", "cnbc.com", "politico.com", "axios.com",
               "washingtonpost.com", "aljazeera.com", "nature.com", "science.org")


_TRACKING = re.compile(r"^(rev|utm_[a-z]+|ref|fbclid|gclid|mc_cid|mc_eid|cmpid|src)$", re.I)


def _dedupe_key(u: str) -> str:
    """norm_url without tracking/cache-buster params (ukmto.org PDFs come back with and without ?rev=)."""
    pr = urllib.parse.urlparse(u)
    q = [(k, v) for k, v in urllib.parse.parse_qsl(pr.query) if not _TRACKING.match(k)]
    return keenable.norm_url(urllib.parse.urlunparse(pr._replace(query=urllib.parse.urlencode(q), fragment="")))


def _source_bonus(u: str, resolution_hosts: set[str]) -> float:
    h = _host(u)
    if h in resolution_hosts or any(h.endswith("." + r) for r in resolution_hosts):
        return 1.0   # the site the question resolves on
    if h.endswith(_OFFICIAL_SUFFIX) or h.startswith(("gov.", "www.gov.")):
        return 0.6
    if h.endswith(_MAJOR_NEWS) or h in _MAJOR_NEWS:
        return 0.3
    return 0.0


def _host(u: str) -> str:
    h = (urllib.parse.urlparse(u).hostname or "").lower()
    return h[4:] if h.startswith("www.") else h


async def keenable_research(queries: list[str], question_text: str, resolution: str = "",
                            skip_urls: list[str] | None = None, as_of: datetime | None = None,
                            meta: dict | None = None) -> str:
    """Up to KEENABLE_SEARCHES searches + KEENABLE_FETCHES page reads. Pages to read are picked by
    relevance to the question + officialness (resolution-source site > government/official > major
    outlet), newest first on ties. Returns a text block for the summarizer, or "" when Keenable is
    off, rate-limited or fails. In backtests (as_of set) only pages published and indexed before
    as_of are used, with no cards and no fetch (a fetch returns today's page).
    If `meta` is given it is filled with what was used (for the per-question source log)."""
    meta = meta if meta is not None else {}
    meta.update(searches=0, results=0, pages_read=0, urls=[], hosts=[], calls=0, r429=0)
    c0, r0 = keenable.STATS["calls"], keenable.STATS["r429"]
    if not keenable.enabled() or not queries:
        meta["skipped"] = "off" if not keenable.enabled() else "no queries"
        return ""
    qs = list(dict.fromkeys(q for q in queries if q))[:KEENABLE_SEARCHES]
    meta["searches"] = len(qs)
    objective = (
        f"Find dated facts that bear on this forecasting question: {question_text.strip()[:400]} "
        f"It resolves on: {' '.join(resolution.split())[:300]} "
        "Prefer official sources, primary data and original reporting by major outlets; skip opinion pieces and pundit forecasts."
    )
    kw = {"max_results": 6, "snippet_max_length": 900, "exclude_domains": list(_SKIP_HOSTS)}
    if as_of is not None:
        ts = as_of.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        kw.update(published_before=ts, acquired_before=ts, disable_cards=True)
    lists = await asyncio.gather(*(keenable.asearch(q, objective, **kw) for q in qs), return_exceptions=True)
    skip = {_dedupe_key(u) for u in (skip_urls or [])}
    res_hosts = {_host(u) for u in (skip_urls or []) if u}
    res_hosts |= {_host(u) for u in extract_urls(resolution)}
    res_hosts.discard("")
    qtext = question_text + " " + resolution[:600]
    cands, seen = [], set(skip)
    for qi, lst in enumerate(lists):
        if not isinstance(lst, list):
            continue
        for rank, r in enumerate(lst):
            k = _dedupe_key(r["url"])
            if k in seen or _host(r["url"]) in _SKIP_HOSTS:
                continue
            if as_of is not None and (r["published"] is None or r["published"] > as_of):
                continue
            seen.add(k)
            rel = relevance(r["title"] + " " + r["snippet"][:600], qtext)
            r = dict(r)
            r["score"] = rel + _source_bonus(r["url"], res_hosts) - 0.05 * rank
            cands.append(r)
    meta["calls"] = keenable.STATS["calls"] - c0
    meta["r429"] = keenable.STATS["r429"] - r0
    if not cands:
        meta["skipped"] = "no results (or 429/error)"
        return ""
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    cands.sort(key=lambda r: (round(r["score"], 2), r["published"] or epoch), reverse=True)
    rows, per_host = [], {}
    for r in cands:  # at most 4 results from one site, so one source cannot crowd out the rest
        h = _host(r["url"])
        if per_host.get(h, 0) >= 4:
            continue
        per_host[h] = per_host.get(h, 0) + 1
        rows.append(r)
        if len(rows) >= KEENABLE_KEEP:
            break
    pages = {}
    if as_of is None:
        to_fetch = [r["url"] for r in rows if not r["card"]][:KEENABLE_FETCHES]
        try:
            pages = await keenable.afetch(to_fetch, 20000)
        except Exception:
            pages = {}
    lines = []
    for r in rows:
        date = _fmt_date(r["published"])
        src = "Keenable data card" if r["card"] else _host(r["url"])
        p = pages.get(keenable.norm_url(r["url"]))
        body = ""
        if p:
            body = relevant_excerpt(f"page ({r['url']}): \n{p['content']}", qtext, KEENABLE_PAGE_CHARS)
            body = body.partition("):\n")[2] or body
            if body:
                meta["pages_read"] += 1
        if not body:
            body = re.sub(r"\s+", " ", r["snippet"])[:600]
        lines.append(f"- [{date}] {r['title'][:160]} ({src}) {r['url'] if not r['card'] else ''}\n  {body.strip()}")
        meta["urls"].append(r["url"])
        meta["hosts"].append(src)
    meta["results"] = len(rows)
    meta["calls"] = keenable.STATS["calls"] - c0
    meta["r429"] = keenable.STATS["r429"] - r0
    return ("WEB SEARCH RESULTS (Keenable; newest/most official first; check each date):\n" + "\n".join(lines))[:KEENABLE_BLOCK_CHARS]
