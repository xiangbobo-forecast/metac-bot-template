"""Keenable web search + fetch (https://docs.keenable.ai), keyless by default.

Keyless: POST /v1/search/public and /v1/fetch/public with an X-Keenable-Title header; limits are per IP
(hourly + per-second, shared with everything else on that IP, e.g. GitHub runners). With KEENABLE_API_KEY
set, the keyed paths are used with X-API-Key.

Every call is best effort: on any error or 429 it returns empty and never retries in a loop. A 429 blocks
all further calls in this process until Retry-After / limit.resets_at. KEENABLE=0 turns it off.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from datetime import datetime, timezone

import httpx

logger = logging.getLogger(__name__)

BASE = "https://api.keenable.ai/v1"
TITLE = os.environ.get("KEENABLE_TITLE", "xiangbobo-forecast")
TIMEOUT = httpx.Timeout(25.0, connect=8.0)
MIN_GAP = 0.35           # seconds between calls from this process (per-second limit is shared per IP)
MAX_CALLS = int(os.environ.get("KEENABLE_MAX_CALLS", "300"))   # hard cap per process run

STATS = {"calls": 0, "ok": 0, "r429": 0, "errors": 0, "blocked_until": 0.0, "last_429": ""}
_lock = threading.Lock()
_last = [0.0]
_alock: asyncio.Lock | None = None


def enabled() -> bool:
    return os.environ.get("KEENABLE", "1").strip().lower() not in ("0", "false", "off", "no")


def _key() -> str:
    return os.environ.get("KEENABLE_API_KEY", "").strip()


def _url(kind: str) -> str:
    return f"{BASE}/{kind}" if _key() else f"{BASE}/{kind}/public"


def _headers() -> dict:
    h = {"Content-Type": "application/json", "X-Keenable-Title": TITLE}
    if _key():
        h["X-API-Key"] = _key()
    return h


def _parse_ts(s) -> datetime | None:
    if not s or not isinstance(s, str):
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def _can_call() -> bool:
    if not enabled():
        return False
    if STATS["calls"] >= MAX_CALLS:
        return False
    return time.time() >= STATS["blocked_until"]


def _handle_429(r: httpx.Response) -> None:
    wait = 60.0
    try:
        wait = float(r.headers.get("retry-after", "") or 60)
    except ValueError:
        pass
    code = ""
    try:
        body = r.json()
        code = str(body.get("code", ""))
        resets = _parse_ts((body.get("limit") or {}).get("resets_at"))
        if resets:
            wait = max(wait, (resets - datetime.now(timezone.utc)).total_seconds())
    except Exception:
        pass
    STATS["r429"] += 1
    STATS["last_429"] = code or "429"
    wait = max(1.0, min(wait, 6 * 3600))
    STATS["blocked_until"] = time.time() + wait
    logger.warning(f"Keenable 429 ({code}); skipping Keenable for {wait:.0f}s")


def _search_body(query: str, objective: str = "", max_results: int = 5, snippet_max_length: int = 1200,
                 published_after: str | None = None, published_before: str | None = None,
                 acquired_before: str | None = None, exclude_domains=None, disable_cards: bool = False) -> dict:
    body = {"query": " ".join(query.split())[:300], "max_results": max(1, min(int(max_results), 20)),
            "snippet_max_length": max(180, min(int(snippet_max_length), 10000))}
    if objective:
        body["objective"] = " ".join(objective.split())[:950]
    if published_after:
        body["published_after"] = published_after
    if published_before:
        body["published_before"] = published_before
    if acquired_before:
        body["acquired_before"] = acquired_before
    if exclude_domains:
        body["exclude_domains"] = sorted({d.strip().lower() for d in exclude_domains if d and "/" not in d})[:900]
    if disable_cards:
        body["disable_cards"] = True
    return body


def _parse_search(r: httpx.Response) -> list[dict]:
    out = []
    for it in (r.json().get("results") or []):
        u = it.get("url") or ""
        if not u:
            continue
        out.append({
            "title": it.get("title") or "",
            "url": u,
            "snippet": it.get("snippet") or "",
            "published": _parse_ts(it.get("published_at")),
            "acquired": _parse_ts(it.get("acquired_at")),
            "card": u.startswith("https://cards.keenable.ai/"),
        })
    return out


def norm_url(u: str) -> str:
    """Compare URLs loosely: Fetch may return the page under a redirected form (www., trailing slash)."""
    u = (u or "").strip().lower().split("#")[0]
    for p in ("https://", "http://"):
        if u.startswith(p):
            u = u[len(p):]
    if u.startswith("www."):
        u = u[4:]
    return u.rstrip("/")


def _parse_fetch(r: httpx.Response) -> dict[str, dict]:
    """Keyed by norm_url() of the returned URL."""
    out = {}
    for it in (r.json().get("results") or []):
        if it.get("error") or not it.get("content"):
            continue
        out[norm_url(it.get("url") or "")] = {"title": it.get("title") or "", "content": it["content"],
                                    "published": _parse_ts(it.get("published_at"))}
    return out


def _done(r: httpx.Response, what: str) -> bool:
    if r.status_code == 429:
        _handle_429(r)
        return False
    if r.status_code != 200:
        STATS["errors"] += 1
        logger.warning(f"Keenable {what} HTTP {r.status_code}: {r.text[:200]}")
        return False
    STATS["ok"] += 1
    return True


# ------------------------------------------------------------------ sync (Delphi bot)
def _sync_post(kind: str, body: dict) -> httpx.Response | None:
    with _lock:
        if not _can_call():
            return None
        gap = MIN_GAP - (time.time() - _last[0])
        if gap > 0:
            time.sleep(gap)
        _last[0] = time.time()
        STATS["calls"] += 1
    try:
        with httpx.Client(timeout=TIMEOUT) as c:
            return c.post(_url(kind), headers=_headers(), json=body)
    except Exception as e:
        STATS["errors"] += 1
        logger.warning(f"Keenable {kind} failed: {str(e)[:120]}")
        return None


def search(query: str, objective: str = "", **kw) -> list[dict]:
    try:
        r = _sync_post("search", _search_body(query, objective, **kw))
        return _parse_search(r) if r is not None and _done(r, "search") else []
    except Exception as e:
        STATS["errors"] += 1
        logger.warning(f"Keenable search parse failed: {str(e)[:120]}")
        return []


def fetch(urls: list[str], max_chars: int = 8000) -> dict[str, dict]:
    urls = [u for u in urls if u][:10]
    if not urls:
        return {}
    try:
        r = _sync_post("fetch", {"urls": urls, "content": {"max_chars": int(max_chars)}})
        return _parse_fetch(r) if r is not None and _done(r, "fetch") else {}
    except Exception as e:
        STATS["errors"] += 1
        logger.warning(f"Keenable fetch parse failed: {str(e)[:120]}")
        return {}


# ------------------------------------------------------------------ async (Metaculus bot)
async def _async_post(kind: str, body: dict) -> httpx.Response | None:
    global _alock
    if _alock is None:
        _alock = asyncio.Lock()
    async with _alock:
        if not _can_call():
            return None
        gap = MIN_GAP - (time.time() - _last[0])
        if gap > 0:
            await asyncio.sleep(gap)
        _last[0] = time.time()
        STATS["calls"] += 1
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as c:
            return await c.post(_url(kind), headers=_headers(), json=body)
    except Exception as e:
        STATS["errors"] += 1
        logger.warning(f"Keenable {kind} failed: {str(e)[:120]}")
        return None


async def asearch(query: str, objective: str = "", **kw) -> list[dict]:
    try:
        r = await _async_post("search", _search_body(query, objective, **kw))
        return _parse_search(r) if r is not None and _done(r, "search") else []
    except Exception as e:
        STATS["errors"] += 1
        logger.warning(f"Keenable search parse failed: {str(e)[:120]}")
        return []


async def afetch(urls: list[str], max_chars: int = 8000) -> dict[str, dict]:
    urls = [u for u in urls if u][:10]
    if not urls:
        return {}
    try:
        r = await _async_post("fetch", {"urls": urls, "content": {"max_chars": int(max_chars)}})
        return _parse_fetch(r) if r is not None and _done(r, "fetch") else {}
    except Exception as e:
        STATS["errors"] += 1
        logger.warning(f"Keenable fetch parse failed: {str(e)[:120]}")
        return {}
