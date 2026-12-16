"""
Silent-failure alarm for the tournament workflow (read-only, posts nothing).

Fails (exit 1) when questions opened in the bot tournaments during the last WINDOW_HOURS
(and have been open for at least GRACE_HOURS), yet the bot has forecast on none of them.
A red workflow run is what the daily health check looks for.

    uv run python tools/health_check.py
"""

from __future__ import annotations

import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone

import requests

API = "https://www.metaculus.com/api/posts/"
TOURNAMENTS = (33121, 33204)  # Fall FutureEval 2026, MiniBench
BOT_USER_ID = int(os.environ.get("BOT_USER_ID", "313673"))
WINDOW_HOURS = 48
GRACE_HOURS = 1.0


def parse_time(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        pass
    m = re.search(r"(\d{4}-\d{2}-\d{2}) (\d{1,2}):(\d{2}) (AM|PM).*UTC([+-]\d{2}):(\d{2})", s)
    if not m:
        return None
    h = int(m.group(2)) % 12 + (12 if m.group(4) == "PM" else 0)
    tz = timezone(timedelta(hours=int(m.group(5)), minutes=int(m.group(6)) * (1 if m.group(5)[0] == "+" else -1)))
    return datetime.fromisoformat(f"{m.group(1)}T{h:02d}:{m.group(3)}:00").replace(tzinfo=tz)


def fetch(params: dict) -> list[dict]:
    h = {"Authorization": f"Token {os.environ['METACULUS_TOKEN']}", "User-Agent": "health-check"}
    out, off = [], 0
    while True:
        for i in range(5):
            r = requests.get(API, params={**params, "limit": 100, "offset": off}, headers=h, timeout=60)
            if r.status_code != 429:
                break
            time.sleep(10 * (i + 1))
        r.raise_for_status()
        d = r.json()
        out += d.get("results", [])
        if not d.get("next") or off > 1000:
            return out
        off += 100


def main() -> int:
    now = datetime.now(timezone.utc)
    since = now - timedelta(hours=WINDOW_HOURS)
    opened, forecasted = [], []
    for t in TOURNAMENTS:
        base = {"tournaments": t, "open_time__gt": (since - timedelta(days=1)).strftime("%Y-%m-%d")}
        posts = fetch(base)
        mine = {p["id"] for p in fetch({**base, "forecaster_id": BOT_USER_ID})}
        for p in posts:
            ot = parse_time(p.get("open_time"))
            if ot is None or not (since <= ot <= now - timedelta(hours=GRACE_HOURS)):
                continue
            opened.append((t, p["id"], p.get("title", "")[:70]))
            if p["id"] in mine:
                forecasted.append(p["id"])
    print(f"Questions opened in the last {WINDOW_HOURS}h (open >= {GRACE_HOURS}h): {len(opened)}; "
          f"bot forecast on: {len(forecasted)}")
    for t, pid, title in opened:
        print(f"  [{t}] {pid} {'OK ' if pid in forecasted else 'MISSING'} {title}")
    if opened and not forecasted:
        print(f"::error::ALERT: {len(opened)} tournament questions opened in the last {WINDOW_HOURS}h and the "
              f"bot posted ZERO forecasts on them. The tournament run is failing silently.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
