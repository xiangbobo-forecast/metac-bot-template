"""
Leak-aware offline backtest on RESOLVED binary questions. Never posts anything.

    uv run python tools/backtest.py --limit 40 --out backtest_out

For each recently resolved binary question in MiniBench / Fall FutureEval:
  * main.AS_OF is set to the question's open time, so prompts say "Today is <open date>" and
    research only uses sources dated before it: Google News (after:/before: + pubDate filter),
    GDELT (enddatetime), Wikipedia (revision as of that time), resolution-source pages
    (latest archive.org snapshot before open; no snapshot -> page skipped). Prediction markets
    are skipped (live/closed markets would leak the outcome).
  * One research run is shared by both configurations:
      OLD research = brief without the resolution-source extract (previous behaviour)
      NEW research = brief + resolution-source extract (only differs when a snapshot existed)
  * The 3-model ensemble forecasts on OLD research and, when it differs, on NEW research;
    then the critic reviews the NEW samples.
  * Configurations are scored offline from the same samples (Brier, log score), and against the
    bot's real live forecast on the same question (no leakage there).

Remaining leakage: the LLMs' own training data (cutoffs may postdate some questions) and
Wikipedia's search index (only the article title, content is the old revision).

Free-tier budget: the Groq slot of the ensemble is replaced by gemini-3.1-flash-lite here, so the
backtest does not burn the Groq daily token cap the live bot depends on. Results are cached per
question in <out>/cache, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("DISABLE_AIOHTTP_TRANSPORT", "True")

import main as bot_main  # noqa: E402
from forecasting_tools import BinaryPrediction, BinaryQuestion, GeneralLlm  # noqa: E402

logger = logging.getLogger("backtest")
API = "https://www.metaculus.com/api"
TOURNAMENTS = (33204, 33121)  # MiniBench, Fall FutureEval 2026
BOT_USER_ID = 313673
BACKTEST_ENSEMBLE = (
    "gemini/gemma-4-31b-it",
    "gemini/gemini-3.5-flash",
    "gemini/gemini-3.1-flash-lite",
)


def _get(url: str, params: dict | None = None) -> dict:
    h = {"Authorization": f"Token {os.environ['METACULUS_TOKEN']}", "User-Agent": "backtest"}
    for i in range(6):
        r = requests.get(url, params=params, headers=h, timeout=60)
        if r.status_code == 429:
            time.sleep(10 * (i + 1))
            continue
        r.raise_for_status()
        return r.json()
    r.raise_for_status()
    return {}


def resolved_binary_posts(limit: int, cache: Path, tournaments=TOURNAMENTS, skip: set | None = None) -> list[dict]:
    f = cache / "posts.json"
    if f.exists():
        return json.loads(f.read_text())
    skip = skip or set()
    posts = []
    for t in tournaments:
        off = 0
        while True:
            d = _get(f"{API}/posts/", {"tournaments": t, "statuses": "resolved", "forecast_type": "binary", "limit": 100, "offset": off})
            posts += [p for p in d.get("results", []) if (p.get("question") or {}).get("type") == "binary"]
            if not d.get("next") or not d.get("results") or off >= 1500:
                break
            off += 100
    seen = set()
    posts = [p for p in posts if p["id"] not in skip and not (p["id"] in seen or seen.add(p["id"]))]
    posts.sort(key=lambda p: (p.get("question") or {}).get("open_time") or "", reverse=True)
    out = []
    for p in posts:
        if len(out) >= limit:
            break
        det = _get(f"{API}/posts/{p['id']}/")
        time.sleep(1.2)
        if det["question"].get("resolution") in ("yes", "no"):
            out.append(det)
    out.sort(key=lambda d: d["question"].get("open_time") or "", reverse=True)
    out = out[:limit]
    f.write_text(json.dumps(out))
    return out


def live_forecast(post: dict) -> float | None:
    mf = (post["question"].get("my_forecasts") or {}).get("latest")
    if not mf:
        return None
    return float(mf["forecast_values"][1])


def make_bot():
    bot = bot_main.FallTemplateBot2026(
        research_reports_per_question=1,
        predictions_per_research_report=3,
        publish_reports_to_metaculus=False,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=False,
        llms={
            "default": GeneralLlm(model="gemini/gemma-4-31b-it", temperature=0.3, timeout=120, allowed_tries=8),
            "summarizer": "gemini/gemini-3.1-flash-lite",
            "researcher": "free-sources",
            "parser": "gemini/gemini-3.1-flash-lite",
        },
    )
    bot.ENSEMBLE_MODELS = BACKTEST_ENSEMBLE
    bot.BINARY_CLAMP = (0.01, 0.99)  # raw samples; each config applies its own clamp when scored
    orig = bot._structure_output_fb

    async def fast_parse(text=None, output_type=None, *a, **kw):
        # Save free-tier calls: read "Probability: ZZ%" directly; LLM parser only as fallback.
        src = text if text is not None else kw.get("text_to_structure", "")
        if output_type is BinaryPrediction:
            m = re.findall(r"Probability:\s*\**\s*([0-9]+(?:\.[0-9]+)?)\s*%", src or "")
            if m:
                return BinaryPrediction(prediction_in_decimal=max(0.0, min(1.0, float(m[-1]) / 100)))
        return await orig(text, output_type, *a, **kw)

    bot._structure_output_fb = fast_parse
    return bot


async def run_samples(bot, q: BinaryQuestion, research: str) -> list[dict]:
    key = bot._qkey(q)
    bot._binary_sample_counter[key] = 0
    out = []
    for _ in range(len(bot.ENSEMBLE_MODELS)):
        try:
            rp = await bot._run_forecast_on_binary(q, research)
            model, p, reasoning = bot._binary_rationales[key][-1]
            out.append({"model": model, "p": p, "reasoning": reasoning[-3000:]})
        except Exception as e:
            logger.warning(f"sample failed: {str(e)[:200]}")
    return out


async def process(bot, post: dict, cache: Path) -> dict | None:
    f = cache / f"{post['id']}.json"
    if f.exists():
        return json.loads(f.read_text())
    q = BinaryQuestion.from_metaculus_api_json(post)
    open_dt = q.open_time
    if open_dt is None:
        return None
    bot_main.AS_OF = datetime.fromtimestamp(open_dt.timestamp(), tz=timezone.utc)
    key = bot._qkey(q)
    bot._binary_rationales[key] = []
    t0 = time.time()
    research_new = await bot.run_research(q)
    research_old = research_new.split("\n\n" + bot_main.SOURCE_EXTRACT_MARKER)[0]
    has_extract = research_old != research_new
    old = await run_samples(bot, q, research_old)
    new = await run_samples(bot, q, research_new) if has_extract else old
    critic = None
    if new:
        bot._research_by_q[key] = research_new
        bot._binary_rationales[key] = [(s["model"], s["p"], s["reasoning"]) for s in new]
        try:
            critic = await bot._critic_probability(q, [s["p"] for s in new])
        except Exception as e:
            logger.warning(f"critic failed: {str(e)[:200]}")
    rec = {
        "post_id": post["id"],
        "title": post["title"],
        "tournament": [p.get("id") for p in (post.get("projects") or {}).get("tournament", [])],
        "open_time": bot_main.AS_OF.isoformat(),
        "outcome": 1 if post["question"]["resolution"] == "yes" else 0,
        "live": live_forecast(post),
        "has_source_extract": has_extract,
        "research_new": research_new,
        "old": old,
        "new": new,
        "critic": critic,
        "seconds": round(time.time() - t0),
    }
    bot_main.AS_OF = None
    f.write_text(json.dumps(rec, indent=1))
    return rec


def clamp(p: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, p))


def configs(rec: dict) -> dict[str, float | None]:
    o = [s["p"] for s in rec["old"]]
    n = [s["p"] for s in rec["new"]]
    c = rec["critic"]
    out: dict[str, float | None] = {"live_bot_actual": rec["live"]}
    if o:
        out["A_old_median_clamp1"] = clamp(statistics.median(o), 0.01, 0.99)
        out["B_old_mean_clamp2"] = clamp(statistics.mean(o), 0.02, 0.98)
    if n:
        out["C_new_median_clamp1"] = clamp(statistics.median(n), 0.01, 0.99)
        out["D_new_mean_clamp2"] = clamp(statistics.mean(n), 0.02, 0.98)
        if c is not None:
            out["E_new_mean+critic_clamp2"] = clamp((statistics.mean(n) + c) / 2, 0.02, 0.98)
            out["F_new_median+critic_clamp2"] = clamp((statistics.median(n) + c) / 2, 0.02, 0.98)
            out["G_critic_only_clamp2"] = clamp(c, 0.02, 0.98)
            out["I_new_mean+critic_shrink50to35"] = clamp(0.5 * (statistics.mean(n) + c) / 2 + 0.5 * 0.35, 0.02, 0.98)
    if o:
        out["H_old_median_shrink50to35"] = clamp(0.5 * statistics.median(o) + 0.5 * 0.35, 0.02, 0.98)
    if rec["live"] is not None:
        out["live_shrink50to35"] = 0.5 * rec["live"] + 0.5 * 0.35
    out["base_35"] = 0.35
    out["base_50"] = 0.5
    return out


def score(records: list[dict]) -> dict:
    names = sorted({k for r in records for k in configs(r)})
    table = {}
    for name in names:
        rows = [(configs(r).get(name), r["outcome"]) for r in records]
        rows = [(p, y) for p, y in rows if p is not None]
        if not rows:
            continue
        brier = sum((p - y) ** 2 for p, y in rows) / len(rows)
        logs = sum(math.log(clamp(p if y else 1 - p, 1e-3, 1)) for p, y in rows) / len(rows)
        table[name] = {"n": len(rows), "brier": round(brier, 4), "mean_log": round(logs, 4)}
    # head-to-head on the questions every bot config answered
    common = [r for r in records if all(configs(r).get(k) is not None for k in ("A_old_median_clamp1", "E_new_mean+critic_clamp2"))]
    h2h = {}
    for name in names:
        ps = [(configs(r).get(name), r["outcome"]) for r in common]
        if all(p is not None for p, _ in ps) and ps:
            h2h[name] = round(sum((p - y) ** 2 for p, y in ps) / len(ps), 4)
    return {"all_available": table, "common_n": len(common), "brier_on_common": h2h}


async def amain(args):
    out = Path(args.out)
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    tournaments = tuple(int(t) for t in args.tournaments.split(",")) if args.tournaments else TOURNAMENTS
    skip = {int(x) for x in args.skip_ids.split(",") if x.strip()} if args.skip_ids else set()
    posts = resolved_binary_posts(args.limit, cache, tournaments, skip)
    posts = posts[args.shard :: args.nshards]
    logger.info(f"{len(posts)} resolved binary questions")
    bot = make_bot()
    deadline = time.time() + args.max_minutes * 60
    records = []
    for i, p in enumerate(posts):
        if time.time() > deadline:
            logger.warning("time budget reached; scoring what is done")
            break
        try:
            rec = await asyncio.wait_for(process(bot, p, cache), timeout=args.per_question_minutes * 60)
        except Exception as e:
            logger.error(f"question {p['id']} failed: {str(e)[:300]}")
            bot_main.AS_OF = None
            continue
        if rec:
            records.append(rec)
            logger.info(f"[{i + 1}/{len(posts)}] {p['id']} y={rec['outcome']} {configs(rec)}")
    res = score(records)
    res["n_questions"] = len(records)
    res["n_with_source_extract"] = sum(r["has_source_extract"] for r in records)
    res["per_question"] = [
        {"post_id": r["post_id"], "y": r["outcome"], **{k: (round(v, 3) if v is not None else None) for k, v in configs(r).items()}}
        for r in records
    ]
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "per_question"}, indent=1))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--out", default="backtest_out")
    ap.add_argument("--max-minutes", type=float, default=270)
    ap.add_argument("--tournaments", default="", help="comma-separated tournament ids (default MiniBench+Fall FutureEval)")
    ap.add_argument("--skip-ids", default="", help="comma-separated post ids already backtested")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--per-question-minutes", type=float, default=15)
    asyncio.run(amain(ap.parse_args()))
