"""
Full-pipeline smoke test on RESOLVED binary questions. Never posts (publish_reports_to_metaculus=False).

    uv run python tools/pipeline_smoke.py 46942 46902 46934

Runs the live bot configuration end to end (research incl. the JS-page guard, 3-model ensemble,
critic, shrink, clamp) and fails if any question raises or returns an out-of-range probability.
Groq is replaced by gemini-3.1-flash-lite so the live bot's Groq quota is untouched.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("DISABLE_AIOHTTP_TRANSPORT", "True")

import main as bot_main  # noqa: E402
from forecasting_tools import BinaryQuestion, GeneralLlm  # noqa: E402

API = "https://www.metaculus.com/api"


def post_json(pid: int) -> dict:
    r = requests.get(f"{API}/posts/{pid}/", headers={"Authorization": f"Token {os.environ['METACULUS_TOKEN']}"}, timeout=60)
    r.raise_for_status()
    return r.json()


async def amain(ids: list[int]) -> int:
    qs = []
    for pid in ids:
        d = post_json(pid)
        assert d.get("status") == "resolved" or d["question"].get("resolution") in ("yes", "no"), f"{pid} not resolved; refusing"
        qs.append(BinaryQuestion.from_metaculus_api_json(d))
    bot = bot_main.FallTemplateBot2026(
        research_reports_per_question=1,
        predictions_per_research_report=3,
        use_research_summary_to_forecast=False,
        enable_summarize_research=False,
        publish_reports_to_metaculus=False,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=False,
        extra_metadata_in_explanation=True,
        llms={
            "default": GeneralLlm(model="gemini/gemma-4-31b-it", temperature=0.3, timeout=120, allowed_tries=8),
            "summarizer": "gemini/gemini-3.1-flash-lite",
            "researcher": "free-sources/google-news+gdelt+wikipedia+markets+gemini/gemini-3.1-flash-lite",
            "parser": "gemini/gemini-3.1-flash-lite",
        },
    )
    bot.ENSEMBLE_MODELS = ("gemini/gemma-4-31b-it", "gemini/gemini-3.5-flash", "gemini/gemini-3.1-flash-lite")
    reports = await bot.forecast_questions(qs, return_exceptions=True)
    bad = 0
    for q, r in zip(qs, reports):
        if isinstance(r, BaseException):
            bad += 1
            print(f"SMOKE FAIL {q.id_of_post}: {type(r).__name__}: {str(r)[:400]}")
            continue
        p = float(r.prediction)
        js = "loads its data with JavaScript" in (bot._research_by_q.get(bot._qkey(q), "") + r.explanation)
        ok = 0.02 <= p <= 0.98
        bad += 0 if ok else 1
        print(f"SMOKE {'OK' if ok else 'FAIL'} {q.id_of_post} p={p:.3f} js_warning={js} critic={bot._critic_notes.get(bot._qkey(q))}")
    return 1 if bad else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    sys.exit(asyncio.run(amain([int(x) for x in sys.argv[1:]])))
