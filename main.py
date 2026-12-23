import os
os.environ.setdefault("DISABLE_AIOHTTP_TRANSPORT", "True")
os.environ.setdefault("LITELLM_DISABLE_AIOHTTP_TRANSPORT", "True")
import argparse
import json
import re
import asyncio
import logging
from datetime import datetime, timezone
from typing import Literal

import dotenv

# Runtime helpers (env validation, banners, dependency-warning suppression).
from bot_helpers import (
    check_environment,
    print_run_summary_banner,
    print_startup_banner,
    silence_noisy_dependencies,
)

silence_noisy_dependencies()

from forecasting_tools import (
    AskNewsSearcher,
    BinaryQuestion,
    ForecastBot,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    DateQuestion,
    DatePercentile,
    Percentile,
    ConditionalQuestion,
    ConditionalPrediction,
    PredictionTypes,
    PredictionAffirmed,
    BinaryPrediction,
    PredictedOptionList,
    ReasonedPrediction,
    SmartSearcher,
    clean_indents,
    structure_output,
)

from free_research import (
    extract_urls,
    fetch_url_text,
    format_headlines,
    gdelt,
    google_news,
    heuristic_query,
    keenable_research,
    market_anchors,
    relevant_excerpt,
    wikipedia,
)
from llm_guard import GuardedForecaster, guarded_invoke, GROQ_FALLBACKS, fit_for_model
from numeric_tools import smooth_distribution, clamp_to_allowed

dotenv.load_dotenv()
logger = logging.getLogger(__name__)

HELPER_MODEL = "gemini/gemini-3.1-flash-lite"
HELPER_FALLBACK_MODEL = "gemini/gemini-3.5-flash"

# Summarizer input cap. ~28k chars ~ 7k tokens: far inside Gemini flash-lite's free per-minute token
# limit (the binding free limit there is requests/day, which this does not change). On the Groq
# fallback fit_for_model() trims to 18k chars. Was 24k before Keenable was raised to 4 searches/4 pages.
RAW_MATERIAL_CHARS = 28000

# Per-question source log (one JSON line per researched question), so accuracy can later be compared
# with/without Keenable. The workflow uploads it as an artifact and appends it to branch research-log.
SOURCE_LOG = os.environ.get("RESEARCH_SOURCE_LOG", "research_sources.jsonl")


def _log_sources(question, info: dict) -> None:
    try:
        row = {
            "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "as_of": AS_OF.isoformat() if AS_OF else None,
            "post_id": getattr(question, "id_of_post", None),
            "question_id": getattr(question, "id_of_question", None),
            "url": getattr(question, "page_url", None),
            "type": type(question).__name__,
            "title": (getattr(question, "question_text", "") or "")[:200],
            **info,
        }
        with open(SOURCE_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    except Exception as e:  # logging must never block a forecast
        logger.warning(f"source log failed: {e}")

# Backtests set AS_OF to a resolved question's open time: prompts then say "Today is <that date>"
# and research only uses sources dated before it (see tools/backtest.py). None = live.
AS_OF: datetime | None = None


def now_utc() -> datetime:
    return AS_OF or datetime.now(timezone.utc)


SOURCE_EXTRACT_MARKER = "=== RESOLUTION SOURCE PAGE EXTRACT"


class FallTemplateBot2026(ForecastBot):
    """
    This is the template bot for the Fall 2026 FutureEval Bot Tournament.
    This is a copy of what is used by Metaculus to run the Metac Bots in our benchmark, provided as a template for new bot makers.
    This template is given as-is, and is use-at-your-own-risk.
    We have covered most test cases in forecasting-tools it may be worth double checking key components locally.
    So far our track record has been 1 mentionable bug per season (affecting forecasts for 1-2% of total questions)

    This bot is identical to SummerTemplateBot2026.

    The main entry point of this bot is `bot.forecast_on_tournament(tournament_id)` in the parent class.
    See the script at the bottom of the file for more details on how to run the bot.
    Ignoring the finer details, the general flow is:
    - Load questions from Metaculus
    - For each question
        - Execute run_research a number of times equal to research_reports_per_question
        - Execute respective run_forecast function `predictions_per_research_report * research_reports_per_question` times
        - Aggregate the predictions
        - Submit prediction (if publish_reports_to_metaculus is True)
    - Return a list of ForecastReport objects

    Alternatively, you can use the MetaculusClient to make a custom filter of questions to forecast on
    and forecast them with `bot.forecast_questions(questions)`

    Only the research and forecast functions need to be implemented in ForecastBot subclasses,
    though you may want to override other ForecastBot functions.
    In this example, you can change the prompts to be whatever you want since,
    structure_output uses an LLM to intelligently reformat the output into the needed structure.

    By default (i.e. 'tournament' mode), when you run this script, it will forecast on any open questions in the
    primary bot tournament and MiniBench. If you want to forecast on only one or the other, you can remove one
    of them from the 'tournament' mode code at the bottom of the file.

    You can experiment with what models work best with your bot by using the `llms` parameter when initializing the bot.
    You can initialize the bot with any number of models. For example,
    ```python
    my_bot = MyBot(
        ...
        llms={  # choose your model names or GeneralLlm llms here, otherwise defaults will be chosen for you
            "default": GeneralLlm(
                model="openrouter/openai/gpt-4o", # "anthropic/claude-sonnet-4-20250514", etc (see docs for litellm)
                temperature=0.3,
                timeout=40,
                allowed_tries=8,
            ),
            "summarizer": "openai/gpt-4o-mini",
            "researcher": "asknews/news-summaries",
            "parser": "openai/gpt-4o-mini",
        },
    )
    ```

    Then you can access the model in custom functions like this:
    ```python
    research_strategy = self.get_llm("researcher", "model_name")
    if research_strategy == "asknews/news-summaries":
        ...
    # OR
    summarizer = await self.get_llm("summarizer", "llm").invoke(prompt)
    # OR
    reasoning = await self._forecast_invoke(prompt)
    ```

    If you end up having trouble with rate limits and want to try a more sophisticated rate limiter try:
    ```python
    from forecasting_tools import RefreshingBucketRateLimiter
    rate_limiter = RefreshingBucketRateLimiter(
        capacity=2,
        refresh_rate=1,
    ) # Allows 1 request per second on average with a burst of 2 requests initially. Set this as a class variable
    await self.rate_limiter.wait_till_able_to_acquire_resources(1) # 1 because it's consuming 1 request (use more if you are adding a token limit)
    ```
    Additionally OpenRouter has large rate limits immediately on account creation
    """

    _max_concurrent_questions = (
        1  # Set this to whatever works for your search-provider/ai-model rate limits
    )
    _concurrency_limiter = asyncio.Semaphore(_max_concurrent_questions)
    _structure_output_validation_samples = 2

    ##################################### RESEARCH #####################################

    _forecaster = GuardedForecaster()

    async def _forecast_invoke(self, prompt: str) -> str:
        """Gemma with throttle/retry; falls back to flash-lite / 3.5-flash."""
        return await self._forecaster.invoke(prompt)

    # Diverse ensemble for binary questions (idea from Summer 2026 FutureEval top bots: several
    # different models forecast independently, median is submitted). Same number of calls as before
    # (3 per question), just spread over 3 different models instead of 3 Gemma samples.
    ENSEMBLE_MODELS = (
        "gemini/gemma-4-31b-it",
        "gemini/gemini-3.5-flash",
        "groq/openai/gpt-oss-120b",
    )
    _binary_sample_counter: dict = {}

    # Binary post-processing (Dec 2026, chosen by tools/backtest.py on resolved MiniBench/FutureEval
    # questions): a critic model reviews the ensemble and gives its own probability; the final is a
    # simple mean of the ensemble mean and the critic, clamped to 2-98%.
    BINARY_CLAMP = (0.02, 0.98)
    BINARY_SHRINK = 0.5  # weight on BINARY_PRIOR; 0 disables
    BINARY_PRIOR = 0.35
    binary_aggregate: str = "median"  # "mean" or "median" of the ensemble samples
    use_critic: bool = False
    CRITIC_MODEL = "gemini/gemini-3.5-flash"
    _research_by_q: dict = {}
    _binary_rationales: dict = {}
    _critic_notes: dict = {}

    @staticmethod
    def _qkey(question) -> str:
        return str(getattr(question, "id_of_post", None) or question.page_url)

    async def run_research(self, question: MetaculusQuestion) -> str:
        async with self._concurrency_limiter:
            try:
                research = await asyncio.wait_for(self._free_research(question), timeout=420)
            except Exception as e:
                logger.warning(f"Research pipeline failed for {question.page_url}: {e}")
                research = (
                    f"Research brief unavailable (research tools failed on "
                    f"{now_utc().strftime('%Y-%m-%d')}). Rely on the question text."
                )
            logger.info(f"Found Research for URL {question.page_url}:\n{research}")
            self._research_by_q[self._qkey(question)] = research
            return research

    async def _helper_invoke(self, prompt: str) -> str:
        try:
            return await guarded_invoke(HELPER_MODEL, prompt, attempts=3)
        except Exception as e:
            logger.warning(f"Helper model failed ({e}); trying {HELPER_FALLBACK_MODEL}")
        try:
            return await guarded_invoke(HELPER_FALLBACK_MODEL, prompt, attempts=2)
        except Exception as e:
            logger.warning(f"Helper fallback failed ({e}); trying Groq")
        last: Exception | None = None
        for gm in GROQ_FALLBACKS:
            try:
                return await guarded_invoke(gm, prompt, attempts=2)
            except Exception as e:
                last = e
        assert last is not None
        raise last

    async def _structure_output_fb(self, text=None, output_type=None, model=None, text_to_structure=None, reask=None, reask_prompt="", **kw):
        """Parse; if every parser finds no final answer and `reask` is given, ask the forecaster once
        to state just its final answer, then parse that."""
        if text is None:
            text = text_to_structure
        try:
            return await self._structure_output_fb_once(text, output_type, model, **kw)
        except Exception as e:
            if reask is None or "No JSON" not in str(e):
                raise
            logger.warning(f"No final answer found in reasoning; re-asking forecaster once")
            i = reask_prompt.find("The last thing you write")
            fmt = reask_prompt[i:] if i >= 0 else ""
            tail = await reask(
                "Below is your earlier forecast reasoning. It did not end with a final answer in the required format. "
                "Do not redo the analysis. Write ONLY the final answer.\n" + fmt + "\n\nYour earlier reasoning:\n"
                + text[-6000:]
            )
            if AS_OF is None:
                # Live: the parser refuses text that treats the question as already decided (template guard
                # against leaked outcomes). On an open question, strong current evidence is not a leak, and a
                # refusal means a missed question. So parse the forecaster's own final answer on its own.
                # Backtests keep the guard (there a "decided" conclusion can come from a leak).
                try:
                    return await self._structure_output_fb_once("FINAL ANSWER:\n" + tail, output_type, model, **kw)
                except Exception as e2:
                    logger.warning(f"Parsing final answer alone failed ({str(e2)[:120]}); trying with reasoning")
            return await self._structure_output_fb_once(text + "\n\nFINAL ANSWER:\n" + tail, output_type, model, **kw)

    async def _structure_output_fb_once(self, text, output_type, model, **kw):
        """Parser on Gemini flash-lite; when it is rate-limited/down, parse with Groq instead."""
        try:
            return await structure_output(text, output_type, model=model, **kw)
        except Exception as e:
            logger.warning(f"Parser {getattr(model, 'model', model)} failed ({str(e)[:160]}); trying Groq")
        last: Exception | None = None
        for gm in GROQ_FALLBACKS:
            try:
                return await structure_output(
                    fit_for_model(gm, text), output_type,
                    model=GeneralLlm(model=gm, temperature=0, timeout=90, allowed_tries=2), **kw,
                )
            except Exception as e:
                last = e
                logger.warning(f"Groq parser {gm} failed ({str(e)[:160]})")
        assert last is not None
        raise last

    async def _write_queries(self, question: MetaculusQuestion) -> dict:
        today = now_utc().strftime("%Y-%m-%d")
        prompt = clean_indents(
            f"""
            Today is {today}. Write web search queries to research this forecasting question.
            Return ONLY a JSON object with keys:
            "news_queries": 3 short Google News queries (3-7 words each): one for the main subject's latest status,
               one per key resolution condition, one for a base rate / historical comparison;
            "wiki_query": 1-4 words naming the best Wikipedia article;
            "market_query": 2-4 keywords to find the same event on prediction markets (Polymarket/Kalshi/Manifold);
            "source_query": 1 web search query (4-10 words) that finds the official/primary source or latest data
               the question resolves on (name the agency, dataset, index or official page if the criteria name one).

            Question: {question.question_text}
            Resolution criteria: {(question.resolution_criteria or '')[:1500]}
            """
        )
        try:
            raw = await self._helper_invoke(prompt)
            m = re.search(r"\{.*\}", raw, re.S)
            data = json.loads(m.group(0)) if m else {}
        except Exception as e:
            logger.warning(f"Query writer failed: {e}")
            data = {}
        base = heuristic_query(question.question_text)
        nq = [q for q in data.get("news_queries", []) if isinstance(q, str) and q.strip()][:3] or [base]
        return {
            "news_queries": nq,
            "wiki_query": data.get("wiki_query") or base,
            "market_query": data.get("market_query") or heuristic_query(question.question_text, 5),
            "source_query": (data.get("source_query") if isinstance(data.get("source_query"), str) else "")
            or (heuristic_query(question.question_text, 6) + " official data"),
        }

    async def _free_research(self, question: MetaculusQuestion) -> str:
        today = now_utc().strftime("%Y-%m-%d")
        q = await self._write_queries(question)
        urls = extract_urls(
            question.resolution_criteria or "", question.fine_print or "", question.background_info or ""
        )[:3]
        as_of = AS_OF
        tasks = [
            google_news(nq, 8, days=(30 if i == 0 else None), as_of=as_of) for i, nq in enumerate(q["news_queries"])
        ]
        tasks.append(gdelt(q["news_queries"][0], 8, as_of=as_of))
        tasks.append(wikipedia(q["wiki_query"], as_of=as_of))
        tasks.extend(fetch_url_text(u, 30000, as_of=as_of) for u in urls)
        # Keenable web search (up to 4 searches + 4 page reads; empty on error/429). Kept second-to-last.
        kmeta: dict = {}
        tasks.append(keenable_research(
            [q["source_query"]] + q["news_queries"][:3], question.question_text, question.resolution_criteria or "",
            urls, as_of=as_of, meta=kmeta,
        ))
        if as_of is None:
            tasks.append(market_anchors(q["market_query"], question.question_text))
        else:  # live markets would leak the outcome of a resolved question
            tasks.append(asyncio.sleep(0, result="Prediction markets: not used in backtest."))
        results = await asyncio.gather(*tasks, return_exceptions=True)
        results = [r if not isinstance(r, BaseException) else "" for r in results]
        n_news = len(q["news_queries"]) + 1
        headlines = [it for r in results[:n_news] if isinstance(r, list) for it in r]
        wiki = results[n_news] or ""
        full_pages = [r for r in results[n_news + 1 : n_news + 1 + len(urls)] if r]
        pages = [p[:3500] for p in full_pages]
        markets = results[-1] or "Prediction markets: lookup failed."
        web = results[-2] if isinstance(results[-2], str) else ""
        headline_text = format_headlines(headlines, 16)
        raw = (
            f"NEWS HEADLINES (newest first):\n{headline_text or 'none found'}\n\n"
            f"{wiki}\n\n" + (f"{web}\n\n" if web else "") + "\n\n".join(pages)
        )[:RAW_MATERIAL_CHARS]
        summary_prompt = clean_indents(
            f"""
            Today is {today}. You are a research assistant for a forecaster. Using ONLY the material below
            (dated news headlines, a Wikipedia extract, web search results, and pages named in the resolution criteria),
            write a research brief of at most 300 words for the question.
            - Lead with the most recent relevant facts, each with its date (YYYY-MM-DD) and source name.
            - State the current status relative to the resolution criteria and any scheduled dates/deadlines.
            - Mention the latest data value if a data series is involved.
            - Note base rates or history only if the material supports them.
            - Say clearly if the material is thin or not directly relevant. Do not invent facts. Do not forecast.
            - A page marked 'WARNING: ... JavaScript' may show blank tables or zero counts that are not real; never report those as data.

            Question: {question.question_text}
            Resolution criteria: {(question.resolution_criteria or '')[:1200]}

            MATERIAL:
            {raw}
            """
        )
        try:
            summary = await self._helper_invoke(summary_prompt)
        except Exception as e:
            logger.warning(f"Summarizer failed, using raw headlines: {e}")
            summary = "Recent headlines:\n" + (headline_text[:2500] or "none found")
        _log_sources(question, {
            "google_news": sum(len(r) for r in results[: n_news - 1] if isinstance(r, list)),
            "gdelt": len(results[n_news - 1]) if isinstance(results[n_news - 1], list) else 0,
            "headlines_used": min(16, len(headlines)),
            "wikipedia": bool(wiki),
            "resolution_pages": len(full_pages),
            "resolution_urls": urls,
            "markets": bool(results[-1]) and "failed" not in str(results[-1])[:200] and as_of is None,
            "keenable": {**kmeta, "in_brief": bool(web), "chars": len(web)},
            "raw_chars": len(raw),
            "raw_truncated": len(raw) >= RAW_MATERIAL_CHARS,
        })
        fred = "\n".join(p for p in pages if p.startswith("FRED "))
        parts = [f"Research brief compiled {today} (UTC) from Google News, GDELT, Wikipedia, " + ("Keenable web search, " if web else "") + "and resolution-source pages:", summary.strip()]
        if fred:
            parts.append(fred)
        parts.append(markets)
        # The forecaster also reads the resolution source itself (lines most related to the question),
        # not only the summarizer's paraphrase of it.
        extracts = [
            relevant_excerpt(p, question.question_text + " " + (question.resolution_criteria or "")[:600], 1500)
            for p in full_pages
            if not p.startswith("FRED ")
        ]
        extracts = [e for e in extracts if e]
        if extracts:
            parts.append(
                f"{SOURCE_EXTRACT_MARKER} (raw text from page(s) named in the resolution criteria; "
                "check the date shown; may be outdated or partial) ===\n" + "\n\n".join(extracts)[:3500]
            )
        return "\n\n".join(parts)

    @staticmethod
    def _get_research_prompt(
        question: MetaculusQuestion, researcher: str | GeneralLlm
    ) -> str:
        if GeneralLlm.to_model_name(researcher) == "asknews/news-summaries":
            return question.question_text

        prompt = clean_indents(
            f"""
            You are an assistant to a superforecaster.
            The superforecaster will give you a question they intend to forecast on.
            To be a great assistant, you generate a concise but detailed rundown of the most relevant news, including if the question would resolve Yes or No based on current information.
            You do not produce forecasts yourself.

            Question:
            {question.question_text}

            This question's outcome will be determined by the specific criteria below:
            {question.resolution_criteria}

            {question.fine_print}
            """
        )
        return prompt

    ##################################### COMMENT #####################################

    def _create_unified_explanation(
        self,
        question,
        research_prediction_collections,
        aggregated_prediction,
        final_cost,
        time_spent_in_minutes,
    ) -> str:
        """Compact private comment: final forecast, the dated brief, short rationale tails."""
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        report_type = DataOrganizer.get_report_type_for_question_type(type(question))

        def clean(t: str) -> str:
            return re.sub(r"(?m)^#+\s*", "", t or "").strip()

        forecasts, research, rationales = [], [], []
        for collection in research_prediction_collections:
            research.append(clean(collection.research_report)[:3500])
            for j, f in enumerate(collection.predictions):
                forecasts.append(
                    f"*Forecaster {j + 1}*: {report_type.make_readable_prediction(f.prediction_value)}"
                )
                tail = clean(f.reasoning)
                if len(tail) > 900:
                    tail = "..." + tail[-900:]
                rationales.append(f"## Forecaster {j + 1}\n{tail}")
        forecasts_text = "\n".join(forecasts)
        research_text = "\n\n".join(research)
        rationales_text = "\n\n".join(rationales)
        return (
            f"# SUMMARY\n*Question*: {question.question_text}\n"
            f"*Final Prediction*: {report_type.make_readable_prediction(aggregated_prediction)}\n"
            f"*Bot*: {self.__class__.__name__}, forecaster {self._forecaster.last_model_used}, "
            f"{round(time_spent_in_minutes, 1)} min\n\n{forecasts_text}\n"
            + (f"*Critic review*: {self._critic_notes[self._qkey(question)]}\n" if self._qkey(question) in self._critic_notes else "")
            + "\n"
            f"# RESEARCH\n{research_text}\n\n"
            f"# FORECASTS\n{rationales_text}\n"
        )

    ##################################### BINARY QUESTIONS #####################################

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Question background:
            {question.background_info}


            This question's outcome will be determined by the specific criteria below. These criteria have not yet been satisfied:
            {question.resolution_criteria}

            {question.fine_print}


            Your research assistant says:
            {research}

            Today is {now_utc().strftime("%Y-%m-%d")}.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) A brief description of a scenario that results in a No outcome.
            (d) A brief description of a scenario that results in a Yes outcome.

            You write your rationale remembering that good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time.
            {self._get_conditional_disclaimer_if_necessary(question)}

            The last thing you write is your final answer as: "Probability: ZZ%", 0-100
            """
        )

        return await self._binary_prompt_to_forecast(question, prompt)

    async def _binary_prompt_to_forecast(
        self,
        question: BinaryQuestion,
        prompt: str,
    ) -> ReasonedPrediction[float]:
        n = self._binary_sample_counter.get(getattr(question, "id_of_post", None) or question.page_url, 0)
        self._binary_sample_counter[getattr(question, "id_of_post", None) or question.page_url] = n + 1
        ens_model = self.ENSEMBLE_MODELS[n % len(self.ENSEMBLE_MODELS)]
        reasoning = await self._forecaster.invoke_specific(ens_model, prompt)
        logger.info(f"Reasoning for URL {question.page_url} (sample {n}, model {ens_model}): {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a probability forecast for a binary question.
            {self._create_resolved_question_parsing_message()}
            """
        )
        binary_prediction: BinaryPrediction = await self._structure_output_fb(
            reasoning,
            BinaryPrediction,
            model=self.get_llm("parser", "llm"),
            reask=lambda q: self._forecaster.invoke_specific(ens_model, q),
            reask_prompt=prompt,
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=parsing_instructions,
        )
        lo, hi = self.BINARY_CLAMP
        decimal_pred = max(lo, min(hi, binary_prediction.prediction_in_decimal))
        self._binary_rationales.setdefault(self._qkey(question), []).append((ens_model, decimal_pred, reasoning))

        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {decimal_pred}."
        )
        return ReasonedPrediction(prediction_value=decimal_pred, reasoning=reasoning)

    async def _aggregate_predictions(self, predictions, question):
        if not isinstance(question, BinaryQuestion) or not predictions:
            return await super()._aggregate_predictions(predictions, question)
        vals = [float(p) for p in predictions]
        if self.binary_aggregate == "median":
            import statistics
            ens = float(statistics.median(vals))
        else:
            ens = sum(vals) / len(vals)
        final = ens
        if self.use_critic:
            try:
                crit = await self._critic_probability(question, vals)
                if crit is not None:
                    final = (ens + crit) / 2
                    self._critic_notes[self._qkey(question)] = f"ensemble {ens:.1%}, critic {crit:.1%}"
            except Exception as e:
                logger.warning(f"Critic failed for {question.page_url} ({str(e)[:160]}); using ensemble only")
        # Shrink toward a base rate (Dec 2026 diagnosis): on 33 resolved live binaries the bot showed no
        # discrimination (AUC ~0.32) while YES resolved ~30%; p' = (1-w)*p + w*prior cut Brier
        # 0.325 -> 0.257 live and 0.217 -> 0.200 on the 17-question backtest.
        if self.BINARY_SHRINK > 0:
            final = (1 - self.BINARY_SHRINK) * final + self.BINARY_SHRINK * self.BINARY_PRIOR
        lo, hi = self.BINARY_CLAMP
        final = max(lo, min(hi, final))
        logger.info(f"Binary aggregate for {question.page_url}: samples {vals} -> {final:.3f}")
        return final

    def _critic_prompt(self, question: BinaryQuestion, vals: list[float]) -> str:
        key = self._qkey(question)
        research = self._research_by_q.get(key, "(research unavailable)")
        rats = self._binary_rationales.get(key, [])[-len(vals):]
        views = "\n\n".join(
            f"--- Forecaster {i + 1}: {p:.0%} ---\n..." + " ".join(r.split())[-1500:]
            for i, (_, p, r) in enumerate(rats)
        ) or "\n".join(f"Forecaster {i + 1}: {p:.0%}" for i, p in enumerate(vals))
        return clean_indents(
            f"""
            You are a skeptical senior forecaster reviewing a team's forecasts before submission.
            Today is {now_utc().strftime("%Y-%m-%d")}.

            Question: {question.question_text}

            Resolution criteria (read them literally):
            {(question.resolution_criteria or '')[:2500]}

            {(question.fine_print or '')[:1200]}

            Research brief:
            {research[:7000]}

            The team's forecasts and the end of their reasoning:
            {views}

            Review them. Check in particular:
            1. Does the reasoning match the exact resolution criteria, source, threshold and deadline?
            2. How much time is left? Short windows favour the status quo; things that have not happened
               yet usually do not happen in the next days or weeks unless something is already scheduled.
            3. Is any claim not supported by the research (invented facts, stale information)?
            4. Base rate for this kind of event, and whether the team is overconfident in either direction.
            Then give your own independent probability. Keep it brief (under 250 words).
            The last thing you write is: "Probability: ZZ%", 0-100
            """
        )

    async def _critic_probability(self, question: BinaryQuestion, vals: list[float]) -> float | None:
        prompt = self._critic_prompt(question, vals)
        text = await self._forecaster.invoke_specific(self.CRITIC_MODEL, prompt)
        m = re.findall(r"Probability:\s*\**\s*([0-9]+(?:\.[0-9]+)?)\s*%", text)
        if not m:
            logger.warning(f"Critic gave no parsable probability for {question.page_url}")
            return None
        p = float(m[-1]) / 100
        logger.info(f"Critic for {question.page_url}: {p:.3f} (ensemble samples {vals})\n{text[-1200:]}")
        return max(0.0, min(1.0, p))

    ##################################### MULTIPLE CHOICE QUESTIONS #####################################

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            The options are: {question.options}


            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}


            Your research assistant says:
            {research}

            Today is {now_utc().strftime("%Y-%m-%d")}.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) A description of a scenario that results in an unexpected outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You write your rationale remembering that (1) good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time, and (2) good forecasters leave some moderate probability on most options to account for unexpected outcomes.

            The last thing you write is your final probabilities for the N options in this order {question.options} as:
            Option_A: Probability_A
            Option_B: Probability_B
            ...
            Option_N: Probability_N
            """
        )
        return await self._multiple_choice_prompt_to_forecast(question, prompt)

    async def _multiple_choice_prompt_to_forecast(
        self,
        question: MultipleChoiceQuestion,
        prompt: str,
    ) -> ReasonedPrediction[PredictedOptionList]:
        parsing_instructions = clean_indents(
            f"""
            Make sure that all option names are one of the following:
            {question.options}

            The text you are parsing may prepend these options with some variation of "Option" which you should remove if not part of the option names I just gave you.
            Additionally, you may sometimes need to parse a 0% probability. Please do not skip options with 0% but rather make it an entry in your final list with 0% probability.
            {self._create_resolved_question_parsing_message()}
            """
        )
        reasoning = await self._forecast_invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        predicted_option_list: PredictedOptionList = await self._structure_output_fb(
            text_to_structure=reasoning,
            output_type=PredictedOptionList,
            model=self.get_llm("parser", "llm"),
            reask=self._forecast_invoke,
            reask_prompt=prompt,
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=parsing_instructions,
        )

        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {predicted_option_list}."
        )
        return ReasonedPrediction(
            prediction_value=predicted_option_list, reasoning=reasoning
        )

    ##################################### NUMERIC QUESTIONS #####################################

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Units for answer: {question.unit_of_measure if question.unit_of_measure else "Not stated (please infer this)"}

            Your research assistant says:
            {research}

            Today is {now_utc().strftime("%Y-%m-%d")}.

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - Please notice the units requested and give your answer in these units (e.g. whether you represent a number as 1,000,000 or 1 million).
            - Never use scientific notation.
            - Always start with a smaller number (more negative if negative) and then increase from there. The value for percentile 10 should always be less than the value for percentile 20, and so on.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) The expectations of experts and markets.
            (e) A brief description of an unexpected scenario that results in a low outcome.
            (f) A brief description of an unexpected scenario that results in a high outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You remind yourself that good forecasters are humble and set wide 90/10 confidence intervals to account for unknown unknowns,
            and that the 1st and 99th percentiles should cover surprises (data revisions, shocks, definition changes).
            If a bound is described as "likely not higher/lower" (an open bound), you may put tail percentiles beyond it when you believe mass is there.
            Double-check the units: your numbers must be in "{question.unit_of_measure if question.unit_of_measure else 'the units implied by the question'}" and on the same scale as the range given above.

            The last thing you write is your final answer as:
            "
            Percentile 1: XX (lowest number value)
            Percentile 5: XX
            Percentile 10: XX
            Percentile 20: XX
            Percentile 30: XX
            Percentile 40: XX
            Percentile 50: XX
            Percentile 60: XX
            Percentile 70: XX
            Percentile 80: XX
            Percentile 90: XX
            Percentile 95: XX
            Percentile 99: XX (highest number value)
            "
            """
        )
        return await self._numeric_prompt_to_forecast(question, prompt)

    async def _numeric_prompt_to_forecast(
        self,
        question: NumericQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = await self._forecast_invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a numeric question.
            - This text is trying to answer the numeric question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - When parsing the text, please make sure to give the values (the ones assigned to percentiles) in terms of the correct units.
            - The units for the forecast are: {question.unit_of_measure}
            - Your work will be shown publicly with these units stated verbatim after the numbers your parse.
            - As an example, someone else guessed that the answer will be between {question.lower_bound} {question.unit_of_measure} and {question.upper_bound} {question.unit_of_measure}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - If the answer doesn't give the answer in the correct units, you should parse it in the right units. For instance if the answer gives numbers as $500,000,000 and units are "B $" then you should parse the answer as 0.5 (since $500,000,000 is $0.5 billion).
            - Parse every percentile in the final answer (typically 1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 99), expressed as decimals (e.g. 0.01, 0.05, ..., 0.99).
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            - Turn any values that are in scientific notation into regular numbers.
            """
        )
        percentile_list: list[Percentile] = await self._structure_output_fb(
            reasoning,
            list[Percentile],
            model=self.get_llm("parser", "llm"),
            reask=self._forecast_invoke,
            reask_prompt=prompt,
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )
        try:
            prediction = smooth_distribution(percentile_list, question)
        except Exception as e:
            logger.warning(f"Smoothing failed ({e}); using template CDF for {question.page_url}")
            prediction = NumericDistribution.from_question(clamp_to_allowed(percentile_list, question), question)
        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    ##################################### DATE QUESTIONS #####################################

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Your research assistant says:
            {research}

            Today is {now_utc().strftime("%Y-%m-%d")}.

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - This is a date question, and as such, the answer must be expressed in terms of dates.
            - The dates must be written in the format of YYYY-MM-DD. If hours matter, please append the date with the hour in UTC and military time: YYYY-MM-DDTHH:MM:SSZ. No other formatting is allowed.
            - Always start with a lower date chronologically and then increase from there.
            - Do NOT forget this. The dates must be written in chronological order starting at the earliest time at percentile 10 and increasing from there.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) The expectations of experts and markets.
            (e) A brief description of an unexpected scenario that results in a low outcome.
            (f) A brief description of an unexpected scenario that results in a high outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You remind yourself that good forecasters are humble and set wide 90/10 confidence intervals to account for unknown unknowns.

            The last thing you write is your final answer as:
            "
            Percentile 10: YYYY-MM-DD (oldest date)
            Percentile 20: YYYY-MM-DD
            Percentile 40: YYYY-MM-DD
            Percentile 60: YYYY-MM-DD
            Percentile 80: YYYY-MM-DD
            Percentile 90: YYYY-MM-DD (newest date)
            "
            """
        )
        forecast = await self._date_prompt_to_forecast(question, prompt)
        return forecast

    async def _date_prompt_to_forecast(
        self,
        question: DateQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = await self._forecast_invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a date question.
            - This text is trying to answer the question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - As an example, someone else guessed that the answer will be between {question.lower_bound} and {question.upper_bound}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - The output is given as dates/times please format it into a valid datetime parsable string. Assume midnight UTC if no hour is given.
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            """
        )
        date_percentile_list: list[DatePercentile] = await self._structure_output_fb(
            reasoning,
            list[DatePercentile],
            model=self.get_llm("parser", "llm"),
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )

        percentile_list = [
            Percentile(
                percentile=percentile.percentile,
                value=percentile.value.timestamp(),
            )
            for percentile in date_percentile_list
        ]
        prediction = NumericDistribution.from_question(percentile_list, question)
        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    def _create_resolved_question_parsing_message(self) -> str:
        return "- If the text concludes that the question has already resolved *in the past* (i.e. it treats the question as decided rather than something to forecast), please DO NOT return a parsed output, even if a final forecast is also given. Instead indicate that the answer is not explicitly given in the text.\n"

    def _create_single_distribution_parsing_message(
        self, question: NumericQuestion | DateQuestion
    ) -> str:
        message = (
            "- The text may contain multiple percentile distributions (e.g. forecasts for several related questions/entities, or intermediate drafts before a final answer). You must return exactly ONE distribution: the single final distribution that answers the question stated above.\n"
            "- Never merge or concatenate percentile lists that refer to different entities, options, or scenarios. Each percentile should appear at most once in your output.\n"
            "- If there are multiple final distributions and you cannot tell which one answers the question stated above, do not guess or combine them. Instead indicate that the answer is not explicitly given in the text."
        )
        if question.group_question_option is not None:
            message += (
                f'\n- This question is specifically about "{question.group_question_option}" (one subquestion within a group of related questions). '
                f'If the text gives distributions for multiple subjects, return only the distribution for "{question.group_question_option}".'
            )
        return message

    def _create_upper_and_lower_bound_messages(
        self, question: NumericQuestion | DateQuestion
    ) -> tuple[str, str]:
        if isinstance(question, NumericQuestion):
            if question.nominal_upper_bound is not None:
                upper_bound_number = question.nominal_upper_bound
            else:
                upper_bound_number = question.upper_bound
            if question.nominal_lower_bound is not None:
                lower_bound_number = question.nominal_lower_bound
            else:
                lower_bound_number = question.lower_bound
            unit_of_measure = question.unit_of_measure
        elif isinstance(question, DateQuestion):
            upper_bound_number = question.upper_bound.date().isoformat()
            lower_bound_number = question.lower_bound.date().isoformat()
            unit_of_measure = ""
        else:
            raise ValueError()

        if question.open_upper_bound:
            upper_bound_message = f"The question creator thinks the number is likely not higher than {upper_bound_number} {unit_of_measure}."
        else:
            upper_bound_message = f"The outcome can not be higher than {upper_bound_number} {unit_of_measure}."

        if question.open_lower_bound:
            lower_bound_message = f"The question creator thinks the number is likely not lower than {lower_bound_number} {unit_of_measure}."
        else:
            lower_bound_message = f"The outcome can not be lower than {lower_bound_number} {unit_of_measure}."
        return upper_bound_message, lower_bound_message

    ##################################### CONDITIONAL QUESTIONS #####################################

    async def _run_forecast_on_conditional(
        self, question: ConditionalQuestion, research: str
    ) -> ReasonedPrediction[ConditionalPrediction]:
        parent_info, full_research = await self._get_question_prediction_info(
            question.parent, research, "parent"
        )
        child_info, full_research = await self._get_question_prediction_info(
            question.child, research, "child"
        )
        yes_info, full_research = await self._get_question_prediction_info(
            question.question_yes, full_research, "yes"
        )
        no_info, full_research = await self._get_question_prediction_info(
            question.question_no, full_research, "no"
        )
        full_reasoning = clean_indents(
            f"""
            ## Parent Question Reasoning
            {parent_info.reasoning}
            ## Child Question Reasoning
            {child_info.reasoning}
            ## Yes Question Reasoning
            {yes_info.reasoning}
            ## No Question Reasoning
            {no_info.reasoning}
        """
        )
        full_prediction = ConditionalPrediction(
            parent=parent_info.prediction_value,  # type: ignore
            child=child_info.prediction_value,  # type: ignore
            prediction_yes=yes_info.prediction_value,  # type: ignore
            prediction_no=no_info.prediction_value,  # type: ignore
        )
        return ReasonedPrediction(
            reasoning=full_reasoning, prediction_value=full_prediction
        )

    async def _get_question_prediction_info(
        self, question: MetaculusQuestion, research: str, question_type: str
    ) -> tuple[ReasonedPrediction[PredictionTypes | PredictionAffirmed], str]:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        previous_forecasts = question.previous_forecasts
        if (
            question_type in ["parent", "child"]
            and previous_forecasts
            and question_type not in self.force_reforecast_in_conditional
        ):
            # TODO: add option to not affirm current parent/child forecasts, create new forecast
            previous_forecast = previous_forecasts[-1]
            current_utc_time = datetime.now(timezone.utc)
            if (
                previous_forecast.timestamp_end is None
                or previous_forecast.timestamp_end > current_utc_time
            ):
                pretty_value = DataOrganizer.get_readable_prediction(previous_forecast)  # type: ignore
                prediction = ReasonedPrediction(
                    prediction_value=PredictionAffirmed(),
                    reasoning=f"Already existing forecast reaffirmed at {pretty_value}.",
                )
                return (prediction, research)  # type: ignore
        info = await self._make_prediction(question, research)
        full_research = self._add_reasoning_to_research(research, info, question_type)
        return info, full_research  # type: ignore

    def _add_reasoning_to_research(
        self,
        research: str,
        reasoning: ReasonedPrediction[PredictionTypes],
        question_type: str,
    ) -> str:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        question_type = question_type.title()
        return clean_indents(
            f"""
            {research}
            ---
            ## {question_type} Question Information
            You have previously forecasted the {question_type} Question to the value: {DataOrganizer.get_readable_prediction(reasoning.prediction_value)}
            This is relevant information for your current forecast, but it is NOT your current forecast, but previous forecasting information that is relevant to your current forecast.
            The reasoning for the {question_type} Question was as such:
            ```
            {reasoning.reasoning}
            ```
            This is absolutely essential: do NOT use this reasoning to re-forecast the {question_type} question.
            """
        )

    def _get_conditional_disclaimer_if_necessary(
        self, question: MetaculusQuestion
    ) -> str:
        if question.conditional_type not in ["yes", "no"]:
            return ""
        return clean_indents(
            """
            As you are given a conditional question with a parent and child, you are to only forecast the **CHILD** question, given the parent question's resolution.
            You never re-forecast the parent question under any circumstances, but you use probabilistic reasoning, strongly considering the parent question's resolution, to forecast the child question.
            """
        )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    parser = argparse.ArgumentParser(description="Run the template forecasting bot")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["tournament", "metaculus_cup", "test_questions"],
        default="tournament",
        help="What to forecast on (default: tournament)",
    )
    parser.add_argument(
        "--loop-minutes",
        type=float,
        default=0,
        help="Keep checking for new questions for this many minutes (tournament mode)",
    )
    parser.add_argument(
        "--check-interval-minutes",
        type=float,
        default=6,
        help="Minutes between checks when --loop-minutes > 0",
    )
    args = parser.parse_args()
    run_mode: Literal["tournament", "metaculus_cup", "test_questions"] = args.mode

    check_environment(strict=True)
    publish_to_metaculus = True
    print_startup_banner(run_mode, will_publish=publish_to_metaculus)

    # Configure the bot. The `llms=` block below is commented out to use
    # whichever default models forecasting-tools picks based on your env vars;
    # uncomment and edit to pin specific models.
    template_bot = FallTemplateBot2026(
        research_reports_per_question=1,
        predictions_per_research_report=3,
        use_research_summary_to_forecast=False,
        enable_summarize_research=False,
        publish_reports_to_metaculus=publish_to_metaculus,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=True,
        extra_metadata_in_explanation=True,
        llms={
            "default": GeneralLlm(
                model="gemini/gemma-4-31b-it",
                temperature=0.3,
                timeout=120,
                allowed_tries=8,
            ),
            "summarizer": "gemini/gemini-3.1-flash-lite",
            "researcher": "free-sources/google-news+gdelt+wikipedia+markets+gemini/gemini-3.1-flash-lite",
            "parser": "gemini/gemini-3.1-flash-lite",
        },
    )

    # Per-mode tournament URL shown in the summary banner footer. These
    # piggyback on the forecasting_tools SDK constants and need updating
    # whenever those rotate seasons.
    TOURNAMENT_URLS = {
        "tournament": "https://www.metaculus.com/tournament/fall-futureeval-2026/",
        "metaculus_cup": "https://www.metaculus.com/tournament/metaculus-cup-fall-2026/",
        "test_questions": "https://www.metaculus.com/tournament/bot-testing-area/",
    }

    # Dispatch on mode. Each branch produces a list of ForecastReport (or
    # exceptions, since return_exceptions=True) which then flows into the
    # summary printers below.
    client = MetaculusClient()
    if run_mode == "tournament":
        import time as _time

        tournament_ids = [client.CURRENT_AI_COMPETITION_ID, client.CURRENT_MINIBENCH_ID]
        failures: dict[str, int] = {}
        MAX_ATTEMPTS_PER_RUN = 2

        async def _one_pass() -> list:
            reports: list = []
            for tid in tournament_ids:
                try:
                    questions = client.get_all_open_questions_from_tournament(tid)
                except Exception as e:
                    logger.error(f"Could not list questions for {tid}: {e}")
                    continue
                todo = [
                    q
                    for q in questions
                    if not q.already_forecasted
                    and failures.get(str(q.id_of_question or q.page_url), 0) < MAX_ATTEMPTS_PER_RUN
                ]
                logger.info(f"Tournament {tid}: {len(questions)} open, {len(todo)} to forecast")
                if not todo:
                    continue
                results = await template_bot.forecast_questions(todo, return_exceptions=True)
                for q, r in zip(todo, results):
                    if isinstance(r, BaseException):
                        key = str(q.id_of_question or q.page_url)
                        failures[key] = failures.get(key, 0) + 1
                reports.extend(results)
            return reports

        async def _loop() -> list:
            deadline = _time.time() + args.loop_minutes * 60
            all_reports: list = []
            pass_no = 0
            while True:
                pass_no += 1
                logger.info(f"=== Check #{pass_no} for new questions ===")
                try:
                    all_reports.extend(await _one_pass())
                except Exception as e:
                    logger.error(f"Check #{pass_no} failed: {e}")
                remaining = deadline - _time.time()
                if remaining < args.check_interval_minutes * 60:
                    break
                await asyncio.sleep(args.check_interval_minutes * 60)
            return all_reports

        forecast_reports = asyncio.run(_loop())
    elif run_mode == "metaculus_cup":
        # The Metaculus Cup may be uninitialized near the start of a season
        # (Jan/May/Sep). MetaculusClient.ACX_2025_TOURNAMENT = 32564 and
        # MetaculusClient.AI_2027_TOURNAMENT_ID = "ai-2027" are also valid
        # targets here.
        template_bot.skip_previously_forecasted_questions = False
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_METACULUS_CUP_ID, return_exceptions=True
            )
        )
    elif run_mode == "test_questions":
        # The bot-testing-area tournament contains all question types and is
        # the recommended target for smoke-testing your bot.
        # https://www.metaculus.com/tournament/bot-testing-area/
        template_bot.skip_previously_forecasted_questions = False
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                "bot-testing-area", return_exceptions=True
            )
        )

    template_bot.log_report_summary(forecast_reports)
    print_run_summary_banner(
        forecast_reports,
        will_publish=publish_to_metaculus,
        tournament_url=TOURNAMENT_URLS.get(run_mode),
    )
