"""
Rate-limit guard for the free Gemini tier.

- A sliding-window input-token limiter for Gemma (free tier: 16k input tokens/min).
- Retries on 429 / RESOURCE_EXHAUSTED / 503 / timeouts with the server's retry delay.
- Falls back to cheaper Gemini models when Gemma keeps failing, so every question
  still gets a forecast.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time

from forecasting_tools import GeneralLlm

logger = logging.getLogger(__name__)


class TokenWindowLimiter:
    def __init__(self, tokens_per_minute: int):
        self.tpm = tokens_per_minute
        self.events: list[tuple[float, int]] = []
        self._lock: asyncio.Lock | None = None
        self._loop = None

    def _get_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._lock is None or self._loop is not loop:
            self._lock = asyncio.Lock()
            self._loop = loop
        return self._lock

    async def acquire(self, tokens: int) -> None:
        tokens = min(tokens, self.tpm)
        async with self._get_lock():
            while True:
                now = time.time()
                self.events = [(t, n) for t, n in self.events if now - t < 61]
                used = sum(n for _, n in self.events)
                if used + tokens <= self.tpm:
                    self.events.append((now, tokens))
                    return
                wait = 61 - (now - self.events[0][0]) + 0.5
                logger.info(f"Gemma token limiter: {used} tokens used in last minute, waiting {wait:.0f}s")
                await asyncio.sleep(max(wait, 1))


def estimate_tokens(text: str) -> int:
    # Gemma tokenizer averages ~3.5-4 chars/token for English; be conservative.
    return int(len(text) / 3.3) + 50


GROQ_FALLBACKS = ("groq/openai/gpt-oss-120b", "groq/openai/gpt-oss-20b")
GROQ_MAX_CHARS = 18000  # Groq free tier: 8K tokens/min per model, keep prompts ~5.5K tokens


def fit_for_model(model: str, prompt: str) -> str:
    """Groq free tier can't take long prompts; keep the head (question) and tail (instructions)."""
    if str(model).startswith("groq/") and len(prompt) > GROQ_MAX_CHARS:
        head = GROQ_MAX_CHARS - 4000
        return prompt[:head] + "\n\n...[research trimmed to fit model limit]...\n\n" + prompt[-4000:]
    return prompt


# Groq free tier counts input + output against 8K tokens/min per model; share one window per model.
_GROQ_LIMITERS: dict[str, TokenWindowLimiter] = {}
GROQ_TPM_BUDGET = 6500
GROQ_OUTPUT_RESERVE = 1500


DEAD_MODELS: set[str] = set()  # models whose daily quota is gone for this run


def _is_daily_cap(e: Exception) -> bool:
    s = str(e).lower()
    return "per day" in s or "(tpd)" in s or "(rpd)" in s


def groq_limiter(model: str) -> TokenWindowLimiter | None:
    if not str(model).startswith("groq/"):
        return None
    if model not in _GROQ_LIMITERS:
        _GROQ_LIMITERS[model] = TokenWindowLimiter(GROQ_TPM_BUDGET)
    return _GROQ_LIMITERS[model]


def _is_rate_limit(e: Exception) -> bool:
    s = f"{type(e).__name__} {e}".lower()
    return any(k in s for k in ["429", "resource_exhausted", "ratelimit", "rate limit", "quota", "tokens per minute", "perminute"])


def _is_transient(e: Exception) -> bool:
    s = f"{type(e).__name__} {e}".lower()
    return any(k in s for k in ["503", "500", "unavailable", "overloaded", "timeout", "timed out", "internalservererror", "connection", "empty string"])


def _retry_delay(e: Exception, default: float) -> float:
    g = re.search(r"try again in\s*(?:([0-9]+)m)?([0-9]+(?:\.[0-9]+)?)(ms|s)", str(e), re.I)
    if g:
        secs = float(g.group(2)) / (1000 if g.group(3).lower() == "ms" else 1) + 60 * float(g.group(1) or 0)
        return min(secs + 2, 70)
    m = re.search(r"retry(?:delay)?[\"' :]*\s*(?:in\s*)?([0-9]+(?:\.[0-9]+)?)\s*s", str(e), re.I)
    if m:
        return min(float(m.group(1)) + 2, 70)
    return default


class GuardedForecaster:
    """Invoke Gemma with throttling and retries; fall back to other models."""

    def __init__(
        self,
        primary: str = "gemini/gemma-4-31b-it",
        fallbacks: tuple[str, ...] = (
            "gemini/gemini-3.1-flash-lite",
            "gemini/gemini-3.5-flash",
            "groq/openai/gpt-oss-120b",
            "groq/openai/gpt-oss-20b",
        ),
        primary_tpm: int = 14000,
        primary_attempts: int = 4,
        temperature: float = 0.3,
        timeout: int = 150,
    ):
        self.primary_name = primary
        self.primary = GeneralLlm(model=primary, temperature=temperature, timeout=timeout, allowed_tries=1)
        self.fallbacks = [
            GeneralLlm(model=f, temperature=temperature, timeout=timeout, allowed_tries=1) for f in fallbacks
        ]
        self.limiter = TokenWindowLimiter(primary_tpm)
        self.primary_attempts = primary_attempts
        self.max_primary_prompt_tokens = primary_tpm
        self.last_model_used = primary

    async def _try(self, llm: GeneralLlm, prompt: str, attempts: int, limiter: TokenWindowLimiter | None) -> str:
        prompt = fit_for_model(llm.model, prompt)
        if llm.model in DEAD_MODELS:
            raise RuntimeError(f"{llm.model} daily quota exhausted earlier in this run")
        g = groq_limiter(llm.model)
        if g:
            limiter, attempts = g, max(attempts, 5)
        extra = GROQ_OUTPUT_RESERVE if g else 0
        last: Exception | None = None
        for i in range(attempts):
            try:
                if limiter:
                    await limiter.acquire(estimate_tokens(prompt) + extra)
                return await llm.invoke(prompt)
            except Exception as e:
                last = e
                if _is_daily_cap(e):
                    DEAD_MODELS.add(llm.model)
                    logger.warning(f"{llm.model} daily quota exhausted; skipping it for the rest of this run")
                    raise
                if _is_rate_limit(e):
                    d = _retry_delay(e, 30)
                elif _is_transient(e):
                    d = 10 * (i + 1)
                else:
                    d = 5
                logger.warning(f"{llm.model} attempt {i+1}/{attempts} failed ({str(e)[:160]}); retry in {d:.0f}s")
                if i < attempts - 1:
                    await asyncio.sleep(d)
        assert last is not None
        raise last

    async def invoke(self, prompt: str) -> str:
        if estimate_tokens(prompt) < self.max_primary_prompt_tokens:
            try:
                out = await self._try(self.primary, prompt, self.primary_attempts, self.limiter)
                self.last_model_used = self.primary_name
                return out
            except Exception as e:
                logger.warning(f"Primary forecaster {self.primary_name} failed, falling back: {str(e)[:200]}")
        else:
            logger.warning("Prompt too large for Gemma free-tier TPM; using fallback model")
        last: Exception | None = None
        for fb in self.fallbacks:
            try:
                out = await self._try(fb, prompt, 3, None)
                self.last_model_used = fb.model
                logger.info(f"Forecast produced by fallback model {fb.model}")
                return out
            except Exception as e:
                last = e
                logger.warning(f"Fallback {fb.model} failed: {str(e)[:200]}")
        assert last is not None
        raise last


async def _invoke_specific(self, model: str, prompt: str) -> str:
    """Ask one specific model first (diverse-ensemble sample); on failure use the normal fallback chain."""
    if model == self.primary_name:
        return await self.invoke(prompt)
    llm = next((f for f in self.fallbacks if f.model == model), None)
    if llm is not None:
        try:
            out = await self._try(llm, prompt, 3, None)
            self.last_model_used = llm.model
            return out
        except Exception as e:
            logger.warning(f"Ensemble model {model} failed ({str(e)[:160]}); using normal chain")
    return await self.invoke(prompt)


GuardedForecaster.invoke_specific = _invoke_specific


async def guarded_invoke(llm: GeneralLlm | str, prompt: str, attempts: int = 4) -> str:
    """Retry helper for helper models (query writer / summarizer)."""
    if isinstance(llm, str):
        llm = GeneralLlm(model=llm, allowed_tries=1, timeout=90)
    prompt = fit_for_model(llm.model, prompt)
    if llm.model in DEAD_MODELS:
        raise RuntimeError(f"{llm.model} daily quota exhausted earlier in this run")
    g = groq_limiter(llm.model)
    last: Exception | None = None
    for i in range(attempts):
        try:
            if g:
                await g.acquire(estimate_tokens(prompt) + GROQ_OUTPUT_RESERVE)
            return await llm.invoke(prompt)
        except Exception as e:
            last = e
            if _is_daily_cap(e):
                DEAD_MODELS.add(llm.model)
                break
            d = _retry_delay(e, 20) if _is_rate_limit(e) else 6 * (i + 1)
            logger.warning(f"{llm.model} helper attempt {i+1} failed ({str(e)[:120]}); retry in {d:.0f}s")
            if _is_rate_limit(e) and "quota" in str(e).lower() and "per minute" not in str(e).lower():
                break  # daily quota gone; retrying won't help
            if i < attempts - 1:
                await asyncio.sleep(d)
    assert last is not None
    raise last
