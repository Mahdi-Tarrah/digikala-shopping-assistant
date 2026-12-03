"""The only module that talks to a language model.

* OpenAI-compatible client (hosted API, Ollama or vLLM).
* Retries with exponential back-off on rate limits, timeouts and 5xx.
* A concurrency limit so parallel evaluation stays inside rate limits.
* Optional SQLite cache for deterministic calls (temperature 0).
* Every call is logged with latency and tokens, so the latency and cost
  numbers in the evaluation come from real calls.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sqlite3
import threading
import time
from contextlib import contextmanager

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

from .config import (CACHE_DIR, JUDGE_MODEL, LLM_BASE_URL, LLM_MAX_CONCURRENCY, LLM_MODEL,
                     LOG_DIR, PRICE_IN, PRICE_OUT, ROUTER_MODEL, env)

CHAT_MODEL = LLM_MODEL
LOG_FILE = LOG_DIR / "llm_calls.jsonl"
CACHE_FILE = CACHE_DIR / "llm_cache.sqlite"

_clients: dict[str, OpenAI] = {}
_slots = threading.BoundedSemaphore(LLM_MAX_CONCURRENCY)
_lock = threading.Lock()
_local = threading.local()

# The judge may live on another endpoint (e.g. a local Ollama server), so the
# evaluation does not spend the generator's rate limit.
JUDGE_BASE_URL = env("JUDGE_BASE_URL", LLM_BASE_URL)


# ------------------------------------------------------ per-request endpoint
# The app lets a user plug in their own OpenAI-compatible API for one
# request (base URL, key, model). The settings live only for that request in
# the current thread; the key is never logged, cached or written to disk.

def _override() -> dict | None:
    return getattr(_local, "override", None)


@contextmanager
def use(base_url: str | None = None, api_key: str | None = None, model: str | None = None,
        rpm: int = 0):
    """Run the block with another endpoint and/or model for generation calls."""
    previous = _override()
    if base_url or model:
        _local.override = {"url": (base_url or LLM_BASE_URL).rstrip("/"),
                           "key": api_key or ("not-needed" if base_url else env("LLM_API_KEY", "not-needed")),
                           "model": model, "rpm": int(rpm or 0)}
    try:
        yield
    finally:
        _local.override = previous


def _resolve(model: str | None) -> str:
    o = _override()
    if o and o["model"] and model in (None, CHAT_MODEL, ROUTER_MODEL):
        return o["model"]
    return model or CHAT_MODEL


def _endpoint(model: str) -> tuple[str, str]:
    o = _override()
    if o and model != JUDGE_MODEL:
        return o["url"], o["key"]
    if model == JUDGE_MODEL and JUDGE_BASE_URL != LLM_BASE_URL:
        return JUDGE_BASE_URL, env("JUDGE_API_KEY", "not-needed")
    return LLM_BASE_URL, env("LLM_API_KEY", "not-needed")


def client(model: str | None = None) -> OpenAI:
    url, key = _endpoint(model or CHAT_MODEL)
    name = hashlib.sha256(f"{url}|{key}".encode()).hexdigest()
    with _lock:
        if name not in _clients:
            _clients[name] = OpenAI(base_url=url, api_key=key,
                                    timeout=float(env("LLM_TIMEOUT", "240")), max_retries=0)
    return _clients[name]


# --------------------------------------------------------- rate limiting
# Hosted free tiers count every request, failed ones included, in a sliding
# minute (the endpoint used here allows 8). Waiting on the client side is
# cheaper than collecting 429 errors. Local endpoints are not limited.

class _RateLimiter:
    def __init__(self, per_minute: int):
        self.per_minute, self.sent, self.lock = per_minute, [], threading.Lock()

    def wait(self) -> float:
        """Block until a request may be sent; return the seconds waited."""
        if self.per_minute <= 0:
            return 0.0
        start = time.time()
        while True:
            with self.lock:
                now = time.time()
                self.sent = [t for t in self.sent if now - t < 61]
                if len(self.sent) < self.per_minute:
                    self.sent.append(now)
                    return now - start
                delay = 61 - (now - self.sent[0])
            time.sleep(max(delay, 0.2))


_limiters: dict[str, _RateLimiter] = {}


def _limiter(url: str) -> _RateLimiter:
    o = _override()
    if o and url == o["url"] and url != LLM_BASE_URL:
        rpm = o["rpm"]  # the user's own endpoint: their limit, none by default
    else:
        local = "localhost" in url or "127.0.0.1" in url
        rpm = 0 if local else int(env("LLM_RPM", "8"))
    name = f"{url}|{rpm}"
    with _lock:
        if name not in _limiters:
            _limiters[name] = _RateLimiter(rpm)
    return _limiters[name]


# ------------------------------------------------------------- call log
# CALLS holds the calls of the current thread since the last reset(), so a
# pipeline can report the latency and tokens of one answer.

def calls() -> list[dict]:
    if not hasattr(_local, "calls"):
        _local.calls = []
    return _local.calls


def reset() -> None:
    _local.calls = []


def usage(records: list[dict] | None = None) -> dict:
    records = calls() if records is None else records
    p = sum(r.get("prompt_tokens") or 0 for r in records)
    c = sum(r.get("completion_tokens") or 0 for r in records)
    return {"llm_calls": sum(not r.get("cached") for r in records),
            "cached_calls": sum(bool(r.get("cached")) for r in records),
            "prompt_tokens": p, "completion_tokens": c,
            "llm_latency_s": round(sum(r.get("latency_s") or 0 for r in records), 2),
            # time spent waiting for the free tier's rate limit (not model time)
            "queue_s": round(sum(r.get("queue_s") or 0 for r in records), 2),
            "cost_usd": round(p * PRICE_IN / 1e6 + c * PRICE_OUT / 1e6, 6)}


def _log(record: dict) -> None:
    calls().append(record)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with _lock, LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- cache
_cache_on = os.environ.get("LLM_CACHE", "0") == "1"


def enable_cache(on: bool = True) -> None:
    global _cache_on
    _cache_on = on


def _db() -> sqlite3.Connection:
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(CACHE_FILE, timeout=30)
    db.execute("CREATE TABLE IF NOT EXISTS answers (key TEXT PRIMARY KEY, answer TEXT, "
               "prompt_tokens INT, completion_tokens INT, latency_s REAL)")
    return db


def _key(payload: dict) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------- chat
_RETRYABLE = (APITimeoutError, APIConnectionError)


def _create(**kwargs):
    """Returns (response, seconds spent waiting for the rate limit or retries)."""
    url, _ = _endpoint(kwargs["model"])
    delay, queued = 5.0, 0.0
    for attempt in range(6):
        try:
            with _slots:
                queued += _limiter(url).wait()
                t0 = time.perf_counter()
                return client(kwargs["model"]).chat.completions.create(**kwargs), queued, t0
        except APIStatusError as exc:
            if exc.status_code not in (408, 409, 425, 429, 500, 502, 503, 504) or attempt == 5:
                raise
            if exc.status_code == 429:
                delay = max(delay, 30.0)
        except _RETRYABLE:
            if attempt == 5:
                raise
        pause = delay + random.random()
        time.sleep(pause)
        queued += pause
        delay = min(delay * 2, 90)


def chat(messages: list[dict], *, model: str | None = None, task: str = "",
         temperature: float = 0.0, json_mode: bool = False, max_tokens: int = 4000) -> str:
    """Send one chat request; log latency and tokens; use the cache if on."""
    model = _resolve(model)
    key = None
    if _cache_on and temperature == 0:
        key = _key({"u": _endpoint(model)[0], "m": model, "msg": messages, "json": json_mode})
        start = time.perf_counter()
        with _db() as db:
            hit = db.execute("SELECT answer, prompt_tokens, completion_tokens, latency_s "
                             "FROM answers WHERE key = ?", (key,)).fetchone()
        if hit:
            _log({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "task": task, "model": model,
                  "cached": True, "latency_s": round(time.perf_counter() - start, 4),
                  "prompt_tokens": 0, "completion_tokens": 0,
                  "saved_tokens": (hit[1] or 0) + (hit[2] or 0), "saved_latency_s": hit[3]})
            return hit[0]
    extra = {"response_format": {"type": "json_object"}} if json_mode else {}
    hosted = _endpoint(model)[0] == LLM_BASE_URL and "localhost" not in LLM_BASE_URL
    if env("LLM_DISABLE_THINKING", "1") == "1" and hosted:
        # Hidden reasoning tokens triple the latency and add little to these
        # short, fully specified tasks; endpoints that do not know the flag
        # ignore it.
        extra["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    # Reasoning switch for local models (Ollama understands reasoning_effort).
    effort = env("JUDGE_REASONING") if model == JUDGE_MODEL else env("LLM_REASONING")
    if effort and not _override():
        extra["reasoning_effort"] = effort
    try:
        response, queued, sent = _create(model=model, messages=messages, temperature=temperature,
                                         max_tokens=max_tokens, **extra)
    except APIStatusError as exc:
        # Some endpoints reject JSON mode or unknown options; retry plainly
        # (parse_json still extracts the object from a plain reply).
        if exc.status_code not in (400, 422) or not extra:
            raise
        response, queued, sent = _create(model=model, messages=messages, temperature=temperature,
                                         max_tokens=max_tokens)
    latency = time.perf_counter() - sent
    u = response.usage
    answer = response.choices[0].message.content or ""
    _log({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "task": task, "model": model,
          "latency_s": round(latency, 3), "queue_s": round(queued, 2),
          "prompt_tokens": getattr(u, "prompt_tokens", None),
          "completion_tokens": getattr(u, "completion_tokens", None)})
    if key is not None and answer.strip():
        with _db() as db:
            db.execute("INSERT OR REPLACE INTO answers VALUES (?, ?, ?, ?, ?)",
                       (key, answer, getattr(u, "prompt_tokens", None),
                        getattr(u, "completion_tokens", None), round(latency, 3)))
    return answer


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.S)


def parse_json(text: str) -> dict:
    """Parse a JSON object even if the model wrapped it in a code fence."""
    text = _FENCE.sub("", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start:end + 1])
        raise


def chat_json(messages: list[dict], **kwargs) -> dict:
    """Chat with a JSON contract; retry once if the reply does not parse."""
    for attempt in range(2):
        text = chat(messages, json_mode=True, **kwargs)
        try:
            return parse_json(text)
        except (json.JSONDecodeError, ValueError):
            if attempt == 1:
                raise
            messages = messages + [{"role": "assistant", "content": text},
                                   {"role": "user", "content": "Return only one valid JSON object."}]
    return {}


def judge_json(messages: list[dict], **kwargs) -> dict:
    return chat_json(messages, model=JUDGE_MODEL, **kwargs)
