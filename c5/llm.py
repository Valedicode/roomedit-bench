"""The only place LLM calls are made.

* ``OpenRouterBackend``: OpenAI SDK pointed at OpenRouter, ``response_format`` json_schema with
  ``strict: true``.
* ``FakeModel``: deterministic offline backend for tests and the sample runner.
* ``LLMClient``: backend + SQLite cache keyed by SHA-256 of (model, messages, schema,
  temperature, seed) + a per-call token/cost ledger. A temperature of None means the model's
  default; the seed is part of the key even for models it is not sent to, so repeats stay separate.

A cache hit returns the originally recorded text, tokens, cost and latency (``cached=True``) so
tables rebuilt from cached runs are identical; the ledger records hits with zero new spend.

``LLMClient(..., cache_only=True)`` never reaches a backend: a request that is not cached raises
``CacheMiss``, and the cache file is opened read-only, so a replay from the cache can neither
spend money nor change the tracked database. The OpenRouter client (and with it the API key) is
only needed for the first request that is not cached.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel

from c5.models import BY_SLUG

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_CACHE_PATH = Path("runs") / "llm_cache.sqlite"
# Waits (seconds) before each retry of a rate-limited (429), server-side (5xx) or dropped call.
RETRY_WAITS = (2.0, 5.0, 10.0, 20.0, 40.0, 60.0)
# Seconds before a call that has not answered is dropped and retried. The SDK's own retries are
# off, so a stalled call costs one timeout instead of three.
CALL_TIMEOUT = 600.0

Messages = list[dict[str, str]]


@dataclass(frozen=True)
class Completion:
    """What a backend returns for one call."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    cost: float
    provider: str | None = None  # the company that served the call, when the backend knows


@dataclass(frozen=True)
class LLMResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    cost: float
    latency: float
    cached: bool
    key: str
    provider: str | None = None

    def parse[T: BaseModel](self, model_cls: type[T]) -> T:
        return model_cls.model_validate_json(self.text)


class Backend(Protocol):
    def complete(
        self, model: str, messages: Messages, schema: dict[str, Any], temperature: float | None,
        seed: int,
    ) -> Completion: ...


# --------------------------------------------------------------------------- schema helpers


def strict_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """JSON Schema for ``model_cls`` in the form strict structured outputs accept.

    Every object lists all its properties as required and forbids extra properties; ``default``
    and ``title`` noise is dropped.
    """

    def fix(node: Any) -> Any:
        if isinstance(node, dict):
            out = {k: fix(v) for k, v in node.items() if k not in ("default", "title")}
            if out.get("type") == "object" or "properties" in out:
                props = out.get("properties", {})
                out["properties"] = props
                out["required"] = list(props)
                out["additionalProperties"] = False
            return out
        if isinstance(node, list):
            return [fix(v) for v in node]
        return node

    return fix(model_cls.model_json_schema())


def cache_key(
    model: str, messages: Messages, schema: dict[str, Any], temperature: float | None, seed: int,
    provider: str | None = None,
) -> str:
    """Hash of the request. A provider pin is part of it (only when set, so unpinned keys keep
    their value), because a reply from another provider is not the same experiment."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "schema": schema,
        "temperature": temperature,
        "seed": seed,
    }
    if provider:
        payload["provider"] = provider
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- backends


class OpenRouterBackend:
    """OpenAI SDK -> OpenRouter, strict json_schema structured output.

    Each model of ``c5.models`` is pinned to its own provider with no fallback, so a call fails
    rather than being served by another company, and gets a seed only if it accepts one.
    ``provider_pin`` overrides the pin for every model (``"any"`` leaves routing to
    OpenRouter); ``None`` uses the table, and an unlisted model is unpinned.

    A call that is rate limited (429), fails on the server side (5xx) or loses its connection is
    retried after each wait in ``retry_waits``; only the final answer reaches the cache and log.
    A call with no answer after ``CALL_TIMEOUT`` seconds counts as a lost connection. The SDK's
    own retries are off, so these waits are the only ones. Any other error (e.g. 400) is raised
    at once.
    """

    def __init__(
        self, api_key: str | None = None, client: Any = None, provider_pin: str | None = None,
        retry_waits: tuple[float, ...] = RETRY_WAITS, sleep: Any = time.sleep,
    ) -> None:
        self.provider_pin = provider_pin or None
        self.retry_waits = tuple(retry_waits)
        self.sleep = sleep
        self._api_key = api_key
        self._client = client

    @property
    def client(self) -> Any:
        """The SDK client, made on first use, so a run served from the cache needs no key."""
        if self._client is None:
            from openai import OpenAI

            key = self._api_key or os.environ.get("OPENROUTER_API_KEY")
            if not key:
                raise RuntimeError("OPENROUTER_API_KEY is not set (see .env.example)")
            self._client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=key,
                                  timeout=CALL_TIMEOUT, max_retries=0)
        return self._client

    def pin_for(self, model: str) -> str | None:
        if self.provider_pin is not None:
            return None if self.provider_pin == "any" else self.provider_pin
        spec = BY_SLUG.get(model)
        return spec.provider if spec else None

    def complete(
        self, model: str, messages: Messages, schema: dict[str, Any], temperature: float | None,
        seed: int,
    ) -> Completion:
        routing: dict[str, Any] = {"require_parameters": True}
        if pin := self.pin_for(model):
            routing |= {"order": [pin], "allow_fallbacks": False}
        settings: dict[str, Any] = {}
        if temperature is not None:
            settings["temperature"] = temperature
        spec = BY_SLUG.get(model)
        if spec is None or spec.send_seed:
            settings["seed"] = seed
        resp = self._create(
            model=model,
            messages=messages,
            **settings,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "response", "strict": True, "schema": schema},
            },
            extra_body={"provider": routing, "usage": {"include": True}},
        )
        usage = resp.usage
        served_by = getattr(resp, "provider", None)
        if served_by is None and isinstance(getattr(resp, "model_extra", None), dict):
            served_by = resp.model_extra.get("provider")
        return Completion(
            text=resp.choices[0].message.content or "",
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            cost=float(getattr(usage, "cost", 0.0) or 0.0),
            provider=str(served_by) if served_by else None,
        )


    def _create(self, **kw: Any) -> Any:
        for wait in (*self.retry_waits, None):
            try:
                resp = self.client.chat.completions.create(**kw)
                if not getattr(resp, "choices", None):
                    raise EmptyReply("the reply has no choices")
                return resp
            except Exception as e:
                if wait is None or not _retryable(e):
                    raise
                self.sleep(wait)


class EmptyReply(Exception):
    """A reply that carries no answer (for example an error sent with status 200)."""


def _retryable(e: Exception) -> bool:
    """Rate limit, server error, a dropped connection or a reply body that is not JSON (the
    gateway sometimes sends blank keep-alive lines and then no answer) or a reply without
    choices; never a bad request."""
    if isinstance(e, (json.JSONDecodeError, EmptyReply)):
        return True
    status = getattr(e, "status_code", None)
    if isinstance(status, int):
        return status == 429 or status >= 500
    return type(e).__name__ in ("APIConnectionError", "APITimeoutError")


class FakeModel:
    """Deterministic offline backend.

    By default it emits a schema-valid instance generated from the request schema, seeded by the
    request hash, so identical requests give identical output. Pass ``responses`` (a list of
    strings consumed in order, or a callable ``(model, messages, schema) -> str``) to script
    exact outputs, e.g. to provoke schema-repair retries.
    """

    def __init__(self, responses: list[str] | Any = None) -> None:
        self.responses = responses
        self.calls = 0

    def complete(
        self, model: str, messages: Messages, schema: dict[str, Any], temperature: float | None,
        seed: int,
    ) -> Completion:
        self.calls += 1
        if callable(self.responses):
            text = self.responses(model, messages, schema)
        elif self.responses:
            text = self.responses[(self.calls - 1) % len(self.responses)]
        else:
            rng = random.Random(cache_key(model, messages, schema, temperature, seed))
            text = json.dumps(_generate(schema, schema, rng), sort_keys=True)
        prompt = sum(len(m["content"]) for m in messages) // 4 + 1
        return Completion(text, prompt, len(text) // 4 + 1, 0.0)


def _generate(node: dict[str, Any], root: dict[str, Any], rng: random.Random) -> Any:
    if "$ref" in node:
        target: Any = root
        for part in node["$ref"].lstrip("#/").split("/"):
            target = target[part]
        return _generate(target, root, rng)
    if "const" in node:
        return node["const"]
    if "enum" in node:
        return rng.choice(node["enum"])
    if "anyOf" in node:
        return _generate(rng.choice(node["anyOf"]), root, rng)
    t = node.get("type")
    if t == "object":
        return {k: _generate(v, root, rng) for k, v in node.get("properties", {}).items()}
    if t == "array":
        return [_generate(node.get("items", {}), root, rng) for _ in range(rng.randint(0, 1))]
    if t == "string":
        return rng.choice(["obj_1", "obj_2", "near", "wall"])
    if t == "integer":
        return rng.randint(0, 3)
    if t == "number":
        return round(rng.uniform(0.1, 3.0), 2)
    if t == "boolean":
        return rng.random() < 0.5
    return None


# --------------------------------------------------------------------------- client + cache


class CacheMiss(RuntimeError):
    """A request that is not in the cache, made by a cache-only client."""


class LLMClient:
    """Cached, logged access to a backend. All experiment LLM calls go through ``call``.

    Thread-safe. Database access is serialised by one lock, and identical requests made at the
    same time are collapsed: the first thread calls the backend while the others wait and then
    read its cached reply, so concurrency never changes what is spent or what a cell sees.
    """

    def __init__(
        self, backend: Backend, cache_path: str | Path = DEFAULT_CACHE_PATH,
        cache_only: bool = False,
    ) -> None:
        self.backend = backend
        self.cache_path = Path(cache_path)
        self.cache_only = cache_only
        if cache_only:
            if not self.cache_path.is_file():
                raise FileNotFoundError(f"cache-only, but there is no cache at {cache_path}")
            self.db = sqlite3.connect(f"{self.cache_path.resolve().as_uri()}?mode=ro", uri=True,
                                      check_same_thread=False)
            self._init_locks()
            return
        if str(cache_path) != ":memory:":
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(cache_path), check_same_thread=False)
        self._init_locks()
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS cache (
                key TEXT PRIMARY KEY, model TEXT, text TEXT,
                prompt_tokens INTEGER, completion_tokens INTEGER, cost REAL, latency REAL,
                provider TEXT);
            CREATE TABLE IF NOT EXISTS calls (
                id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, key TEXT, model TEXT,
                cached INTEGER, prompt_tokens INTEGER, completion_tokens INTEGER,
                cost REAL, latency REAL, provider TEXT);
            """
        )
        for table in ("cache", "calls"):  # databases made before the provider column existed
            cols = {r[1] for r in self.db.execute(f"PRAGMA table_info({table})")}
            if "provider" not in cols:
                self.db.execute(f"ALTER TABLE {table} ADD COLUMN provider TEXT")
        self.db.commit()

    def _init_locks(self) -> None:
        self._db_lock = threading.Lock()
        self._key_locks: dict[str, threading.Lock] = {}
        self._key_locks_guard = threading.Lock()
        self.hits = 0
        self.misses = 0

    def call(
        self,
        model: str,
        messages: Messages,
        schema: dict[str, Any],
        temperature: float | None = 0.0,
        seed: int = 0,
    ) -> LLMResult:
        pin_for = getattr(self.backend, "pin_for", None)
        pin = pin_for(model) if pin_for else None
        key = cache_key(model, messages, schema, temperature, seed, pin)
        with self._key_lock(key):  # only one thread at a time works on a given request
            with self._db_lock:
                row = self.db.execute(
                    "SELECT text, prompt_tokens, completion_tokens, cost, latency, provider"
                    " FROM cache WHERE key=?",
                    (key,),
                ).fetchone()
                if row is not None:
                    self.hits += 1
                    result = LLMResult(*row[:5], cached=True, key=key, provider=row[5])
                    self._log(result, model, spent=False)
                    return result
                self.misses += 1
                if self.cache_only:
                    raise CacheMiss(f"{model} (seed {seed}): request {key[:12]} is not in "
                                    f"{self.cache_path}")
            start = time.perf_counter()  # the slow network call runs outside the database lock
            comp = self.backend.complete(model, messages, schema, temperature, seed)
            latency = time.perf_counter() - start
            result = LLMResult(
                comp.text, comp.prompt_tokens, comp.completion_tokens, comp.cost, latency,
                cached=False, key=key, provider=comp.provider,
            )
            with self._db_lock:
                self.db.execute(
                    "INSERT INTO cache (key, model, text, prompt_tokens, completion_tokens, cost,"
                    " latency, provider) VALUES (?,?,?,?,?,?,?,?)",
                    (key, model, comp.text, comp.prompt_tokens, comp.completion_tokens, comp.cost,
                     latency, comp.provider),
                )
                self._log(result, model, spent=True)
            return result

    def _key_lock(self, key: str) -> threading.Lock:
        with self._key_locks_guard:
            return self._key_locks.setdefault(key, threading.Lock())

    def _log(self, r: LLMResult, model: str, spent: bool) -> None:
        """Append to the ledger. The caller holds ``_db_lock``. A cache-only client keeps none."""
        if self.cache_only:
            return
        self.db.execute(
            "INSERT INTO calls (ts, key, model, cached, prompt_tokens, completion_tokens, cost,"
            " latency, provider) VALUES (?,?,?,?,?,?,?,?,?)",
            (
                time.time(), r.key, model, int(not spent), r.prompt_tokens, r.completion_tokens,
                r.cost if spent else 0.0, r.latency if spent else 0.0, r.provider,
            ),
        )
        self.db.commit()

    def totals(self) -> dict[str, float]:
        """Fresh (non-cached) spend so far, from the ledger."""
        with self._db_lock:
            n, p, c, cost = self.db.execute(
                "SELECT COUNT(*), COALESCE(SUM(prompt_tokens),0),"
                " COALESCE(SUM(completion_tokens),0), COALESCE(SUM(cost),0)"
                " FROM calls WHERE cached=0"
            ).fetchone()
        return {"calls": n, "prompt_tokens": p, "completion_tokens": c, "cost": cost}

    def close(self) -> None:
        with self._db_lock:
            self.db.close()
