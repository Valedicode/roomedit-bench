import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from c5.llm import (
    CALL_TIMEOUT,
    CacheMiss,
    Completion,
    FakeModel,
    LLMClient,
    OpenRouterBackend,
    cache_key,
    strict_schema,
)
from c5.models import MODELS
from c5.scene import PosePatch, TypedAction

MSGS = [{"role": "user", "content": "move the bed"}]


@pytest.fixture
def schema():
    return strict_schema(TypedAction)


def client(tmp_path, backend=None):
    return LLMClient(backend or FakeModel(), tmp_path / "cache.sqlite")


def test_strict_schema_requires_everything(schema):
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"])
    patch = strict_schema(PosePatch)
    for d in patch["$defs"].values():
        assert d["additionalProperties"] is False
        assert set(d["required"]) == set(d["properties"])


def test_cache_key_depends_on_every_part(schema):
    base = cache_key("m", MSGS, schema, 0.0, 1)
    assert base == cache_key("m", MSGS, schema, 0.0, 1)
    assert base != cache_key("m2", MSGS, schema, 0.0, 1)
    assert base != cache_key("m", MSGS + MSGS, schema, 0.0, 1)
    assert base != cache_key("m", MSGS, {**schema, "x": 1}, 0.0, 1)
    assert base != cache_key("m", MSGS, schema, 0.5, 1)
    assert base != cache_key("m", MSGS, schema, 0.0, 2)


def test_miss_then_hit(tmp_path, schema):
    fake = FakeModel()
    c = client(tmp_path, fake)
    first = c.call("m", MSGS, schema, 0.0, 1)
    second = c.call("m", MSGS, schema, 0.0, 1)
    assert (first.cached, second.cached) == (False, True)
    assert first.text == second.text and first.key == second.key
    assert fake.calls == 1 and (c.hits, c.misses) == (1, 1)


def test_new_seed_or_model_is_a_miss(tmp_path, schema):
    fake = FakeModel()
    c = client(tmp_path, fake)
    c.call("m", MSGS, schema, 0.0, 1)
    c.call("m", MSGS, schema, 0.0, 2)
    c.call("other", MSGS, schema, 0.0, 1)
    assert fake.calls == 3


def test_cache_persists_across_clients(tmp_path, schema):
    client(tmp_path).call("m", MSGS, schema, 0.0, 1)
    fake = FakeModel()
    again = client(tmp_path, fake).call("m", MSGS, schema, 0.0, 1)
    assert again.cached and fake.calls == 0


def test_ledger_counts_only_fresh_spend(tmp_path, schema):
    class Paid(FakeModel):
        def complete(self, *a):
            comp = super().complete(*a)
            return type(comp)(comp.text, 100, 20, 0.5)

    c = client(tmp_path, Paid())
    c.call("m", MSGS, schema, 0.0, 1)
    c.call("m", MSGS, schema, 0.0, 1)
    assert c.totals() == {"calls": 1, "prompt_tokens": 100, "completion_tokens": 20, "cost": 0.5}
    assert c.db.execute("SELECT COUNT(*) FROM calls").fetchone()[0] == 2


def test_fake_model_deterministic_and_schema_valid(tmp_path):
    for model_cls in (TypedAction, PosePatch):
        schema = strict_schema(model_cls)
        a = FakeModel().complete("m", MSGS, schema, 0.0, 7)
        b = FakeModel().complete("m", MSGS, schema, 0.0, 7)
        assert a == b
        model_cls.model_validate_json(a.text)
    sch = strict_schema(TypedAction)
    outs = {FakeModel().complete("m", MSGS, sch, 0.0, s).text for s in range(8)}
    assert len(outs) > 1


def test_fake_model_scripted_responses(schema):
    fake = FakeModel(["not json", '{"op": "undo"}'])
    assert fake.complete("m", MSGS, schema, 0.0, 0).text == "not json"
    assert fake.complete("m", MSGS, schema, 0.0, 0).text == '{"op": "undo"}'
    assert FakeModel(lambda m, msgs, s: "x").complete("m", MSGS, schema, 0, 0).text == "x"


def test_result_parse(tmp_path, schema):
    r = client(tmp_path).call("m", MSGS, schema, 0.0, 1)
    assert isinstance(r.parse(TypedAction), TypedAction)


def test_openrouter_request_shape(schema):
    seen = {}

    def create(**kw):
        seen.update(kw)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"a":1}'))],
            usage=SimpleNamespace(prompt_tokens=11, completion_tokens=3, cost=0.002),
        )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    comp = OpenRouterBackend(client=fake_client).complete("some/model", MSGS, schema, 0.2, 5)
    assert (comp.text, comp.prompt_tokens, comp.completion_tokens, comp.cost) == (
        '{"a":1}', 11, 3, 0.002,
    )
    rf = seen["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["strict"] is True
    assert rf["json_schema"]["schema"] == schema
    assert seen["model"] == "some/model" and seen["seed"] == 5 and seen["temperature"] == 0.2
    assert seen["extra_body"]["provider"] == {"require_parameters": True}  # unpinned by default
    assert comp.provider is None


def fake_openrouter(seen, served_by="DeepInfra"):
    def create(**kw):
        seen.update(kw)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, cost=0.0),
            provider=served_by,
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_provider_pin_is_sent_with_no_fallback_and_the_server_is_recorded(schema):
    seen = {}
    backend = OpenRouterBackend(client=fake_openrouter(seen), provider_pin="deepinfra/fp8")
    comp = backend.complete("m", MSGS, schema, 0.0, 1)
    assert seen["extra_body"]["provider"] == {
        "require_parameters": True, "order": ["deepinfra/fp8"], "allow_fallbacks": False}
    assert comp.provider == "DeepInfra"


@pytest.mark.parametrize(("alias", "provider", "seeded"), [
    ("sonnet", "anthropic", False), ("terra", "openai", True), ("neon", "google-ai-studio", True),
    ("flash", "deepinfra/fp8", True), ("ember", "meta", False),
    ("mistral-small", "mistral/zdr", True), ("ergo", "amazon-bedrock/us", False)])
def test_listed_models_are_pinned_and_run_at_their_defaults(schema, alias, provider, seeded):
    seen = {}
    backend = OpenRouterBackend(client=fake_openrouter(seen))
    backend.complete(MODELS[alias].slug, MSGS, schema, None, 4)
    assert seen["extra_body"]["provider"] == {
        "require_parameters": True, "order": [provider], "allow_fallbacks": False}
    assert "temperature" not in seen and "reasoning" not in seen
    assert ("seed" in seen) is seeded


def test_provider_override_any_leaves_routing_open(schema):
    seen = {}
    backend = OpenRouterBackend(client=fake_openrouter(seen), provider_pin="any")
    backend.complete(MODELS["sonnet"].slug, MSGS, schema, None, 1)
    assert seen["extra_body"]["provider"] == {"require_parameters": True}


def test_seeds_stay_separate_calls_for_a_model_without_seed(tmp_path, schema):
    client = LLMClient(OpenRouterBackend(client=fake_openrouter({})), tmp_path / "c.sqlite")
    slug = MODELS["haiku"].slug
    a = client.call(slug, MSGS, schema, None, 1)
    b = client.call(slug, MSGS, schema, None, 2)
    assert a.key != b.key and not b.cached


class StatusError(Exception):
    def __init__(self, status_code):
        super().__init__(f"error {status_code}")
        self.status_code = status_code


def flaky_openrouter(errors):
    """Raises the given errors in turn, then answers."""
    pending = list(errors)

    def create(**kw):
        if pending:
            raise pending.pop(0)
        return fake_openrouter({}).chat.completions.create(**kw)

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_rate_limits_and_server_errors_are_retried_after_a_wait(schema):
    waits = []
    backend = OpenRouterBackend(client=flaky_openrouter([StatusError(429), StatusError(502)]),
                                retry_waits=(1.0, 2.0, 3.0), sleep=waits.append)
    assert backend.complete("m", MSGS, schema, 0.0, 1).text == "{}"
    assert waits == [1.0, 2.0]


def test_a_reply_body_that_is_not_json_is_retried(schema):
    waits = []
    bad = json.JSONDecodeError("Expecting value", "", 0)
    backend = OpenRouterBackend(client=flaky_openrouter([bad]), retry_waits=(1.0, 2.0),
                                sleep=waits.append)
    assert backend.complete("m", MSGS, schema, 0.0, 1).text == "{}"
    assert waits == [1.0]


def test_a_reply_without_choices_is_retried(schema):
    waits = []

    def create(**kw):
        if not waits:
            return SimpleNamespace(choices=None)
        return fake_openrouter({}).chat.completions.create(**kw)

    client_ = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    backend = OpenRouterBackend(client=client_, retry_waits=(1.0, 2.0), sleep=waits.append)
    assert backend.complete("m", MSGS, schema, 0.0, 1).text == "{}"
    assert waits == [1.0]


def test_bad_requests_fail_at_once_and_retries_run_out(schema):
    waits = []
    backend = OpenRouterBackend(client=flaky_openrouter([StatusError(400)]),
                                retry_waits=(1.0,), sleep=waits.append)
    with pytest.raises(StatusError):
        backend.complete("m", MSGS, schema, 0.0, 1)
    assert waits == []
    backend = OpenRouterBackend(client=flaky_openrouter([StatusError(429)] * 3),
                                retry_waits=(1.0, 2.0), sleep=waits.append)
    with pytest.raises(StatusError):
        backend.complete("m", MSGS, schema, 0.0, 1)
    assert waits == [1.0, 2.0]


def test_provider_is_stored_in_the_cache_and_ledger(tmp_path, schema):
    backend = OpenRouterBackend(client=fake_openrouter({}), provider_pin="deepinfra/fp8")
    c = client(tmp_path, backend)
    first = c.call("m", MSGS, schema, 0.0, 1)
    again = c.call("m", MSGS, schema, 0.0, 1)
    assert first.provider == again.provider == "DeepInfra" and again.cached
    assert [r[0] for r in c.db.execute("SELECT provider FROM calls")] == ["DeepInfra"] * 2


def test_the_pin_is_part_of_the_cache_key(schema):
    plain = cache_key("m", MSGS, schema, 0.0, 1)
    assert cache_key("m", MSGS, schema, 0.0, 1, None) == plain  # unpinned keys are unchanged
    assert cache_key("m", MSGS, schema, 0.0, 1, "deepinfra/fp8") != plain
    assert cache_key("m", MSGS, schema, 0.0, 1, "deepinfra/fp8") != cache_key(
        "m", MSGS, schema, 0.0, 1, "parasail/fp8")


def test_a_cache_made_before_the_provider_column_still_opens(tmp_path, schema):
    import sqlite3

    path = tmp_path / "old.sqlite"
    db = sqlite3.connect(path)
    db.executescript(
        "CREATE TABLE cache (key TEXT PRIMARY KEY, model TEXT, text TEXT, prompt_tokens INTEGER,"
        " completion_tokens INTEGER, cost REAL, latency REAL);"
        "CREATE TABLE calls (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, key TEXT, model TEXT,"
        " cached INTEGER, prompt_tokens INTEGER, completion_tokens INTEGER, cost REAL,"
        " latency REAL);"
        f"INSERT INTO cache VALUES ('{cache_key('m', MSGS, schema, 0.0, 1)}', 'm', 'old', 1, 1,"
        " 0.0, 0.1);"
    )
    db.commit()
    db.close()
    r = LLMClient(FakeModel(), path).call("m", MSGS, schema, 0.0, 1)
    assert r.text == "old" and r.cached and r.provider is None


def test_openrouter_requires_key_only_when_it_calls(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    backend = OpenRouterBackend(provider_pin="deepinfra/fp8")  # no key needed to build it
    assert backend.pin_for("some/model") == "deepinfra/fp8"
    with pytest.raises(RuntimeError):
        _ = backend.client


class NoCalls:
    def pin_for(self, model):
        return None

    def complete(self, *a, **kw):
        raise AssertionError("a cache-only client must never reach the backend")


def test_cache_only_serves_hits_and_leaves_the_cache_unchanged(tmp_path, schema):
    path = tmp_path / "cache.sqlite"
    writer = LLMClient(FakeModel(), path)
    first = writer.call("m", MSGS, schema, None, 1)
    writer.db.close()
    before = path.read_bytes()
    replay = LLMClient(NoCalls(), path, cache_only=True)
    again = replay.call("m", MSGS, schema, None, 1)
    assert again.cached and again.text == first.text
    assert replay.totals()["calls"] == 1  # only the original call is in the ledger
    replay.db.close()
    assert path.read_bytes() == before


def test_cache_only_stops_at_a_miss(tmp_path, schema):
    path = tmp_path / "cache.sqlite"
    LLMClient(FakeModel(), path).call("m", MSGS, schema, None, 1)
    replay = LLMClient(NoCalls(), path, cache_only=True)
    with pytest.raises(CacheMiss):
        replay.call("m", MSGS, schema, None, 2)  # another seed was never called


def test_cache_only_needs_an_existing_cache(tmp_path):
    with pytest.raises(FileNotFoundError):
        LLMClient(NoCalls(), tmp_path / "missing.sqlite", cache_only=True)


def test_openrouter_client_has_one_timeout_and_no_sdk_retries():
    sdk = OpenRouterBackend(api_key="test-key").client
    assert sdk.timeout == CALL_TIMEOUT and sdk.max_retries == 0


def test_a_timed_out_call_is_retried_after_a_wait(schema):
    import httpx
    from openai import APITimeoutError

    waits = []
    timeout = APITimeoutError(request=httpx.Request("POST", "https://openrouter.ai"))
    backend = OpenRouterBackend(client=flaky_openrouter([timeout]), retry_waits=(1.0, 2.0),
                                sleep=waits.append)
    assert backend.complete("m", MSGS, schema, 0.0, 1).text == "{}"
    assert waits == [1.0]


def test_cached_text_is_json_round_trip(tmp_path, schema):
    r = client(tmp_path).call("m", MSGS, schema, 0.0, 3)
    json.loads(r.text)


class SlowBackend:
    """Counts backend calls and takes long enough for threads to overlap."""

    def __init__(self, delay=0.15):
        self.delay, self.calls, self._lock = delay, 0, threading.Lock()

    def complete(self, model, messages, schema, temperature, seed):
        with self._lock:
            self.calls += 1
        time.sleep(self.delay)
        return Completion(f"reply-{messages[0]['content']}", 10, 5, 0.001)


def test_identical_concurrent_requests_make_one_backend_call(tmp_path, schema):
    backend = SlowBackend()
    c = client(tmp_path, backend)
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: c.call("m", MSGS, schema, 0.0, 1), range(8)))
    assert backend.calls == 1 and (c.misses, c.hits) == (1, 7)
    assert {r.text for r in results} == {"reply-move the bed"}
    assert sum(not r.cached for r in results) == 1
    assert c.totals()["calls"] == 1 and c.totals()["cost"] == pytest.approx(0.001)


def test_different_concurrent_requests_all_run_and_are_logged(tmp_path, schema):
    backend = SlowBackend()
    c = client(tmp_path, backend)
    reqs = [[{"role": "user", "content": f"m{i}"}] for i in range(6)]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(6) as pool:
        out = list(pool.map(lambda m: c.call("m", m, schema, 0.0, 1), reqs))
    assert time.perf_counter() - t0 < 6 * backend.delay * 0.7  # they overlapped
    assert [r.text for r in out] == [f"reply-m{i}" for i in range(6)]
    assert backend.calls == 6 and c.totals()["calls"] == 6
    assert c.db.execute("SELECT COUNT(*) FROM cache").fetchone()[0] == 6
