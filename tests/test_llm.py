import json
from types import SimpleNamespace

import pytest

from c5.llm import (
    FakeModel,
    LLMClient,
    OpenRouterBackend,
    cache_key,
    strict_schema,
)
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
    assert seen["extra_body"]["provider"]["require_parameters"] is True


def test_openrouter_requires_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        OpenRouterBackend()


def test_cached_text_is_json_round_trip(tmp_path, schema):
    r = client(tmp_path).call("m", MSGS, schema, 0.0, 3)
    json.loads(r.text)
