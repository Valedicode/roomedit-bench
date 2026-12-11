import json
from pathlib import Path

import pytest

from c5 import replay_check, run
from c5.llm import FakeModel, LLMClient

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def recorded(tmp_path, monkeypatch):
    """A small run made with the fake model; returns (run_dir, cache)."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    cache = tmp_path / "cache.sqlite"
    client = LLMClient(FakeModel(), cache)
    run_dir, _ = run.run_experiment(
        client, run.load_tasks(FIXTURES, "dev"), models=["some/model"], conditions=["A", "B"],
        seeds=[1], runs_dir=tmp_path / "runs", run_id="r", split="dev",
    )
    client.db.close()
    return run_dir, cache


def test_a_recorded_run_replays_identically(recorded):
    run_dir, cache = recorded
    before = cache.read_bytes()
    checks = replay_check.check_run(run_dir, FIXTURES, cache, workers=2)
    assert checks and all(c.ok and c.matched == c.turns for c in checks)
    assert cache.read_bytes() == before  # cache-only: nothing written


def test_an_edited_log_line_is_reported(recorded):
    run_dir, cache = recorded
    path = sorted(run_dir.glob("*.jsonl"))[0]
    lines = path.read_text(encoding="utf-8").splitlines()
    log = json.loads(lines[0])
    log["latency"] = log["latency"] + 1.0
    lines[0] = json.dumps(log)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    bad = [c for c in replay_check.check_run(run_dir, FIXTURES, cache) if not c.ok]
    assert [(c.name, c.matched, c.problem) for c in bad] == [(path.name, 0, "turn 0 differs")]


def test_a_reply_missing_from_the_cache_is_reported(recorded, tmp_path):
    run_dir, _ = recorded
    empty = tmp_path / "empty.sqlite"
    LLMClient(FakeModel(), empty).db.close()
    checks = replay_check.check_run(run_dir, FIXTURES, empty)
    assert checks and all(not c.ok and "not cached" in c.problem for c in checks)
