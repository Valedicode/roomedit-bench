import json
from pathlib import Path

import pytest

from c5 import agents, run
from c5.scene import FeedbackRecord

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def task():
    return run.load_tasks(FIXTURES, "dev")[0]


def render(task, turn=1):
    turns = task.dialogue.turns
    return agents.render_turn(task.room, task.scene, task.catalogue,
                              [t.text for t in turns[:turn]], turns[turn].text)


SCHEMAS = {c: run.schema_model_for(c).__name__ for c in agents.CONDITIONS}


def test_default_prompts_identical_in_all_conditions(task):
    rendered = render(task)
    assert all(rendered[c] == rendered["A"] for c in agents.CONDITIONS)


def test_filled_format_blocks_are_the_only_arm_difference(task, monkeypatch):
    monkeypatch.setitem(agents.FORMAT, "direct", "DIRECT FORMAT")
    monkeypatch.setitem(agents.FORMAT, "typed", "TYPED FORMAT")
    r = render(task)
    assert r["A"] == r["A+C"] and r["B0"] == r["B"]  # feedback never changes the prompt
    assert r["A"][1] == r["B"][1]  # user message (scene, history, instruction) identical
    a_sys, b_sys = r["A"][0]["content"], r["B"][0]["content"]
    assert a_sys.replace("DIRECT FORMAT", "") == b_sys.replace("TYPED FORMAT", "")


def test_context_serialises_everything_the_model_needs(task):
    user = render(task, turn=2)["A"][1]["content"]
    turns = task.dialogue.turns
    assert task.scene.model_dump_json() in user and task.room.model_dump_json() in user
    assert "Earlier instructions: " + json.dumps([turns[0].text, turns[1].text]) in user
    assert user.endswith(f"Instruction: {turns[2].text}")
    assert '"category": "lamp"' in user  # catalogue is shown to both arms


def test_parity_report_shows_only_the_schema_by_default(task):
    report = agents.parity_report(render(task), SCHEMAS)
    assert report.count("identical prompt") == 3
    assert report.count("output schema: PosePatch -> TypedAction") == 2


def test_parity_report_lists_a_format_difference(task, monkeypatch):
    monkeypatch.setitem(agents.FORMAT, "typed", "TYPED FORMAT")
    report = agents.parity_report(render(task), SCHEMAS)
    assert "A+C vs A: identical prompt" in report
    assert "B vs A: prompt differs" in report and "+TYPED FORMAT" in report


def test_retry_messages():
    rec = FeedbackRecord(status="unsatisfied", source="collision", matched_ids=["a", "b"],
                         failure_mode="overlap", repair_hint="separate them")
    msg = agents.checker_retry_message([rec])
    assert msg["role"] == "user" and json.dumps([rec.model_dump(mode="json")]) in msg["content"]
    assert "boom" in agents.schema_repair_message("boom")["content"]


def test_parity_cli(capsys):
    assert agents.main(["parity", str(FIXTURES / "sample.task.json"), "--turn", "1"]) == 0
    out = capsys.readouterr().out
    assert "B vs A: identical prompt" in out and "placeholder wording" in out
