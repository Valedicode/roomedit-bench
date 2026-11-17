import json
from pathlib import Path

import pytest

from c5 import agents, run
from c5.llm import FakeModel, LLMClient
from c5.scene import FeedbackRecord

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def task():
    return run.load_tasks(FIXTURES, "dev")[0]


def moved(scene, id, x, z, yaw=None, version=1):
    objs = [o.model_copy(update={"x": x, "z": z, **({"yaw_deg": yaw} if yaw is not None else {})})
            if o.id == id else o for o in scene.objects]
    return scene.model_copy(update={"objects": objs, "version": version})


def render(task, turn=1, scenes=None):
    turns = task.dialogue.turns
    return agents.render_turn(task.room, scenes or [task.scene] * (turn + 1), task.catalogue,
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
    assert "History: " + json.dumps(agents.edit_log([turns[0].text, turns[1].text],
                                                    [task.scene] * 3)) in user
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


def test_edit_log_reports_moves_adds_and_deletes(task):
    s0 = task.scene
    chair = next(o for o in s0.objects if o.id == "chair_1")
    s1 = moved(s0, "chair_1", 3.0, 1.0, 90.0)
    lamp = chair.model_copy(update={"id": "lamp_9", "category": "lamp", "x": 4.0, "z": 3.0})
    s2 = s1.model_copy(update={"objects": [o for o in s1.objects if o.id != "desk_1"] + [lamp],
                               "version": 2})
    log = agents.edit_log(["one", "two"], [s0, s1, s2])
    assert log[0] == {"turn": 1, "instruction": "one", "changes": [
        {"id": "chair_1", "change": "moved",
         "before": {"x": chair.x, "z": chair.z, "yaw_deg": chair.yaw_deg},
         "after": {"x": 3.0, "z": 1.0, "yaw_deg": 90.0}}]}
    assert [(c["id"], c["change"]) for c in log[1]["changes"]] == [
        ("desk_1", "deleted"), ("lamp_9", "added")]
    assert log[1]["changes"][1]["x"] == 4.0 and log[1]["changes"][1]["category"] == "lamp"
    desk = next(o for o in s0.objects if o.id == "desk_1")
    assert log[1]["changes"][0] == {"id": "desk_1", "change": "deleted",
                                    **desk.model_dump(exclude={"id"})}  # enough to re-add it


def test_edit_log_notes_noop_turns_and_checks_lengths(task):
    s0 = task.scene
    s1 = s0.model_copy(update={"version": 1})  # same objects, version bumped
    assert agents.edit_log(["x"], [s0, s1])[0]["changes"] == []
    with pytest.raises(ValueError, match="need 2 scenes"):
        agents.edit_log(["x"], [s0])


def test_history_carries_exact_poses_and_is_the_same_for_every_arm(task):
    s1 = moved(task.scene, "chair_1", 3.1234567, 1.0)
    rendered = render(task, turn=1, scenes=[task.scene, s1])
    assert "3.1234567" in rendered["A"][1]["content"]
    assert all(rendered[c][1] == rendered["A"][1] for c in agents.CONDITIONS)


def test_run_turn_shows_the_model_what_earlier_turns_did(tmp_path, task):
    seen = []

    class Spy(LLMClient):
        def call(self, model, messages, schema, temperature=0.0, seed=0):
            seen.append(messages)
            return super().call(model, messages, schema, temperature, seed)

    s1 = moved(task.scene, "chair_1", 3.0, 1.0, 90.0)
    run.run_turn(Spy(FakeModel(), tmp_path / "c.sqlite"), model="m", condition="B", seed=1,
                 temperature=0.0, task=task, turn_idx=1, scene=s1, history=["first"],
                 past_scenes=[task.scene])
    user = seen[0][1]["content"]
    assert '"instruction": "first"' in user and '"change": "moved"' in user
