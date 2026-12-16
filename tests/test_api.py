import csv
import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from c5.api import create_app, read_logs
from c5.llm import FakeModel, LLMClient
from c5.run import cell_id, read_completed, run_cell
from c5.scene import Task

SAMPLE = Path(__file__).parent / "fixtures" / "sample.task.json"
MODEL = "deepseek/deepseek-v4-flash-0731"


@pytest.fixture
def task():
    return Task.model_validate_json(SAMPLE.read_text("utf-8"))


@pytest.fixture
def dirs(tmp_path, task):
    tasks, runs = tmp_path / "tasks", tmp_path / "runs"
    tasks.mkdir()
    shutil.copy(SAMPLE, tasks / SAMPLE.name)
    run_cell(LLMClient(FakeModel(), ":memory:"), runs / "pilot", model=MODEL, condition="B",
             seed=1, task=task, temperature=None) if (runs / "pilot").mkdir(parents=True) is None \
        else None
    return tasks, runs


def api(dirs, backend=None):
    tasks, runs = dirs
    factory = lambda: (LLMClient(backend or FakeModel(), ":memory:"), "fake")  # noqa: E731
    return TestClient(create_app(tasks, runs, factory))


def test_tasks_are_listed_without_gold(dirs, task):
    c = api(dirs)
    assert c.get("/api/health").json()["tasks"] == 1
    [summary] = c.get("/api/tasks").json()
    assert summary == {"dialogue_id": task.dialogue.id, "room_id": task.room.id,
                       "split": task.dialogue.split, "n_turns": len(task.dialogue.turns)}
    body = c.get(f"/api/tasks/{task.dialogue.id}").json()
    assert set(body) == {"room", "scene", "dialogue", "catalogue"}
    assert c.get("/api/tasks/nope").status_code == 404


def test_replay_reads_recorded_cells(dirs, task):
    c = api(dirs)
    assert c.get("/api/runs").json() == [{"run_id": "pilot", "cells": 1}]
    [cell] = c.get("/api/runs/pilot/cells").json()
    assert cell == {"cell": cell_id(MODEL, "B", 1, task.dialogue.id), "model": cell["model"],
                    "condition": "B", "seed": 1, "dialogue_id": task.dialogue.id,
                    "turns": len(task.dialogue.turns)}
    logs = c.get(f"/api/runs/pilot/cells/{cell['cell']}").json()
    assert [log["turn_idx"] for log in logs] == list(range(len(task.dialogue.turns)))
    for bad in ("/api/runs/..%2Ftasks/cells", "/api/runs/nope/cells",
                "/api/runs/pilot/cells/nope"):
        assert c.get(bad).status_code == 404


def test_replay_never_rewrites_a_log_that_is_being_written(dirs, task):
    path = dirs[1] / "pilot" / f"{cell_id(MODEL, 'B', 1, task.dialogue.id)}.jsonl"
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write('{"dialogue_id": "half a li')  # a running experiment mid-append
    before = path.read_bytes()
    assert len(read_logs(path)) == len(task.dialogue.turns)
    assert path.read_bytes() == before
    assert len(read_completed(path)) == len(task.dialogue.turns)  # the runner's reader, by
    assert path.read_bytes() != before                             # contrast, truncates it


def test_scores_are_served_when_the_run_is_scored(dirs, task):
    c = api(dirs)
    assert c.get("/api/runs/pilot/scores").json() == []
    with (dirs[1] / "pilot" / "scores.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dialogue_id", "turn_idx", "all_goal"])
        w.writeheader()
        w.writerows([{"dialogue_id": task.dialogue.id, "turn_idx": 0, "all_goal": 1},
                     {"dialogue_id": "other", "turn_idx": 0, "all_goal": 0}])
    rows = c.get("/api/runs/pilot/scores", params={"dialogue_id": task.dialogue.id}).json()
    assert rows == [{"dialogue_id": task.dialogue.id, "turn_idx": "0", "all_goal": "1"}]


@pytest.mark.parametrize("condition", ["A", "A+C", "B0", "B"])
def test_a_live_turn_is_the_experiment_turn(dirs, task, condition, tmp_path):
    # typing the dialogue's own instructions gives exactly what the runner records
    (tmp_path / "ref").mkdir()
    run_cell(LLMClient(FakeModel(), ":memory:"), tmp_path / "ref", model=MODEL,
             condition=condition, seed=2, task=task, temperature=None)
    ref = read_logs(tmp_path / "ref" / f"{cell_id(MODEL, condition, 2, task.dialogue.id)}.jsonl")
    c = api(dirs)
    s = c.post("/api/live", json={"dialogue_id": task.dialogue.id, "condition": condition,
                                  "seed": 2}).json()
    assert s["model"] == MODEL and s["turns"] == [] and len(s["scenes"]) == 1
    for turn, expected in zip(task.dialogue.turns, ref, strict=True):
        log = c.post(f"/api/live/{s['session_id']}/turns", json={"text": turn.text}).json()
        want = expected.model_dump(mode="json", exclude={"latency": True, "attempts": {
            "__all__": {"latency"}}})
        for a in log["attempts"]:
            del a["latency"]  # wall clock
        for k in ("attempts", "committed", "scene_after", "condition", "seed", "tokens"):
            assert log[k] == want[k], k
    state = c.get(f"/api/live/{s['session_id']}").json()
    assert len(state["turns"]) == len(ref) and len(state["scenes"]) == len(ref) + 1


def test_live_requests_are_validated(dirs, task):
    c = api(dirs)
    start = {"dialogue_id": task.dialogue.id}
    assert c.post("/api/live", json={**start, "condition": "C"}).status_code == 422
    assert c.post("/api/live", json={**start, "model": "nope"}).status_code == 422
    assert c.post("/api/live", json={"dialogue_id": "nope"}).status_code == 404
    sid = c.post("/api/live", json=start).json()["session_id"]
    assert c.post(f"/api/live/{sid}/turns", json={"text": ""}).status_code == 422
    assert c.post(f"/api/live/{sid}/turns", json={"text": "x" * 501}).status_code == 422
    assert c.post("/api/live/nope/turns", json={"text": "hi"}).status_code == 404


def test_a_failed_model_call_leaves_the_session_unchanged(dirs, task):
    class Down:
        def complete(self, *a, **k):
            raise RuntimeError("provider unavailable")

    c = api(dirs, backend=Down())
    sid = c.post("/api/live", json={"dialogue_id": task.dialogue.id}).json()["session_id"]
    r = c.post(f"/api/live/{sid}/turns", json={"text": "move the chair"})
    assert r.status_code == 502 and "provider unavailable" in r.json()["detail"]
    state = c.get(f"/api/live/{sid}").json()
    assert state["turns"] == [] and len(state["scenes"]) == 1


SANDBOX = {"id": "mine", "width": 5.0, "depth": 4.0,
           "doors": [{"id": "door_1", "wall": "south", "offset": 2.5, "width": 0.9}]}


def test_the_full_catalogue_covers_every_category_of_the_task_set(dirs, task):
    cat = api(dirs).get("/api/catalogue").json()
    by = {e["category"]: (e["width"], e["depth"]) for e in cat}
    used = {e.category for e in task.catalogue} | {b.category for b in task.scene.objects}
    assert set(by) == used
    for e in task.catalogue:  # the catalogue size wins over sizes seen in scenes
        assert by[e.category] == (e.width, e.depth)


def test_a_sandbox_starts_empty_and_can_add_any_category(dirs):
    catalogue = api(dirs).get("/api/catalogue").json()
    sofa = catalogue[0]
    add = json.dumps({"actions": [{"op": "add", "obj": f"{sofa['category']}_1",
                                   "category": sofa["category"], "relation": None,
                                   "anchor": None, "amount": None}]})
    c = api(dirs, backend=FakeModel([add]))
    s = c.post("/api/live", json={"room": SANDBOX, "condition": "B0"}).json()
    assert s["room"]["id"] == "sandbox" and s["room"]["doors"] == SANDBOX["doors"]
    assert s["scenes"][0]["objects"] == [] and s["catalogue"] == catalogue
    log = c.post(f"/api/live/{s['session_id']}/turns", json={"text": "add one"}).json()
    [obj] = log["scene_after"]["objects"]
    assert {k: obj[k] for k in ("category", "width", "depth")} == sofa


def test_a_task_session_can_use_the_full_catalogue(dirs, task):
    c = api(dirs)
    own = c.post("/api/live", json={"dialogue_id": task.dialogue.id}).json()["catalogue"]
    full = c.post("/api/live", json={"dialogue_id": task.dialogue.id,
                                     "full_catalogue": True}).json()["catalogue"]
    assert len(own) == len(task.catalogue) and len(full) == len(c.get("/api/catalogue").json())


@pytest.mark.parametrize("body", [
    {},  # neither a task nor a room
    {"dialogue_id": "fx", "room": SANDBOX},  # both
    {"room": {**SANDBOX, "width": 1.0}},  # too small
    {"room": {**SANDBOX, "depth": 20.0}},  # too large
    {"room": {**SANDBOX, "doors": [{"id": "d", "wall": "east", "offset": 3.8, "width": 0.9}]}},
    {"room": {**SANDBOX, "doors": [SANDBOX["doors"][0], SANDBOX["doors"][0]]}},
])
def test_bad_sandbox_rooms_are_refused(dirs, body):
    assert api(dirs).post("/api/live", json=body).status_code == 422
