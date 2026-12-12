import json
import shutil
from pathlib import Path

import pytest

from c5 import export_static as es

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "test-flash"
CELLS = ("deepseek-deepseek-v4-flash-0731__A__s1__bedroom_large_02",
         "deepseek-deepseek-v4-flash-0731__A+C__s1__bedroom_large_02")


@pytest.fixture
def runs_dir(tmp_path):
    run = tmp_path / "runs" / "small"
    run.mkdir(parents=True)
    for c in CELLS:
        shutil.copy(RUN / f"{c}.jsonl", run)
    shutil.copy(RUN / "scores.csv", run)
    return tmp_path / "runs"


def read(path: Path):
    return json.loads(path.read_text("utf-8"))


def test_export_writes_what_the_api_serves(runs_dir, tmp_path):
    out = tmp_path / "data"
    counts = es.export(["small"], ROOT / "tasks", runs_dir, out)
    assert counts == {"tasks": len(read(out / "tasks.json")), "runs": 1, "cells": 2, "scores": 1}
    assert read(out / "health.json")["backend"] == es.STATIC_BACKEND
    assert read(out / "runs.json") == [{"run_id": "small", "cells": 2}]
    assert {c["cell"] for c in read(out / "runs/small/cells.json")} == set(CELLS)
    plus = read(out / "runs/small/cells/deepseek-deepseek-v4-flash-0731__A_plus_C__s1"
                       "__bedroom_large_02.json")
    lines = (RUN / f"{CELLS[1]}.jsonl").read_text("utf-8").splitlines()
    assert len(plus) == len(lines) and plus[0]["condition"] == "A+C"
    scores = read(out / "runs/small/scores/bedroom_large_02.json")
    assert scores and {r["dialogue_id"] for r in scores} == {"bedroom_large_02"}
    assert read(out / "tasks/bedroom_large_02.json")["dialogue"]["id"] == "bedroom_large_02"
    assert not any("gold" in p.name for p in out.rglob("*"))


def test_export_refuses_a_missing_run_and_replaces_old_output(runs_dir, tmp_path):
    out = tmp_path / "data"
    (out / "stale").mkdir(parents=True)
    with pytest.raises(ValueError, match="no logs for run\\(s\\) nope"):
        es.export(["nope"], ROOT / "tasks", runs_dir, out)
    es.export(["small"], ROOT / "tasks", runs_dir, out)
    assert not (out / "stale").exists()
