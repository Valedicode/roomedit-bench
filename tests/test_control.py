import csv

import pytest

from c5 import control as ctl
from c5 import secondary as sec
from c5 import stats as st
from tests.test_secondary import log
from tests.test_secondary import row as score_row
from tests.test_stats import row

INFO = {f"d{i}": st.DialogueInfo(f"r{i % 4}", 2) for i in range(8)}


def grid(fails=(), goal_fails=()):
    """Every turn of every condition; ``fails`` (condition, dialogue) fail on physics at turn 1,
    ``goal_fails`` on a goal."""
    return [row(condition=c, dialogue=d, turn=i,
                ok=not (i == 1 and (c, d) in goal_fails),
                physical=not (i == 1 and (c, d) in fails))
            for c in ctl.CONDITIONS for d in INFO for i in range(2)]


def by_quantity(rows):
    return {r.quantity: r for r in rows}


def test_contrasts_of_the_repair_control():
    fails = {("A", d) for d in ("d0", "d1", "d2", "d3")} | {("A+S", "d0")}
    goal_fails = {("A+S", "d1")}
    out = by_quantity(ctl.control_rows(grid(fails, goal_fails), INFO, resamples=200))
    assert out["dialogue success A"].estimate == 0.5
    assert out["dialogue success A+S"].estimate == 0.75
    assert out["A+S - A"].estimate == pytest.approx(0.25)
    assert out["B0 - A+S"].estimate == pytest.approx(0.25)
    assert out["A+C - A+S"].estimate == pytest.approx(0.25)
    # counting goals only, A's physical failures vanish and A+S keeps its goal failure
    assert out["goals only: A+S - A"].estimate == pytest.approx(-1 / 8)
    assert out["A+S - A"].ci_low <= 0.25 <= out["A+S - A"].ci_high
    assert {r.analysis for r in out.values()} == {"exploratory"}


def test_a_missing_control_cell_is_refused():
    rows = [r for r in grid() if not (r["condition"] == "A+S" and r["dialogue_id"] == "d3")]
    with pytest.raises(st.IncompleteRun, match="A\\+S: 1 dialogue-seed pairs missing"):
        ctl.control_rows(rows, INFO, resamples=10)


def test_cli_reads_both_runs(tmp_path):
    rows = grid()
    for name, conds in (("main", st.CONDITIONS), ("repair", ("A+S",))):
        (tmp_path / name).mkdir()
        with (tmp_path / name / "scores.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(r for r in rows if r["condition"] in conds)
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    assert ctl.main([str(tmp_path / "repair"), "--main", str(tmp_path / "main"),
                     "--tasks-dir", str(tasks)]) == 1  # no task files: refused, not guessed


def test_secondary_lists_the_control_after_the_design_conditions():
    rows = [score_row(condition=c) for c in ("A+S", "B", "A")]
    logs = {(c, 1, "d1", 0): log() for c in ("A+S", "B", "A")}
    assert list(sec.run_metrics(rows, logs)) == ["A", "B", "A+S"]
