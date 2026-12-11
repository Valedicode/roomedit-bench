import csv
import json

import pytest

from c5 import secondary as sec


def row(condition="A", seed=1, dialogue="d1", turn=0, turn_type="simple", goals=(2, 2),
        standing=(0, 0), physical=True, collisions=0, oob=0, doors=0, non_targets="4",
        unintended="0", displacement="0.0", reference="", cost=0.001, latency=2.0):
    return {"model": "m", "condition": condition, "seed": str(seed), "dialogue_id": dialogue,
            "turn_idx": str(turn), "turn_type": turn_type, "goals_met": str(goals[0]),
            "goals_total": str(goals[1]), "all_goal": "1" if goals[0] == goals[1] else "0",
            "standing_kept": str(standing[0]), "standing_total": str(standing[1]),
            "physical_ok": "1" if physical else "0", "collisions": str(collisions),
            "out_of_bounds": str(oob), "doors_blocked": str(doors), "non_targets": non_targets,
            "unintended": unintended, "untargeted_displacement": displacement,
            "reference_correct": reference, "cost": str(cost), "latency": str(latency)}


def log(calls=1, bad=0, committed=0, prompt=100, completion=50):
    return sec.LogTurn(calls, bad, committed, prompt, completion)


def by_name(metrics):
    return {m.name: m for m in metrics}


def test_definitions_on_a_two_turn_cell_and_a_one_turn_cell():
    rows = [
        # cell 1: turn 0 succeeds after a retry, turn 1 fails (one goal missed, a collision)
        row(turn=0, goals=(2, 2), unintended="1", displacement="0.2", reference="1",
            turn_type="reference"),
        row(turn=1, goals=(1, 2), standing=(1, 2), physical=False, collisions=1),
        # cell 2 (seed 2): one turn that fails only on a standing constraint
        row(seed=2, goals=(1, 1), standing=(2, 3), non_targets="", unintended="",
            displacement=""),
    ]
    logs = {
        ("A", 1, "d1", 0): log(calls=2, committed=1),
        ("A", 1, "d1", 1): log(calls=2, bad=1, committed=None),
        ("A", 2, "d1", 0): log(),
    }
    m = by_name(sec.condition_metrics(rows, logs))
    assert m["all_goal"].value == pytest.approx(2 / 3)
    assert m["gf"].value == pytest.approx((1 + 0.5 + 1) / 3)
    assert m["pr"].value == pytest.approx((0.5 + 2 / 3) / 2)
    assert m["ucr"].value == pytest.approx((0.25 + 0) / 2)
    assert m["untargeted_displacement_m"].value == pytest.approx(0.1)
    # final turns: cell 1 turn 1 (1/2) and cell 2 turn 0 (2/3)
    assert (m["retention_final"].value, m["retention_final"].count) == (pytest.approx(0.6), "3/5")
    assert m["invalid_any"].value == m["invalid_collision"].value == pytest.approx(1 / 3)
    assert m["invalid_door"].value == 0
    assert (m["reference_accuracy"].value, m["reference_accuracy"].count) == (1.0, "1 turns")
    # cell 1 succeeds once before failing, cell 2 fails at once
    assert m["turns_to_first_failure"].value == pytest.approx(0.5)
    assert (m["calls_to_success"].value, m["calls_to_success"].count) == (2.0, "1 turns")
    assert m["parse_failure_rate"].value == pytest.approx(1 / 5)
    assert m["no_op_turns"].value == pytest.approx(1 / 3)
    assert m["calls_per_turn"].value == pytest.approx(5 / 3)
    assert m["cost_usd_total"].value == pytest.approx(0.003)


def test_turns_to_first_failure_counts_every_turn_of_a_successful_dialogue():
    rows = [row(turn=i) for i in range(3)]
    logs = {("A", 1, "d1", i): log() for i in range(3)}
    assert by_name(sec.condition_metrics(rows, logs))["turns_to_first_failure"].value == 3


def test_cli_writes_csv_and_tex_per_condition(tmp_path):
    rows = [row(condition=c) for c in ("A", "B")]
    with (tmp_path / "scores.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for c in ("A", "B"):
        line = {"condition": c, "seed": 1, "dialogue_id": "d1", "turn_idx": 0, "committed": 0,
                "attempts": [{"schema_valid": True}], "tokens": {"prompt": 10, "completion": 5}}
        (tmp_path / f"m__{c}__s1__d1.jsonl").write_text(json.dumps(line) + "\n", "utf-8")
    assert sec.main([str(tmp_path)]) == 0
    with (tmp_path / "secondary.csv").open(encoding="utf-8") as f:
        out = list(csv.DictReader(f))
    assert {r["condition"] for r in out} == {"A", "B"}
    assert {r["metric"]: r["value"] for r in out if r["condition"] == "B"}["all_goal"] == "1"
    tex = (tmp_path / "secondary.tex").read_text("utf-8")
    assert "Metric & A & B \\\\" in tex and "\\bottomrule" in tex


def test_cli_refuses_scores_without_logs(tmp_path, capsys):
    with (tmp_path / "scores.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row()))
        w.writeheader()
        w.writerow(row())
    assert sec.main([str(tmp_path)]) == 1
    assert "no log line" in capsys.readouterr().err
