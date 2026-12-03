import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from c5 import stats as st

SAMPLE = Path(__file__).parent / "fixtures" / "sample.task.json"


def row(model="m", condition="A", seed=1, dialogue="d1", turn=0, turn_type="simple", ok=True,
        physical=True, standing=(1, 1), non_targets="", unintended=""):
    return {"model": model, "condition": condition, "seed": str(seed), "dialogue_id": dialogue,
            "turn_idx": str(turn), "turn_type": turn_type, "all_goal": "1" if ok else "0",
            "physical_ok": "1" if physical else "0", "standing_kept": str(standing[0]),
            "standing_total": str(standing[1]), "non_targets": non_targets,
            "unintended": unintended}


def grid(info, seeds=(1,), fails=(), types=None, model="m"):
    """Every cell of every condition; ``fails`` lists (condition, dialogue, seed, turn)."""
    return [row(model, c, s, d, i, (types or {}).get((d, i), "simple"),
                ok=(c, d, s, i) not in fails)
            for c in st.CONDITIONS for d, inf in info.items() for s in seeds
            for i in range(inf.n_turns)]


def by_quantity(rows, analysis):
    return {r.quantity: r for r in rows if r.analysis == analysis}


def test_turn_success_needs_goals_physical_validity_and_standing_constraints():
    assert st.turn_result(row()).success
    assert not st.turn_result(row(ok=False)).success
    assert not st.turn_result(row(physical=False)).success
    assert not st.turn_result(row(standing=(1, 2))).success
    assert st.turn_result(row(non_targets="4", unintended="1")).ucr == 0.25
    assert st.turn_result(row(non_targets="0", unintended="0")).ucr is None
    assert st.turn_result(row()).ucr is None  # undo turns have no non-targets


def test_dialogue_success_is_a_chain_averaged_over_seeds():
    info = {"d1": st.DialogueInfo("r1", 2)}
    run = st.load_runs(grid(info, seeds=(1, 2), fails={("A", "d1", 2, 1)}), info)["m"]
    assert run.seeds == (1, 2)
    assert run.dialogue_success("A", "d1") == 0.5
    assert run.dialogue_success("B", "d1") == 1.0
    assert run.turn_success("A", "d1", 1) == 0.5


def test_contrasts_and_decision_rule():
    # A fails every dialogue, the other three conditions succeed: H1 and H3 hold, H2 does not
    # (feedback does not help the typed format)
    info = {f"d{i}": st.DialogueInfo(f"r{i % 6}", 1) for i in range(12)}
    fails = {("A", d, 1, 0) for d in info}
    rows = st.analyse(st.load_runs(grid(info, fails=fails), info)["m"], info, resamples=500)
    conf = by_quantity(rows, "confirmatory")
    assert conf["H1: B0 - A"].estimate == 1.0 and conf["H2: B - B0"].estimate == 0.0
    assert conf["H3: (A+C - A) - (B - B0)"].estimate == 1.0
    assert conf["H1: B0 - A"].n == 12 and conf["H1: B0 - A"].n_rooms == 6
    assert (conf["H1"].supported, conf["H2"].supported, conf["H3"].supported) == (
        True, False, True)
    desc = by_quantity(rows, "descriptive")
    assert desc["dialogue success A"].estimate == 0.0
    assert desc["dialogue success A+C"].estimate == 1.0


def test_bootstrap_resamples_rooms_not_dialogues():
    # ten dialogues in one room gain 1, one dialogue in another gains 0: drawing rooms, a
    # quarter of the resamples hold only the second room, so the interval reaches 0
    rooms = ["r1"] * 10 + ["r2"]
    means = st.Bootstrap(rooms, 4000, seed=1).means([1.0] * 10 + [0.0], rooms)
    assert set(np.round(means, 6)) <= {0.0, 1.0, round(10 / 11, 6)}
    assert st.interval(means) == (0.0, 1.0)


def test_bootstrap_is_seeded():
    rooms = ["a", "b", "c", "c"]
    values = [0.0, 1.0, 0.5, 1.0]
    first = st.Bootstrap(rooms, 300, seed=1130).means(values, rooms)
    assert np.array_equal(first, st.Bootstrap(rooms, 300, seed=1130).means(values, rooms))
    assert not np.array_equal(first, st.Bootstrap(rooms, 300, seed=7).means(values, rooms))


def test_incomplete_and_unpaired_runs_are_refused():
    info = {"d1": st.DialogueInfo("r1", 2), "d2": st.DialogueInfo("r2", 1)}
    rows = grid(info, seeds=(1, 2))
    with pytest.raises(st.IncompleteRun, match="1 of 2 turns scored"):
        st.load_runs([r for r in rows if not (r["condition"] == "B" and r["dialogue_id"] == "d1"
                                              and r["seed"] == "2" and r["turn_idx"] == "1")],
                     info)
    with pytest.raises(st.IncompleteRun) as e:
        st.load_runs([r for r in rows if not (r["condition"] == "B0" and r["seed"] == "2")],
                     info)
    assert any("B0: 2 dialogue-seed pair(s)" in p for p in e.value.problems)
    with pytest.raises(st.IncompleteRun, match="no task file"):
        st.load_runs([*rows, row(dialogue="unknown")], info)
    with pytest.raises(st.IncompleteRun, match="appears twice"):
        st.load_runs([*rows, rows[0]], info)
    with pytest.raises(st.IncompleteRun, match="same seeds"):
        st.load_runs([r for r in rows if not (r["dialogue_id"] == "d2" and r["seed"] == "2")],
                     info)


def test_sensitivity_leaves_out_the_hindsight_dialogues():
    info = {"d1": st.DialogueInfo("r1", 1), "kids_room_06": st.DialogueInfo("r2", 1)}
    run = st.load_runs(grid(info, fails={("A", "kids_room_06", 1, 0)}), info)["m"]
    rows = st.analyse(run, info, resamples=200)
    assert by_quantity(rows, "confirmatory")["H1: B0 - A"].estimate == 0.5
    sens = by_quantity(rows, "sensitivity")["H1: B0 - A"]
    assert sens.estimate == 0.0 and sens.n == 1
    assert "1 hindsight" in sens.note


def test_mcnemar_exact():
    assert st.mcnemar_exact(0, 0) == 1.0
    assert st.mcnemar_exact(5, 0) == pytest.approx(0.0625)
    assert st.mcnemar_exact(1, 9) == pytest.approx(2 * 11 / 1024)
    assert st.mcnemar_exact(2, 7) == st.mcnemar_exact(7, 2)
    assert st.mcnemar_exact(3, 3) == 1.0


def test_mcnemar_counts_discordant_dialogues_per_seed():
    info = {f"d{i}": st.DialogueInfo("r1", 1) for i in range(3)}
    fails = {("A", "d0", 1, 0), ("A", "d1", 1, 0), ("B0", "d2", 1, 0)}
    rows = st.analyse(st.load_runs(grid(info, fails=fails), info)["m"], info, resamples=50)
    mc = by_quantity(rows, "exploratory")["McNemar: B0 vs A"]
    assert (mc.seed, mc.n01, mc.n10) == (1, 2, 1)


def test_h4_compares_the_typed_gain_on_correction_undo_and_reference_turns():
    info = {"d1": st.DialogueInfo("r1", 2), "d2": st.DialogueInfo("r2", 2)}
    types = {("d1", 0): "correction", ("d1", 1): "simple", ("d2", 0): "simple",
             ("d2", 1): "undo"}
    rows = grid(info, fails={("A", "d1", 1, 0)}, types=types)
    for r in rows:  # A changes one of four non-targets on d1 turn 1; B0 changes none
        if r["dialogue_id"] == "d1" and r["turn_idx"] == "1" and r["condition"] in ("A", "B0"):
            r["non_targets"], r["unintended"] = "4", "1" if r["condition"] == "A" else "0"
    out = by_quantity(st.analyse(st.load_runs(rows, info)["m"], info, resamples=200),
                      "exploratory")
    assert out["H4: B0 - A turn success on correction, undo and reference turns"].estimate == 0.5
    assert out["H4: B0 - A turn success on other turns"].estimate == 0.0
    assert out["H4: (B0 - A) on correction, undo and reference turns minus on other turns"
               ].estimate == 0.5
    ucr = out["H4: UCR(A) - UCR(B0)"]
    assert ucr.estimate == 0.25 and ucr.n == 1


def test_cli_writes_the_table_and_refuses_an_incomplete_run(tmp_path, capsys):
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    shutil.copy(SAMPLE, tasks / SAMPLE.name)
    task = json.loads(SAMPLE.read_text("utf-8"))
    info = st.dialogue_info(tasks)
    did = task["dialogue"]["id"]
    assert info == {did: st.DialogueInfo(task["room"]["id"], len(task["dialogue"]["turns"]))}
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    rows = grid(info, seeds=(1, 2))
    with (run_dir / "scores.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    assert st.main([str(run_dir), "--tasks-dir", str(tasks)]) == 0
    out = capsys.readouterr().out
    assert "supported: H1 no, H2 no, H3 no" in out
    with (run_dir / "stats.csv").open(encoding="utf-8") as f:
        table = list(csv.DictReader(f))
    assert {r["analysis"] for r in table} == {"descriptive", "confirmatory", "sensitivity",
                                              "exploratory"}
    with (run_dir / "scores.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows[1:])
    assert st.main([str(run_dir), "--tasks-dir", str(tasks)]) == 1
    assert "not analysed" in capsys.readouterr().out
