import csv
import json
from collections import Counter
from pathlib import Path

import pytest

from c5 import human_check as hc
from c5.stats import turn_result
from tests.test_stats import row

ROOT = Path(__file__).resolve().parents[1]


def rows(n_dialogues=6, turns=4):
    """Every condition; in each, turn 0 of every dialogue fails, the rest pass."""
    return [row(condition=c, dialogue=f"d{d}", turn=t, ok=t != 0)
            for c in ("A", "A+C", "B0", "B") for d in range(n_dialogues) for t in range(turns)]


def test_sample_is_seeded_and_balanced_over_condition_and_verdict():
    items = hc.sample(rows(), n=16, seed=7)
    assert [i.item for i in items] == [f"H{k:02d}" for k in range(1, 17)]
    strata = Counter((i.condition, turn_result(i.row).success) for i in items)
    assert set(strata.values()) == {2} and len(strata) == 8
    assert len({(i.condition, i.dialogue, i.seed, i.turn) for i in items}) == 16
    assert [i.row for i in hc.sample(rows(), n=16, seed=7)] == [i.row for i in items]
    assert [i.row for i in hc.sample(rows(), n=16, seed=8)] != [i.row for i in items]


def test_a_small_stratum_runs_out_and_the_others_fill_the_sample():
    data = rows(n_dialogues=1)  # one failing turn per condition
    items = hc.sample(data, n=12, seed=1)
    assert sum(not turn_result(i.row).success for i in items) == 4
    with pytest.raises(ValueError, match="only 16 turns"):
        hc.sample(data, n=17)


def test_evaluator_answers_follow_the_turn_success_rule():
    assert hc.evaluator_answers(row()) == {"q1_instruction": "yes", "q2_earlier": "yes",
                                           "q3_physical": "yes", "q4_overall": "yes"}
    broken = hc.evaluator_answers(row(standing=(0, 2), physical=False))
    assert broken["q2_earlier"] == "no" and broken["q3_physical"] == "no"
    assert broken["q4_overall"] == "no" and broken["q1_instruction"] == "yes"
    assert hc.evaluator_answers(row(standing=(0, 0)))["q2_earlier"] == "na"


def test_cohen_kappa():
    assert hc.cohen_kappa(list("yynn"), list("ynnn")) == pytest.approx(0.5)
    assert hc.cohen_kappa(list("yn"), list("yn")) == 1
    assert hc.cohen_kappa(list("yy"), list("yy")) is None  # chance agreement is total
    assert hc.cohen_kappa([], []) is None


def write_answers(path, answers):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(hc.CSV_HEADER)
        w.writerows(answers)


def test_read_answers_accepts_synonyms_and_refuses_gaps_and_bad_values(tmp_path):
    p = tmp_path / "a.csv"
    write_answers(p, [["H01", "Y", "", "1", "no", "borderline"]])
    assert hc.read_answers(p, ["H01"])["H01"] == {
        "q1_instruction": "yes", "q2_earlier": "na", "q3_physical": "yes", "q4_overall": "no"}
    with pytest.raises(ValueError, match="1 item\\(s\\) not answered"):
        hc.read_answers(p, ["H01", "H02"])
    write_answers(p, [["H01", "maybe", "yes", "", "yes", ""]])
    with pytest.raises(ValueError, match="'maybe' is not yes/no.*q3_physical"):
        hc.read_answers(p, ["H01"])


def test_compare_leaves_na_out_of_the_earlier_question():
    a = {"H01": {q: "yes" for q in hc.QUESTIONS}, "H02": {q: "no" for q in hc.QUESTIONS}}
    b = {"H01": {**a["H01"], "q2_earlier": "na"}, "H02": dict(a["H02"])}
    out = {q: (n, agree) for q, n, agree, _ in hc.compare(a, b, ["H01", "H02"])}
    assert out["q2_earlier"] == (1, 1.0) and out["q4_overall"] == (2, 1.0)


def test_score_draws_the_sample_again_and_writes_agreement(tmp_path):
    run = tmp_path / "run"
    (run / "human_check").mkdir(parents=True)
    data = rows()
    with (run / "scores.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    (run / "human_check" / "manifest.json").write_text(json.dumps({"n": 8, "seed": 3}))
    items = hc.sample(data, 8, 3)
    same, flipped = tmp_path / "same.csv", tmp_path / "flipped.csv"
    write_answers(same, [[i.item, *hc.evaluator_answers(i.row).values(), ""] for i in items])
    write_answers(flipped, [[i.item, "yes", "na", "yes", "yes", ""] for i in items])
    table = hc.score(run, [same, flipped])
    got = {(a, b, q): (n, agree, kappa) for a, b, q, n, agree, kappa in table}
    assert got["evaluator", "same", "q4_overall"] == (8, 1.0, 1.0)
    assert got["evaluator", "flipped", "q4_overall"][1] == 0.5
    assert got["same", "flipped", "q2_earlier"][0] == 0
    assert (run / "human_check" / "agreement.csv").exists()


def test_build_writes_a_blind_sheet_from_a_real_run(tmp_path):
    out = hc.build(ROOT / "runs" / "test-flash", ROOT / "tasks", n=2, out=tmp_path)
    assert (out / "sheet.pdf").stat().st_size > 0
    with (out / "answers_blank.csv").open(encoding="utf-8") as f:
        blank = list(csv.reader(f))
    assert blank == [hc.CSV_HEADER, ["H01", "", "", "", "", ""], ["H02", "", "", "", "", ""]]
    manifest = json.loads((out / "manifest.json").read_text("utf-8"))
    assert (manifest["n"], manifest["seed"]) == (2, hc.SAMPLE_SEED)
    assert not any("key" in p.name for p in out.iterdir())  # no answer key on disk
