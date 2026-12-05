import csv
import shutil
from pathlib import Path

from c5 import figures as fg
from c5 import stats as st
from tests.test_stats import SAMPLE, grid


def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def setup(tmp_path, fails=()):
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    shutil.copy(SAMPLE, tasks / SAMPLE.name)
    info = st.dialogue_info(tasks)
    rows = grid(info, seeds=(1, 2), fails=fails)
    run = st.load_runs(rows, info)["m"]
    return info, rows, run


def test_every_figure_is_written_with_its_numbers(tmp_path):
    info, rows, run = setup(tmp_path)
    out = tmp_path / "figures"
    pngs = fg.write_figures(run, st.analyse(run, info, resamples=50), info, rows, out,
                            resamples=50)
    assert [p.stem for p in pngs] == list(fg.FIGURES)
    for name in fg.FIGURES:
        for ext in ("png", "pdf", "csv"):
            assert (out / f"{name}.{ext}").stat().st_size > 0


def test_plotted_numbers_match_the_analysis(tmp_path):
    info, rows, run = setup(tmp_path)
    (did,) = info
    fails = {("A", did, 1, 0), ("B0", did, 2, info[did].n_turns - 1)}
    rows = grid(info, seeds=(1, 2), fails=fails)
    run = st.load_runs(rows, info)["m"]
    stats_rows = st.analyse(run, info, resamples=50)
    out = tmp_path / "figures"
    fg.write_figures(run, stats_rows, info, rows, out, resamples=50)
    descriptive = {r.quantity: r.estimate for r in stats_rows if r.analysis == "descriptive"}
    for r in read(out / "success.csv"):
        assert float(r["estimate"]) == round(descriptive[f"{r['measure']} {r['condition']}"], 4)
    confirmatory = {r.quantity: r.estimate for r in stats_rows if r.analysis == "confirmatory"}
    for r in read(out / "contrasts.csv"):
        if r["analysis"] == "confirmatory":
            assert float(r["estimate"]) == round(confirmatory[r["contrast"]], 4)
    # A fails seed 1 at turn 1: half of A's dialogues have failed from the first turn on
    chain = [float(r["value"]) for r in read(out / "per_turn.csv")
             if r["measure"] == "no failed turn so far" and r["condition"] == "A"]
    assert chain == [0.5] * info[did].n_turns
    b0 = [float(r["value"]) for r in read(out / "per_turn.csv")
          if r["measure"] == "no failed turn so far" and r["condition"] == "B0"]
    assert b0 == [1.0] * (info[did].n_turns - 1) + [0.5]
    goals = {r["condition"]: float(r["share"]) for r in read(out / "components.csv")
             if r["component"] == "goals met"}
    n = 2 * info[did].n_turns
    assert goals == {"A": round(1 - 1 / n, 4), "A+C": 1.0, "B0": round(1 - 1 / n, 4), "B": 1.0}


def test_cli_draws_the_figures_only_when_asked(tmp_path, capsys):
    info, rows, _ = setup(tmp_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with (run_dir / "scores.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tasks = ["--tasks-dir", str(tmp_path / "tasks")]
    assert st.main([str(run_dir), *tasks]) == 0
    assert not (run_dir / "figures").exists()
    assert st.main([str(run_dir), *tasks, "--figures"]) == 0
    assert "5 figures written" in capsys.readouterr().out
    assert (run_dir / "figures" / "success.png").exists()
