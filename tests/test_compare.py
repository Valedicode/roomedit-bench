import csv

from c5 import compare as cmp
from c5 import stats as st


def write_run(path, model, base, h1_low):
    (path / "figures").mkdir(parents=True)
    rows = [st.Row(model, "confirmatory", name, base + 0.1 * k, h1_low + 0.1 * k, 0.5)
            for k, name in enumerate(st.CONTRASTS)]
    rows += [st.Row(model, "confirmatory", h, supported=h != "H3") for h in st.HYPOTHESES]
    rows += [st.Row(model, "sensitivity", "H1: B0 - A", -9.0, -9.0, -9.0)]  # never shown
    st.write_rows(rows, path / "stats.csv")
    with (path / "figures" / "success.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["measure", "condition", "estimate", "ci_low", "ci_high", "n"])
        for k, c in enumerate(st.CONDITIONS):
            w.writerow(["dialogue success", c, 0.2 + 0.1 * k, 0.1 + 0.1 * k, 0.3 + 0.1 * k, 78])
            w.writerow(["turn success", c, 0.9, 0.8, 1.0, 400])


def write_control(path, model):
    path.mkdir()
    rows = [st.Row(model, "exploratory", f"{label}{q}", 0.25, 0.1, 0.4)
            for label in ("", "goals only: ")
            for q in [*(f"dialogue success {c}" for c in (*st.CONDITIONS, "A+S")),
                      *cmp.CONTROL_CONTRASTS]]
    st.write_rows(rows, path / "control.csv")


def test_tables_and_figure_from_two_runs_and_a_control(tmp_path):
    write_run(tmp_path / "one", "deepseek/deepseek-v4-flash-0731", 0.3, 0.1)
    write_run(tmp_path / "two", "other/model", 0.05, -0.05)
    write_control(tmp_path / "rep", "deepseek/deepseek-v4-flash-0731")
    out = tmp_path / "out"
    assert cmp.main([str(tmp_path / "one"), str(tmp_path / "two"), "--control",
                     str(tmp_path / "rep"), "--out", str(out)]) == 0
    contrasts = (out / "contrasts.tex").read_text("utf-8")
    assert "Contrast & DeepSeek V4 Flash & other/model \\\\" in contrasts
    assert "H1 B0 $-$ A & +0.30 [+0.10, +0.50] & +0.05 [$-$0.05, +0.50]" in contrasts
    assert "H3 supported & no & no" in contrasts and "-9" not in contrasts
    success = (out / "success.tex").read_text("utf-8")
    assert "A: Direct & 0.20 [0.10, 0.30] & 0.20 [0.10, 0.30]" in success
    assert "A+S: Direct + snapping & 0.25 [0.10, 0.40] & --" in success
    assert "B0 $-$ A+S" in (out / "control.tex").read_text("utf-8")
    for ext in ("png", "pdf", "csv"):
        assert (out / f"models.{ext}").exists()
    with (out / "models.csv").open(encoding="utf-8") as f:
        plotted = list(csv.DictReader(f))
    assert len(plotted) == 2 * 4 + 1 + 2 * 4  # successes (A+S once) and contrasts


def test_a_control_without_its_main_run_is_refused(tmp_path, capsys):
    write_run(tmp_path / "one", "other/model", 0.3, 0.1)
    write_control(tmp_path / "rep", "deepseek/deepseek-v4-flash-0731")
    assert cmp.main([str(tmp_path / "one"), "--control", str(tmp_path / "rep"),
                     "--out", str(tmp_path / "out")]) == 1
    assert "no main run" in capsys.readouterr().err
