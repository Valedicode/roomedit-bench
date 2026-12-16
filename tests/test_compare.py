import csv
import json
from pathlib import Path

from c5 import compare as cmp
from c5 import stats as st

ROOT = Path(__file__).resolve().parents[1]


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
    assert "Supported & H1, H2 & H1, H2 \\\\" in contrasts and "-9" not in contrasts
    success = (out / "success.tex").read_text("utf-8")
    assert "A: Direct & 0.20 [0.10, 0.30] & 0.20 [0.10, 0.30]" in success
    assert "A+S: Direct + snapping & 0.25 [0.10, 0.40] & --" in success
    assert "B0 $-$ A+S" in (out / "control.tex").read_text("utf-8")
    for ext in ("png", "pdf", "csv"):
        assert (out / f"models.{ext}").exists()
    with (out / "models.csv").open(encoding="utf-8") as f:
        plotted = list(csv.DictReader(f))
    # successes (A+S once), contrasts, and the control's goals-only tick of A+S
    assert len(plotted) == 2 * 4 + 1 + 2 * 4 + 1
    assert [r["quantity"] for r in plotted if r["panel"] == "goals-only success"] == ["A+S"]


def test_the_figure_marks_success_on_goals_alone(tmp_path):
    model = "deepseek/deepseek-v4-flash-0731"
    write_run(tmp_path / "one", model, 0.3, 0.1)
    rows = [st.Row(model, "exploratory", f"{cmp.GOALS_ONLY}{c}", 0.6 + 0.05 * k)
            for k, c in enumerate(st.CONDITIONS)]
    rows += [st.Row(model, "exploratory", "goals only: H1: B0 - A", 0.1, -0.05, 0.2)]
    st.write_rows(rows, tmp_path / "one" / "explore.csv")
    out = tmp_path / "out"
    assert cmp.main([str(tmp_path / "one"), "--out", str(out)]) == 0
    with (out / "models.csv").open(encoding="utf-8") as f:
        ticks = [(r["quantity"], r["estimate"], r["ci_low"]) for r in csv.DictReader(f)
                 if r["panel"] == "goals-only success"]
    assert ticks == [("A", "0.6000", ""), ("A+C", "0.6500", ""), ("B0", "0.7000", ""),
                     ("B", "0.7500", "")]


def test_the_decision_row_names_the_supported_hypotheses():
    est = cmp.Estimate(0.1, -0.1, 0.3)
    none = cmp.ModelResult("other/model", {}, dict.fromkeys(st.CONTRASTS, est),
                           dict.fromkeys(st.HYPOTHESES, False), {})
    some = cmp.ModelResult("other/model", {}, dict.fromkeys(st.CONTRASTS, est),
                           {"H1": False, "H2": True, "H3": True}, {})
    assert "Supported & none & H2, H3 \\\\" in cmp.contrasts_table([none, some])


def test_the_legend_names_the_models_the_control_was_run_for():
    est = cmp.Estimate(0.5, 0.4, 0.6)
    flash = cmp.ModelResult("deepseek/deepseek-v4-flash-0731", {"A+S": est}, {}, {}, {})
    ember = cmp.ModelResult("meta/muse-ember", {"A": est}, {}, {}, {})
    assert cmp._control_label([flash, ember]) == "A+S: Direct + snapping (DeepSeek only)"
    assert cmp._control_label([flash]) == "A+S: Direct + snapping"


def test_a_control_without_its_main_run_is_refused(tmp_path, capsys):
    write_run(tmp_path / "one", "other/model", 0.3, 0.1)
    write_control(tmp_path / "rep", "deepseek/deepseek-v4-flash-0731")
    assert cmp.main([str(tmp_path / "one"), "--control", str(tmp_path / "rep"),
                     "--out", str(tmp_path / "out")]) == 1
    assert "no main run" in capsys.readouterr().err


def write_extras(path, model, p=0.004):
    rows = [st.Row(model, "exploratory", f"{prefix}: {c}", 0.1, -0.05, 0.2)
            for prefix in ("collision > 0 cm", "collision > 10 cm", "goals only", "room level")
            for c in st.CONTRASTS]
    rows = [r if not r.quantity.startswith("room level") else
            st.Row(r.model, r.analysis, r.quantity, r.estimate, r.ci_low, r.ci_high, p_value=p)
            for r in rows]
    st.write_rows(rows, path / "explore.csv")
    (path / "manifest.json").write_text(json.dumps({"config": {
        "provider": {model: "deepinfra/fp8"}, "seeds": [1, 2, 3], "temperature": None}}))
    with (path / "scores.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["condition", "seed", "dialogue_id", "turn_type", "attempts", "cost"])
        w.writerow(["A", 1, "bedroom_large_02", "simple", 1, 0.5])
        w.writerow(["A", 1, "bedroom_large_02", "undo", 2, 0.25])
        w.writerow(["A", 2, "bedroom_large_02", "simple", 1, 0.25])
        w.writerow(["B", 1, "dining_large_02", "add", 1, 0.0])


def test_robustness_settings_and_dataset_tables(tmp_path):
    model = "deepseek/deepseek-v4-flash-0731"
    write_run(tmp_path / "one", model, 0.3, 0.1)
    write_extras(tmp_path / "one", model)
    out = tmp_path / "out"
    assert cmp.main([str(tmp_path / "one"), "--tasks-dir", str(ROOT / "tasks"),
                     "--out", str(out)]) == 0
    robust = (out / "robustness.tex").read_text("utf-8")
    assert "\\multicolumn{5}{l}{\\textit{DeepSeek V4 Flash}}" in robust
    assert "Confirmatory (2 cm) & +0.30 [+0.10, +0.50]" in robust
    assert "Goals only & +0.10 [$-$0.05, +0.20]" in robust
    assert "Room-level sign-flip $p$ & 0.004 & 0.004 & 0.004 & 0.004" in robust
    settings = (out / "settings.tex").read_text("utf-8")
    assert ("DeepSeek V4 Flash & \\texttt{deepseek/deepseek-v4-flash-0731} & "
            "\\texttt{deepinfra/fp8} & 3 & provider default & yes & 5 & 1.00") in settings
    dataset = (out / "dataset.tex").read_text("utf-8")
    assert "simple & 1 & 0.50" in dataset and "undo & 1 & 0.50" in dataset
    assert "\nadd &" not in dataset  # another condition: not counted twice
    assert "dialogues & 1 & --" in dataset and "rooms & 1 & --" in dataset


def test_every_table_is_a_three_line_table(tmp_path):
    for name, model in (("one", "deepseek/deepseek-v4-flash-0731"), ("two", "other/model")):
        write_run(tmp_path / name, model, 0.3, 0.1)
        write_extras(tmp_path / name, model)
    write_control(tmp_path / "rep", "deepseek/deepseek-v4-flash-0731")
    out = tmp_path / "out"
    assert cmp.main([str(tmp_path / "one"), str(tmp_path / "two"), "--control",
                     str(tmp_path / "rep"), "--tasks-dir", str(ROOT / "tasks"),
                     "--out", str(out)]) == 0
    tables = {t.name: t.read_text("utf-8") for t in out.glob("*.tex")}
    assert {"robustness.tex", "dataset.tex", "success.tex"} <= set(tables)
    for name, text in tables.items():
        rules = [text.count(r) for r in ("\\toprule", "\\midrule", "\\bottomrule")]
        assert rules == [1, 1, 1], name
    assert tables["robustness.tex"].count("\\addlinespace") == 1  # between the two models


def test_runs_without_robustness_checks_get_no_robustness_table(tmp_path):
    write_run(tmp_path / "one", "other/model", 0.3, 0.1)
    write_extras(tmp_path / "one", "other/model")
    (tmp_path / "one" / "explore.csv").unlink()
    out = tmp_path / "out"
    assert cmp.main([str(tmp_path / "one"), "--out", str(out)]) == 0
    assert not (out / "robustness.tex").exists() and not (out / "dataset.tex").exists()
    assert "other/model" in (out / "settings.tex").read_text("utf-8")


def test_exploratory_table_of_sensitivity_h4_and_mcnemar(tmp_path):
    model = "deepseek/deepseek-v4-flash-0731"
    write_run(tmp_path / "one", model, 0.3, 0.1)
    rows = [st.Row(model, "confirmatory", name, 0.3, 0.1, 0.5) for name in st.CONTRASTS]
    rows += [st.Row(model, "confirmatory", h, supported=True) for h in st.HYPOTHESES]
    rows += [st.Row(model, "sensitivity", name, 0.2, 0.05, 0.35, n=74) for name in st.CONTRASTS]
    rows += [st.Row(model, "exploratory", q, 0.0004 if "UCR" in q else 0.14, -0.001, 0.2)
             for q, _ in cmp.H4]
    rows += [st.Row(model, "exploratory", c, seed=s, p_value=p)
             for c in cmp.MCNEMAR for s, p in ((1, 0.00001), (2, 0.031), (3, 1.0))]
    st.write_rows(rows, tmp_path / "one" / "stats.csv")
    out = tmp_path / "out"
    assert cmp.main([str(tmp_path / "one"), "--out", str(out)]) == 0
    table = (out / "exploratory.tex").read_text("utf-8")
    assert "Sensitivity (74 dialogues): H1 B0 $-$ A & +0.20 [+0.05, +0.35]" in table
    assert "Sensitivity (74 dialogues): H3 interaction" in table
    assert "H4: difference of the two & +0.14 [$-$0.00, +0.20]" in table
    assert "H4: UCR(A) $-$ UCR(B0) & +0.0004 [$-$0.0010, +0.2000]" in table
    assert "McNemar B vs. B0, $p$ per seed & $<$0.001 / 0.031 / 1.000" in table
