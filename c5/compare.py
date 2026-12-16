"""Cross-model figure and LaTeX tables, from the per-run outputs ``make all`` already wrote.

Inputs, per run: ``stats.csv`` (``c5.stats``), ``figures/success.csv`` (``c5.figures``),
``explore.csv`` (``c5.explore``), ``scores.csv`` (``c5.evaluate``) and ``manifest.json``; for
the repair control, ``control.csv`` (``c5.control``). Nothing is recomputed here.

``python -m c5.compare runs/<run> ... [--control runs/<repair run>] [--tasks-dir tasks]
[--out runs/compare]`` writes:

* ``models.png/.pdf/.csv``: dialogue success per condition and the H1 to H3 contrasts, one row
  per model, with 95% room-clustered intervals; A+S where a control run is given. A grey tick
  marks each condition's success when every turn only has to meet its own goals (``explore.csv``,
  and ``control.csv`` for A+S): the gap to the condition's mark is the dialogues lost to
  invalid scenes or broken earlier constraints;
* ``success.tex``, ``contrasts.tex`` and, with a control run, ``control.tex``: booktabs tables;
* ``exploratory.tex``: the pre-registered sensitivity analysis, H4 and the per-seed McNemar
  tests of ``stats.csv``, per model;
* ``robustness.tex`` (when every run has ``explore.csv``): the contrasts again under the
  exploratory checks, per model;
* ``settings.tex`` (when every run has its manifest and scores): model, provider, seeds,
  temperature, calls and logged cost of every run;
* ``dataset.tex`` (with ``--tasks-dir``): dialogues, rooms and turns by type of the test set.

Every table is a three-line table: top, header and bottom rule; groups are set apart by space.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt

from c5 import figures as fg
from c5.models import MODELS
from c5.stats import CONDITIONS, CONTRASTS, HYPOTHESES, dialogue_info

MODEL_LABEL = {
    "deepseek/deepseek-v4-flash-0731": "DeepSeek V4 Flash",
    "meta/muse-ember": "Muse Ember",
    "mistralai/mistral-small-2603": "Mistral Small",
}
CONTROL = "A+S"
CONTROL_CONTRASTS = ("A+S - A", "B0 - A+S", "A+C - A+S")
MARKERS = ("o", "s", "^", "D", "v")
# exploratory checks of c5.explore shown in robustness.tex, after the confirmatory row
ROBUSTNESS = (("collision > 0 cm", "Collision tolerance 0 cm"),
              ("collision > 10 cm", "Collision tolerance 10 cm"),
              ("goals only", "Goals only"),
              ("room level", "Room-level means, t-interval"))
# exploratory and sensitivity quantities of c5.stats shown in exploratory.tex
H4 = (("H4: B0 - A turn success on correction, undo and reference turns",
       "H4: B0 $-$ A, correction/undo/reference turns"),
      ("H4: B0 - A turn success on other turns", "H4: B0 $-$ A, other turns"),
      ("H4: (B0 - A) on correction, undo and reference turns minus on other turns",
       "H4: difference of the two"),
      ("H4: UCR(A) - UCR(B0)", "H4: UCR(A) $-$ UCR(B0)"))
MCNEMAR = ("McNemar: B0 vs A", "McNemar: A+C vs A", "McNemar: B vs B0")
SHORT = {"H1: B0 - A": "H1  B0 \u2212 A", "H2: A+C - A": "H2  A+C \u2212 A",
         "H2: B - B0": "H2  B \u2212 B0", "H3: (A+C - A) - (B - B0)": "H3  interaction"}
# c5.explore (and c5.control for A+S): dialogue success when a turn only has to meet its goals
GOALS_ONLY = "goals only: dialogue success "
TICK = {"marker": "|", "linestyle": "none", "color": fg.INK_2, "markersize": 7,
        "markeredgewidth": 1.4}


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float

    def tex(self, signed: bool = False) -> str:
        f = "{:+.2f}" if signed else "{:.2f}"
        text = f"{f.format(self.value)} [{f.format(self.low)}, {f.format(self.high)}]"
        return _minus(text)


def _minus(text: str) -> str:
    """A LaTeX minus sign instead of a hyphen."""
    return text.replace("-", "$-$")


@dataclass
class ModelResult:
    model: str
    success: dict[str, Estimate]  # condition -> dialogue success
    contrasts: dict[str, Estimate]  # confirmatory contrast -> difference
    supported: dict[str, bool]  # H1, H2, H3
    control: dict[str, Estimate]  # A+S quantities, when there is a control run
    explore: dict[str, Estimate] = field(default_factory=dict)  # c5.explore quantity -> value
    p_values: dict[str, float] = field(default_factory=dict)  # room-level sign-flip p
    sensitivity: dict[str, Estimate] = field(default_factory=dict)  # without hindsight dialogues
    exploratory: dict[str, Estimate] = field(default_factory=dict)  # H4
    mcnemar: dict[str, list[float]] = field(default_factory=dict)  # contrast -> p per seed
    goals_only: dict[str, float] = field(default_factory=dict)  # condition -> success on goals
    n_sensitivity: int | None = None
    run_dir: Path | None = None

    @property
    def label(self) -> str:
        return MODEL_LABEL.get(self.model, self.model)


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _est(r: Mapping[str, str], keys=("estimate", "ci_low", "ci_high")) -> Estimate:
    return Estimate(*(float(r[k]) for k in keys))


def load(run_dir: Path) -> ModelResult:
    stats = _read(run_dir / "stats.csv")
    models = {r["model"] for r in stats}
    if len(models) != 1:
        raise ValueError(f"{run_dir}: expected one model in stats.csv, found {sorted(models)}")
    success = {r["condition"]: _est(r) for r in _read(run_dir / "figures" / "success.csv")
               if r["measure"] == "dialogue success"}
    contrasts = {r["quantity"]: _est(r) for r in stats
                 if r["analysis"] == "confirmatory" and r["quantity"] in CONTRASTS}
    supported = {r["quantity"]: r["supported"] == "1" for r in stats
                 if r["analysis"] == "confirmatory" and r["quantity"] in HYPOTHESES}
    result = ModelResult(models.pop(), success, contrasts, supported, {}, run_dir=run_dir)
    for r in stats:
        if r["analysis"] == "sensitivity" and r["quantity"] in CONTRASTS:
            result.sensitivity[r["quantity"]] = _est(r)
            result.n_sensitivity = int(r["n"]) if r["n"] else None
        elif r["analysis"] == "exploratory" and r["ci_low"]:
            result.exploratory[r["quantity"]] = _est(r)
        elif r["analysis"] == "exploratory" and r["p_value"]:
            result.mcnemar.setdefault(r["quantity"], []).append(float(r["p_value"]))
    if (run_dir / "explore.csv").is_file():
        for r in _read(run_dir / "explore.csv"):
            if r["quantity"].startswith(GOALS_ONLY) and r["estimate"]:
                result.goals_only[r["quantity"].removeprefix(GOALS_ONLY)] = float(r["estimate"])
            if r["ci_low"] and r["ci_high"]:
                result.explore[r["quantity"]] = _est(r)
            if r["p_value"]:
                result.p_values[r["quantity"]] = float(r["p_value"])
    return result


def add_control(results: Sequence[ModelResult], control_dir: Path) -> None:
    rows = _read(control_dir / "control.csv")
    model = rows[0]["model"]
    target = next((m for m in results if m.model == model), None)
    if target is None:
        raise ValueError(f"{control_dir}: no main run of {model} among the runs given")
    target.control = {r["quantity"]: _est(r) for r in rows}
    target.success[CONTROL] = target.control[f"dialogue success {CONTROL}"]
    if f"{GOALS_ONLY}{CONTROL}" in target.control:
        target.goals_only[CONTROL] = target.control[f"{GOALS_ONLY}{CONTROL}"].value


# ------------------------------------------------------------------ figure


def _style(condition: str) -> tuple[str, dict]:
    """Marker and style: the condition's own (colour = format, filled = checker on); A+S is a
    Direct-coloured diamond with a white centre, set apart from the four of the design."""
    if condition == CONTROL:
        c = fg.FORMAT_COLOUR["Direct"]
        return "D", {"color": c, "markerfacecolor": "white", "markeredgecolor": c,
                     "markersize": 5.5, "markeredgewidth": 1.5}
    return "o", fg._marker(condition)


def _control_label(results: Sequence[ModelResult]) -> str:
    """Legend entry of A+S, naming the models it was run for when not all of them."""
    runs = [m.label.split()[0] for m in results if CONTROL in m.success]
    only = f" ({', '.join(runs)} only)" if len(runs) < len(results) else ""
    return f"A+S: Direct + snapping{only}"


def figure(results: Sequence[ModelResult], out_dir: Path) -> None:
    conds = [*CONDITIONS, *([CONTROL] if any(CONTROL in m.success for m in results) else [])]
    names = list(CONTRASTS)
    n = len(results)
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 1.5 + 0.8 * n),
                                      gridspec_kw={"width_ratios": [1, 1.1]})
    table: list[list[object]] = []
    # rows of one model sit close together, centred on its label, with a wide gap and a rule
    # between models so the groups read apart
    step = 0.5 / max(len(conds) - 1, 1)
    for i, m in enumerate(results):
        present = [c for c in conds if c in m.success]
        for k, c in enumerate(present):
            y = i + (k - (len(present) - 1) / 2) * step
            e = m.success[c]
            marker, style = _style(c)
            left.plot([e.low, e.high], [y, y], color=style["color"], linewidth=1.2)
            left.plot(e.value, y, marker, **style, zorder=3)
            table.append(["dialogue success", m.label, c, e.value, e.low, e.high])
            if c in m.goals_only:  # under the condition's mark where the two meet
                left.plot(m.goals_only[c], y, **TICK, zorder=2.5)
                table.append(["goals-only success", m.label, c, m.goals_only[c], "", ""])
        for j, name in enumerate(names):
            e = m.contrasts[name]
            y = j - 0.25 + 0.5 * i / max(n - 1, 1)
            right.plot([e.low, e.high], [y, y], color=fg.INK_2, linewidth=1.2)
            right.plot(e.value, y, MARKERS[i % len(MARKERS)], color=fg.INK, markersize=5,
                       markerfacecolor=fg.INK if e.low > 0 else "white", markeredgewidth=1.2)
            table.append(["contrast", m.label, name, e.value, e.low, e.high])
    for ax, groups in ((left, n), (right, len(names))):
        for b in range(1, groups):
            ax.axhline(b - 0.5, color=fg.INK_2, linewidth=0.6, alpha=0.4)
    left.set_yticks(range(n), [m.label for m in results])
    left.set_ylim(n - 0.5, -0.5)
    left.set_xlim(-0.03, 1)
    left.set_xlabel("dialogue success (95% CI)")
    left.set_title("Dialogue success", loc="left")
    fg._grid(left, "x")
    handles = [left.plot([], [], _style(c)[0], **_style(c)[1])[0] for c in conds]
    labels = [fg.CONDITION_LABEL.get(c, _control_label(results)) for c in conds]
    ticks = any(m.goals_only for m in results)
    if ticks:
        handles.append(left.plot([], [], **TICK)[0])
        labels.append("if only goals counted")
    left.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.4, -0.2),
                ncol=2, fontsize=7, handletextpad=0.3, columnspacing=0.8)

    right.axvline(0, color=fg.INK_2, linewidth=1)
    right.set_yticks(range(len(names)), [SHORT[c] for c in names])
    right.set_ylim(len(names) - 0.5, -0.5)
    right.set_xlabel("difference in dialogue success (95% CI)")
    right.set_title("Pre-registered contrasts", loc="left")
    fg._grid(right, "x")
    mh = [right.plot([], [], MARKERS[i % len(MARKERS)], color=fg.INK, markersize=5)[0]
          for i in range(n)]
    right.legend(mh, [m.label for m in results], loc="upper center",
                 bbox_to_anchor=(0.45, -0.2), ncol=1, fontsize=7,
                 handletextpad=0.3, columnspacing=0.8)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.37, wspace=0.55)
    note = ("Filled contrast marks: interval above 0. H3: (A+C \u2212 A) \u2212 (B \u2212 B0). "
            "Room-clustered bootstrap, 10,000 resamples; A+S is exploratory.")
    if ticks:
        note = ("Grey tick: dialogue success if each turn only had to meet its own goals.\n"
                + note)
    fig.text(0.01, 0.0, note, color=fg.INK_2, fontsize=7, va="bottom")
    fg._save(fig, out_dir, "models", ["panel", "model", "quantity", "estimate", "ci_low",
                                      "ci_high"], table)


# ------------------------------------------------------------------ tables


def _tabular(header: Sequence[str], rows: Sequence[Sequence[str]], note: str) -> str:
    lines = [f"% {note}; written by c5.compare.",
             f"\\begin{{tabular}}{{l{'c' * (len(header) - 1)}}}", "\\toprule",
             " & ".join(header) + " \\\\", "\\midrule"]
    lines += [" & ".join(r) + " \\\\" for r in rows]
    return "\n".join([*lines, "\\bottomrule", "\\end{tabular}", ""])


def success_table(results: Sequence[ModelResult]) -> str:
    conds = [*CONDITIONS, *([CONTROL] if any(CONTROL in m.success for m in results) else [])]
    rows = [[fg.CONDITION_LABEL.get(c, "A+S: Direct + snapping"),
             *(m.success[c].tex() if c in m.success else "--" for m in results)] for c in conds]
    return _tabular(["Condition", *(m.label for m in results)], rows,
                    "Dialogue success with 95% room-clustered intervals")


def contrasts_table(results: Sequence[ModelResult]) -> str:
    rows = [[_minus(c.replace(": ", " ")),
             *(m.contrasts[c].tex(signed=True) for m in results)] for c in CONTRASTS]
    # one decision row: the hypotheses each model supports under the pre-registered rule
    rows.append(["Supported", *(", ".join(h for h in HYPOTHESES if m.supported[h]) or "none"
                                for m in results)])
    return _tabular(["Contrast", *(m.label for m in results)], rows,
                    "Confirmatory contrasts in dialogue success, 95% room-clustered intervals")


def control_table(m: ModelResult) -> str:
    rows = [[_minus(c), m.control[c].tex(signed=True),
             m.control[f"goals only: {c}"].tex(signed=True)] for c in CONTROL_CONTRASTS]
    return _tabular(["Contrast", "Dialogue success", "Goals only"], rows,
                    f"Repair control (exploratory), {m.label}")


def robustness_table(results: Sequence[ModelResult]) -> str:
    """Per model: the confirmatory contrasts, then each exploratory check of ``c5.explore``.
    Three rules only: the models are set apart by space, not by more rules."""
    header = ["Analysis", *(SHORT[c].replace("\u2212", "$-$").replace("  ", " ")
                            for c in CONTRASTS)]
    lines = ["% The confirmatory contrasts and the exploratory checks (c5.explore), 95% "
             "intervals; written by c5.compare.",
             f"\\begin{{tabular}}{{l{'c' * len(CONTRASTS)}}}", "\\toprule",
             " & ".join(header) + " \\\\", "\\midrule"]
    for k, m in enumerate(results):
        lines += [*(["\\addlinespace"] if k else []),
                  f"\\multicolumn{{{len(header)}}}{{l}}{{\\textit{{{m.label}}}}} \\\\"]
        lines.append(" & ".join(["Confirmatory (2 cm)",
                                 *(m.contrasts[c].tex(signed=True) for c in CONTRASTS)]) + " \\\\")
        for prefix, label in ROBUSTNESS:
            lines.append(" & ".join([label, *(m.explore[f"{prefix}: {c}"].tex(signed=True)
                                               for c in CONTRASTS)]) + " \\\\")
        lines.append(" & ".join(["Room-level sign-flip $p$",
                                 *(f"{m.p_values[f'room level: {c}']:.3f}" for c in CONTRASTS)])
                     + " \\\\")
    return "\n".join([*lines, "\\bottomrule", "\\end{tabular}", ""])


def _p(value: float) -> str:
    return "$<$0.001" if value < 0.001 else f"{value:.3f}"


def exploratory_table(results: Sequence[ModelResult]) -> str:
    """The rest of the pre-registered analysis: sensitivity, H4 (exploratory), McNemar."""
    sizes = {m.n_sensitivity for m in results}
    n = str(next(iter(sizes))) if len(sizes) == 1 else "--"
    rows = [[f"Sensitivity ({n} dialogues): "
             + SHORT[c].replace("\u2212", "$-$").replace("  ", " "),
             *(m.sensitivity[c].tex(signed=True) for m in results)] for c in CONTRASTS]
    for quantity, label in H4:
        digits = 4 if "UCR" in quantity else 2
        rows.append([label, *(_minus(
            f"{e.value:+.{digits}f} [{e.low:+.{digits}f}, {e.high:+.{digits}f}]")
            for e in (m.exploratory[quantity] for m in results))])
    rows += [[f"{_minus(c.replace('McNemar: ', 'McNemar ').replace(' vs ', ' vs. '))}, "
              "$p$ per seed", *(" / ".join(_p(v) for v in m.mcnemar[c]) for m in results)]
             for c in MCNEMAR]
    return _tabular(["Analysis", *(m.label for m in results)], rows,
                    "Sensitivity, H4 and McNemar (exploratory) of c5.stats, 95% "
                    "room-clustered intervals")


def _manifest(run_dir: Path) -> dict:
    return json.loads((run_dir / "manifest.json").read_text("utf-8"))["config"]


def settings_table(results: Sequence[ModelResult]) -> str:
    """How each run called its model, and what the calls cost as logged."""
    rows = []
    for m in results:
        if m.run_dir is None:
            raise ValueError(f"no run directory for {m.label}")
        config = _manifest(m.run_dir)
        scores = _read(m.run_dir / "scores.csv")
        spec = next((s for s in MODELS.values() if s.slug == m.model), None)
        temperature = config.get("temperature")
        rows.append([m.label, f"\\texttt{{{m.model}}}",
                     f"\\texttt{{{config['provider'][m.model]}}}",
                     str(len(config["seeds"])),
                     "provider default" if temperature is None else f"{temperature:g}",
                     "yes" if spec is None or spec.send_seed else "no",
                     f"{sum(int(r['attempts'] or 0) for r in scores):,}".replace(",", "{,}"),
                     f"{sum(float(r['cost'] or 0) for r in scores):.2f}"])
    return _tabular(["Model", "OpenRouter slug", "Provider", "Seeds", "Temperature",
                     "Seed sent", "Model calls", "Cost (USD)"], rows,
                    "Model settings, calls and logged cost of each run")


def dataset_table(run_dir: Path, tasks_dir: Path) -> str:
    """The test set as one condition and seed of a run saw it: turns by type."""
    scores = _read(run_dir / "scores.csv")
    first = min((r["condition"], int(r["seed"])) for r in scores)
    turns = [r for r in scores if (r["condition"], int(r["seed"])) == first]
    dialogues = {r["dialogue_id"] for r in turns}
    info = dialogue_info(tasks_dir)
    rooms = {info[d].room for d in dialogues}
    counts = Counter(r["turn_type"] for r in turns)
    rows = [[t, str(n), f"{n / len(turns):.2f}"] for t, n in counts.most_common()]
    rows.append(["\\addlinespace all turns", str(len(turns)), "1.00"])  # space, not a 4th rule
    rows += [["dialogues", str(len(dialogues)), "--"], ["rooms", str(len(rooms)), "--"]]
    note = (f"Test set: {len(dialogues)} dialogues in {len(rooms)} rooms, "
            f"{len(turns)} turns per condition and seed")
    return _tabular(["Turn type", "Turns", "Share"], rows, note)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m c5.compare", description=__doc__.split("\n")[0])
    p.add_argument("runs", type=Path, nargs="+", help="scored and analysed run directories")
    p.add_argument("--control", type=Path, help="the repair-control run (control.csv)")
    p.add_argument("--tasks-dir", type=Path, help="task files, for dataset.tex")
    p.add_argument("--out", type=Path, default=Path("runs") / "compare")
    args = p.parse_args(argv)
    try:
        results = [load(r) for r in args.runs]
        if args.control:
            add_control(results, args.control)
    except (OSError, KeyError, ValueError) as e:
        print(f"not compared: {e}", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    figure(results, args.out)
    (args.out / "success.tex").write_text(success_table(results), "utf-8", newline="\n")
    (args.out / "contrasts.tex").write_text(contrasts_table(results), "utf-8", newline="\n")
    written = ["models", "success.tex", "contrasts.tex"]
    for m in results:
        if m.control:
            (args.out / "control.tex").write_text(control_table(m), "utf-8", newline="\n")
            written.append("control.tex")
    try:
        tables = {}
        if all(m.sensitivity and m.mcnemar for m in results):
            tables["exploratory.tex"] = exploratory_table(results)
        if all(m.run_dir and (m.run_dir / "manifest.json").is_file()
               and (m.run_dir / "scores.csv").is_file() for m in results):
            tables["settings.tex"] = settings_table(results)
        if all(m.p_values for m in results):
            tables["robustness.tex"] = robustness_table(results)
        if args.tasks_dir:
            tables["dataset.tex"] = dataset_table(args.runs[0], args.tasks_dir)
    except (OSError, KeyError, ValueError) as e:
        print(f"not compared: {e}", file=sys.stderr)
        return 1
    for name, text in tables.items():
        (args.out / name).write_text(text, "utf-8", newline="\n")
        written.append(name)
    print(f"wrote {', '.join(written)} to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

