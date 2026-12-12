"""Cross-model figure and LaTeX tables, from the per-run outputs ``make all`` already wrote.

Inputs, per run: ``stats.csv`` (``c5.stats``) and ``figures/success.csv`` (``c5.figures``);
for the repair control, ``control.csv`` (``c5.control``). Nothing is recomputed here.

``python -m c5.compare runs/<run> ... [--control runs/<repair run>] [--out runs/compare]``
writes:

* ``models.png/.pdf/.csv``: dialogue success per condition and the H1 to H3 contrasts, one row
  per model, with 95% room-clustered intervals; A+S where a control run is given;
* ``success.tex``, ``contrasts.tex`` and, with a control run, ``control.tex``: booktabs tables.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt

from c5 import figures as fg
from c5.stats import CONDITIONS, CONTRASTS, HYPOTHESES

MODEL_LABEL = {
    "deepseek/deepseek-v4-flash-0731": "DeepSeek V4 Flash",
    "meta/muse-ember": "Muse Ember",
    "mistralai/mistral-small-2603": "Mistral Small",
}
CONTROL = "A+S"
CONTROL_CONTRASTS = ("A+S - A", "B0 - A+S", "A+C - A+S")
MARKERS = ("o", "s", "^", "D", "v")
SHORT = {"H1: B0 - A": "H1  B0 \u2212 A", "H2: A+C - A": "H2  A+C \u2212 A",
         "H2: B - B0": "H2  B \u2212 B0", "H3: (A+C - A) - (B - B0)": "H3  interaction"}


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
    return ModelResult(models.pop(), success, contrasts, supported, {})


def add_control(results: Sequence[ModelResult], control_dir: Path) -> None:
    rows = _read(control_dir / "control.csv")
    model = rows[0]["model"]
    target = next((m for m in results if m.model == model), None)
    if target is None:
        raise ValueError(f"{control_dir}: no main run of {model} among the runs given")
    target.control = {r["quantity"]: _est(r) for r in rows}
    target.success[CONTROL] = target.control[f"dialogue success {CONTROL}"]


# ------------------------------------------------------------------ figure


def _style(condition: str) -> tuple[str, dict]:
    """Marker and style: the condition's own (colour = format, filled = checker on); A+S is a
    Direct-coloured diamond with a white centre, set apart from the four of the design."""
    if condition == CONTROL:
        c = fg.FORMAT_COLOUR["Direct"]
        return "D", {"color": c, "markerfacecolor": "white", "markeredgecolor": c,
                     "markersize": 5.5, "markeredgewidth": 1.5}
    return "o", fg._marker(condition)


def figure(results: Sequence[ModelResult], out_dir: Path) -> None:
    conds = [*CONDITIONS, *([CONTROL] if any(CONTROL in m.success for m in results) else [])]
    names = list(CONTRASTS)
    n = len(results)
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 1.5 + 0.8 * n),
                                      gridspec_kw={"width_ratios": [1, 1.1]})
    table: list[list[object]] = []
    span = 0.62
    for i, m in enumerate(results):
        present = [c for c in conds if c in m.success]
        for k, c in enumerate(present):
            y = i - span / 2 + span * k / max(len(conds) - 1, 1)
            e = m.success[c]
            marker, style = _style(c)
            left.plot([e.low, e.high], [y, y], color=style["color"], linewidth=1.2)
            left.plot(e.value, y, marker, **style, zorder=3)
            table.append(["dialogue success", m.label, c, e.value, e.low, e.high])
        for j, name in enumerate(names):
            e = m.contrasts[name]
            y = j - 0.25 + 0.5 * i / max(n - 1, 1)
            right.plot([e.low, e.high], [y, y], color=fg.INK_2, linewidth=1.2)
            right.plot(e.value, y, MARKERS[i % len(MARKERS)], color=fg.INK, markersize=5,
                       markerfacecolor=fg.INK if e.low > 0 else "white", markeredgewidth=1.2)
            table.append(["contrast", m.label, name, e.value, e.low, e.high])
    left.set_yticks(range(n), [m.label for m in results])
    left.set_ylim(n - 0.5, -0.5)
    left.set_xlim(-0.03, 1)
    left.set_xlabel("dialogue success (95% CI)")
    left.set_title("Dialogue success", loc="left")
    fg._grid(left, "x")
    handles = [left.plot([], [], _style(c)[0], **_style(c)[1])[0] for c in conds]
    labels = [fg.CONDITION_LABEL.get(c, "A+S: Direct + snapping") for c in conds]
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
    fig.text(0.01, 0.0, "Filled contrast marks: interval above 0. H3: (A+C \u2212 A) \u2212 "
             "(B \u2212 B0). Room-clustered bootstrap, 10,000 resamples; A+S is exploratory.",
             color=fg.INK_2, fontsize=7)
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
    rows += [[f"{h} supported", *("yes" if m.supported[h] else "no" for m in results)]
             for h in HYPOTHESES]
    return _tabular(["Contrast", *(m.label for m in results)], rows,
                    "Confirmatory contrasts in dialogue success, 95% room-clustered intervals")


def control_table(m: ModelResult) -> str:
    rows = [[_minus(c), m.control[c].tex(signed=True),
             m.control[f"goals only: {c}"].tex(signed=True)] for c in CONTROL_CONTRASTS]
    return _tabular(["Contrast", "Dialogue success", "Goals only"], rows,
                    f"Repair control (exploratory), {m.label}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m c5.compare", description=__doc__.split("\n")[0])
    p.add_argument("runs", type=Path, nargs="+", help="scored and analysed run directories")
    p.add_argument("--control", type=Path, help="the repair-control run (control.csv)")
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
    print(f"wrote {', '.join(written)} to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

