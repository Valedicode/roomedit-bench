"""Human check of the evaluator: blind raters judge sampled turns from the instructions alone.

``build`` draws a seeded sample of turns from a scored run, stratified by condition and by the
evaluator's verdict (so passes and failures are both well represented), shuffles it into items
H01, H02, ... and writes, into ``<run>/human_check/``:

* ``sheet.pdf``: a guide page, then one page per item with the earlier instructions, the
  current one and top-down drawings of the scene before and after the turn (every object
  named, compass and scale bar, no problem highlighted; undo turns also show the room before
  the last instruction that changed it). Nothing on it names the condition, the model or a
  verdict.
* ``answers_blank.csv``: one row per item for a rater to fill in.
* ``manifest.json``: the run, sample size and seed.

No answer key is written: ``score`` draws the same sample again from the manifest and compares
each filled answer sheet with the evaluator's per-turn scores (``scores.csv``; gold is never
read here). For every rater it reports % agreement and Cohen's kappa on the four questions,
and the same between every pair of raters.

    python -m c5.human_check build runs/<run> [--n 30] [--seed 2026] [--tasks-dir tasks]
    python -m c5.human_check score runs/<run> answers_a.csv [answers_b.csv ...]
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import textwrap
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from c5 import figures as fg
from c5.agents import CONDITIONS
from c5.render import draw_scene
from c5.scene import Task, TurnLog
from c5.stats import turn_result

N_ITEMS = 30
SAMPLE_SEED = 2026
QUESTIONS = {
    "q1_instruction": "Did the edit do what this instruction asked?",
    "q2_earlier": "Is everything that earlier instructions set up still in place (unless this "
                  "instruction changes it)?",
    "q3_physical": "Is the room physically fine: nothing overlapping, everything inside the "
                   "room, the door paths free?",
    "q4_overall": "Overall, did this turn succeed?",
}
ANSWERS = {"q1_instruction": "yes/no", "q2_earlier": "yes/no/na", "q3_physical": "yes/no",
           "q4_overall": "yes/no"}
YES, NO, NA = "yes", "no", "na"
SYNONYMS = {"y": YES, "yes": YES, "1": YES, "n": NO, "no": NO, "0": NO, "na": NA, "n/a": NA,
            "": NA, "nothing to keep": NA}
CSV_HEADER = ["item", *QUESTIONS, "note"]
GUIDE = """\
How to rate

Each page shows one turn of a conversation in which a person asks an assistant to rearrange
the furniture of a room, one instruction at a time. You see the earlier instructions, the
current instruction, and the room from above before and after the assistant's edit.
Judge the edit as the person giving the instruction would. There are no fixed thresholds:
use the scale bar and your own sense of words like "next to", "near" or "a bit closer".

Reading the drawings
- North is at the top; the walls are marked N, E, S, W. The scale bar is 1 metre.
- Grey boxes are furniture, each with its name. A thick edge marks the object's front
  (lamps and round tables have none).
- In the "after" drawing, objects the edit moved or added have a bold outline, and a dashed
  outline shows where they stood before.
- Dotted segments on the walls are doors. Space in front of a door must stay walkable.

For each item, fill in one row of answers_blank.csv (save it under your own name):
  q1_instruction  Did the edit do what this instruction asked?               yes / no
  q2_earlier      Is everything earlier instructions set up still in place
                  (unless this instruction changes it)?                      yes / no / na
                  (na: there is nothing from earlier to keep)
  q3_physical     Is the room physically fine: nothing overlapping,
                  everything inside the room, door paths free?               yes / no
  q4_overall      Overall, did this turn succeed?                            yes / no
  note            Optional: anything borderline or unclear.

Rate every item, in any order, without looking at other files of the project. About 1.5 to 2
minutes per item.
"""


@dataclass(frozen=True)
class Item:
    item: str  # H01, H02, ... in sheet order
    condition: str
    dialogue: str
    seed: int
    turn: int
    row: Mapping[str, str]  # the evaluator's scores.csv row


# ------------------------------------------------------------------ sample


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sample(rows: Sequence[Mapping[str, str]], n: int = N_ITEMS,
           seed: int = SAMPLE_SEED) -> list[Item]:
    """``n`` turns, as evenly as possible over condition x evaluator verdict, then shuffled.

    Strata are filled in turn (A pass, A fail, A+C pass, ...), each drawing without
    replacement from its own seeded shuffle, until ``n`` turns are drawn.
    """
    rng = random.Random(seed)
    strata: dict[tuple[str, bool], list[Mapping[str, str]]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: (r["condition"], r["dialogue_id"], int(r["seed"]),
                                         int(r["turn_idx"]))):
        strata[r["condition"], turn_result(r).success].append(r)
    order = [(c, ok) for c in CONDITIONS for ok in (True, False) if strata[c, ok]]
    for key in order:
        rng.shuffle(strata[key])
    if n > sum(len(strata[k]) for k in order):
        raise ValueError(f"only {sum(len(strata[k]) for k in order)} turns to sample from")
    picked: list[Mapping[str, str]] = []
    k = 0
    while len(picked) < n:
        key = order[k % len(order)]
        if strata[key]:
            picked.append(strata[key].pop())
        k += 1
    rng.shuffle(picked)
    return [Item(f"H{i + 1:02d}", r["condition"], r["dialogue_id"], int(r["seed"]),
                 int(r["turn_idx"]), r) for i, r in enumerate(picked)]


# ------------------------------------------------------------------ sheet


def _logs(run_dir: Path, item: Item) -> list[TurnLog]:
    paths = list(run_dir.glob(f"*__{item.condition}__s{item.seed}__{item.dialogue}.jsonl"))
    if len(paths) != 1:
        raise FileNotFoundError(f"{run_dir}: no single log for {item.condition} seed "
                                f"{item.seed} {item.dialogue}")
    return [TurnLog.model_validate_json(x) for x in paths[0].read_text("utf-8").splitlines()
            if x.strip()]


def _guide_page(pdf: PdfPages) -> None:
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.06, 0.94, GUIDE, va="top", ha="left", family="monospace", fontsize=9.5,
             color=fg.INK)
    pdf.savefig(fig)
    plt.close(fig)


def _item_page(pdf: PdfPages, item: Item, task: Task, logs: Sequence[TurnLog]) -> None:
    scenes = [task.scene, *(log.scene_after for log in logs)]
    t = item.turn
    turns = task.dialogue.turns
    panels = [("before this instruction", scenes[t], None),
              ("after the edit", scenes[t + 1], scenes[t])]
    if turns[t].type == "undo":
        # the room before the last instruction that changed it, as the person saw it happen
        changed = [k for k in range(t) if scenes[k].objects != scenes[k + 1].objects]
        if changed:
            k = changed[-1]
            panels.insert(0, (f"before instruction {k + 1}\n(the last that changed the room)",
                              scenes[k], None))
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.04, 0.96, f"Item {item.item}", fontsize=14, fontweight="bold", va="top")
    earlier = [textwrap.shorten(f"{i + 1}. {turns[i].text}", 110) for i in range(t)]
    fig.text(0.04, 0.91, "Earlier instructions:\n" + ("\n".join(earlier) or "(none)"),
             fontsize=8.5, va="top", color=fg.INK_2)
    fig.text(0.04, 0.91 - 0.022 * (len(earlier) + 2),
             textwrap.fill(f"Instruction {t + 1}: “{turns[t].text}”", 120),
             fontsize=11, va="top", fontweight="bold")
    width = 0.92 / len(panels)
    for k, (title, scene, before) in enumerate(panels):
        ax = fig.add_axes((0.04 + k * width, 0.04, width - 0.02, 0.62))
        draw_scene(ax, task.room, scene, before, blind=True)
        ax.set_title(title, fontsize=10, loc="left")
    pdf.savefig(fig)
    plt.close(fig)


def build(run_dir: Path, tasks_dir: Path, n: int = N_ITEMS, seed: int = SAMPLE_SEED,
          out: Path | None = None) -> Path:
    out = out or run_dir / "human_check"
    items = sample(_read(run_dir / "scores.csv"), n, seed)
    tasks = {t.dialogue.id: t for t in (Task.model_validate_json(p.read_text("utf-8"))
                                        for p in sorted(tasks_dir.glob("*.task.json")))}
    out.mkdir(parents=True, exist_ok=True)
    with PdfPages(out / "sheet.pdf", metadata={"CreationDate": None}) as pdf:
        _guide_page(pdf)
        for item in items:
            _item_page(pdf, item, tasks[item.dialogue], _logs(run_dir, item))
    with (out / "answers_blank.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(CSV_HEADER)
        w.writerows([[it.item, *[""] * (len(CSV_HEADER) - 1)] for it in items])
    manifest = {"run": run_dir.name, "n": n, "seed": seed,
                "strata": "condition x evaluator turn success", "questions": QUESTIONS}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", "utf-8",
                                       newline="\n")
    return out


# ------------------------------------------------------------------ score


def evaluator_answers(row: Mapping[str, str]) -> dict[str, str]:
    """The evaluator's verdicts in the questions' terms."""
    def yn(b: bool) -> str:
        return YES if b else NO

    kept = int(row["standing_kept"]) == int(row["standing_total"])
    return {"q1_instruction": yn(row["all_goal"] == "1"),
            "q2_earlier": NA if int(row["standing_total"]) == 0 else yn(kept),
            "q3_physical": yn(row["physical_ok"] == "1"),
            "q4_overall": yn(turn_result(row).success)}


def read_answers(path: Path, items: Sequence[str]) -> dict[str, dict[str, str]]:
    """item -> question -> yes/no/na. Raises ``ValueError`` on a missing item or bad value."""
    out: dict[str, dict[str, str]] = {}
    problems = []
    for r in _read(path):
        item = r.get("item", "").strip()
        answers = {}
        for q in QUESTIONS:
            v = SYNONYMS.get(r.get(q, "").strip().lower())
            if v is None or (v == NA and q != "q2_earlier"):
                problems.append(f"{item} {q}: {r.get(q)!r} is not {ANSWERS[q]}")
            answers[q] = v or NA
        out[item] = answers
    if missing := [i for i in items if i not in out]:
        problems.append(f"{len(missing)} item(s) not answered, e.g. {missing[0]}")
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems[:5]))
    return out


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float | None:
    """Cohen's kappa of two raters' labels; None when chance agreement is total."""
    n = len(a)
    if n == 0:
        return None
    labels = sorted(set(a) | set(b))
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    chance = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in labels)
    return None if chance == 1 else (observed - chance) / (1 - chance)


def compare(a: Mapping[str, Mapping[str, str]], b: Mapping[str, Mapping[str, str]],
            items: Sequence[str]) -> list[tuple[str, int, float | None, float | None]]:
    """(question, n, agreement, kappa) per question, over the items both answered with
    yes or no (na on q2 by either side leaves the item out of q2)."""
    out = []
    for q in QUESTIONS:
        pairs = [(a[i][q], b[i][q]) for i in items if a[i][q] != NA and b[i][q] != NA]
        xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
        agree = sum(x == y for x, y in pairs) / len(pairs) if pairs else None
        out.append((q, len(pairs), agree, cohen_kappa(xs, ys)))
    return out


def score(run_dir: Path, answer_files: Sequence[Path], out: Path | None = None) -> list[list]:
    folder = run_dir / "human_check"
    manifest = json.loads((folder / "manifest.json").read_text("utf-8"))
    items = sample(_read(run_dir / "scores.csv"), manifest["n"], manifest["seed"])
    ids = [it.item for it in items]
    raters = {"evaluator": {it.item: evaluator_answers(it.row) for it in items}}
    for path in answer_files:
        raters[path.stem] = read_answers(path, ids)
    table = []
    for x, y in combinations(raters, 2):
        for q, n, agree, kappa in compare(raters[x], raters[y], ids):
            table.append([x, y, q, n, agree, kappa])
    with (out or folder / "agreement.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["rater_a", "rater_b", "question", "n", "agreement", "kappa"])
        w.writerows([[*r[:4], *("" if v is None else f"{v:.4f}" for v in r[4:])]
                     for r in table])
    return table


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m c5.human_check",
                                description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write the blind rating sheet")
    b.add_argument("run_dir", type=Path)
    b.add_argument("--tasks-dir", type=Path, default=Path("tasks"))
    b.add_argument("--n", type=int, default=N_ITEMS)
    b.add_argument("--seed", type=int, default=SAMPLE_SEED)
    s = sub.add_parser("score", help="agreement of filled answer sheets with the evaluator")
    s.add_argument("run_dir", type=Path)
    s.add_argument("answers", type=Path, nargs="+")
    args = p.parse_args(argv)
    try:
        if args.cmd == "build":
            out = build(args.run_dir, args.tasks_dir, args.n, args.seed)
            print(f"sheet of {args.n} items written to {out}")
            return 0
        table = score(args.run_dir, args.answers)
    except (OSError, ValueError) as e:
        print(f"human check: {e}", file=sys.stderr)
        return 1
    for a, b_, q, n, agree, kappa in table:
        k = "-" if kappa is None else f"{kappa:+.2f}"
        ag = "-" if agree is None else f"{agree:.0%}"
        print(f"  {a:>12} vs {b_:<12} {q:15} n={n:2}  agreement {ag:>4}  kappa {k}")
    print(f"written to {args.run_dir / 'human_check' / 'agreement.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
