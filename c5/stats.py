"""Pre-registered analysis of a scored run (``docs/prereg.md``, section Statistics).

Input is the per-turn CSV that ``python -m c5.evaluate score`` writes, plus the task files for
each dialogue's room and number of turns (never gold). Per model:

* descriptive: dialogue and turn success for each condition;
* confirmatory: dialogue success averaged over seeds, paired across the four conditions, and the
  contrasts of H1 to H3 with room-clustered paired bootstrap intervals and the decision rule;
* sensitivity: the same without the four dialogues whose typed replies need hindsight;
* exploratory: H4 (turn success by turn type, unintended-change rate) and McNemar per seed.

A turn succeeds when every goal is met, the scene is physically valid and every standing
constraint is kept. A dialogue succeeds in one seed when all its turns do. An incomplete or
unpaired run is refused, never analysed in part.

``python -m c5.stats runs/<run> [--tasks-dir tasks] [--out runs/<run>/stats.csv] [--figures]``

``--figures`` also draws the figures of ``c5.figures`` into ``runs/<run>/figures/``.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

from c5.agents import CONDITIONS
from c5.scene import Task

RESAMPLES = 10_000
BOOTSTRAP_SEED = 1130
LEVEL = 0.95
# dialogues whose typed replies need a different earlier answer (prereg, "Typed realisability")
HINDSIGHT = ("kids_room_06", "shared_office_02", "studio_large_01", "studio_large_03")
H4_TYPES = frozenset({"correction", "undo", "reference"})

# contrast name -> weight of each condition's dialogue success
CONTRASTS: dict[str, dict[str, int]] = {
    "H1: B0 - A": {"B0": 1, "A": -1},
    "H2: A+C - A": {"A+C": 1, "A": -1},
    "H2: B - B0": {"B": 1, "B0": -1},
    "H3: (A+C - A) - (B - B0)": {"A+C": 1, "A": -1, "B": -1, "B0": 1},
}
# a hypothesis is supported when the interval of each of its contrasts lies above 0
HYPOTHESES: dict[str, tuple[str, ...]] = {
    "H1": ("H1: B0 - A",),
    "H2": ("H2: A+C - A", "H2: B - B0"),
    "H3": ("H3: (A+C - A) - (B - B0)",),
}
MCNEMAR_PAIRS = (("A", "B0"), ("A", "A+C"), ("B0", "B"))  # (x, y): the H1 and H2 contrasts y - x


class IncompleteRun(ValueError):
    """The scores do not cover every turn of every cell, or the conditions are not paired."""

    def __init__(self, problems: Sequence[str]):
        super().__init__(f"{len(problems)} problem(s), first: {problems[0]}")
        self.problems = list(problems)


@dataclass(frozen=True)
class DialogueInfo:
    room: str
    n_turns: int


@dataclass(frozen=True)
class TurnResult:
    turn_type: str
    success: bool
    ucr: float | None  # unintended / non-targets; None without non-targets (undo turns)


def dialogue_info(tasks_dir: Path) -> dict[str, DialogueInfo]:
    """Room and number of turns of every dialogue, from the task files."""
    out = {}
    for path in sorted(tasks_dir.glob("*.task.json")):
        task = Task.model_validate_json(path.read_text("utf-8"))
        out[task.dialogue.id] = DialogueInfo(task.room.id, len(task.dialogue.turns))
    return out


def turn_result(row: Mapping[str, str]) -> TurnResult:
    """One CSV row of ``c5.evaluate score``."""
    success = (row["all_goal"] == "1" and row["physical_ok"] == "1"
               and int(row["standing_kept"]) == int(row["standing_total"]))
    non_targets, unintended = row["non_targets"], row["unintended"]
    ucr = (int(unintended) / int(non_targets)
           if non_targets not in ("", "0") and unintended != "" else None)
    return TurnResult(row["turn_type"], success, ucr)


@dataclass
class ModelRun:
    """Every cell of one model, complete and paired across the four conditions."""

    model: str
    seeds: tuple[int, ...]
    dialogues: tuple[str, ...]
    cells: dict[tuple[str, str, int], list[TurnResult]]  # (condition, dialogue, seed) -> turns

    def chain(self, condition: str, dialogue: str, seed: int) -> bool:
        return all(t.success for t in self.cells[condition, dialogue, seed])

    def dialogue_success(self, condition: str, dialogue: str) -> float:
        return float(np.mean([self.chain(condition, dialogue, s) for s in self.seeds]))

    def turn_success(self, condition: str, dialogue: str, turn: int) -> float:
        return float(np.mean([self.cells[condition, dialogue, s][turn].success
                              for s in self.seeds]))

    def turn_type(self, dialogue: str, turn: int) -> str:
        return self.cells[CONDITIONS[0], dialogue, self.seeds[0]][turn].turn_type

    def ucr(self, condition: str, dialogue: str, turn: int) -> float | None:
        values = [u for s in self.seeds
                  if (u := self.cells[condition, dialogue, s][turn].ucr) is not None]
        return float(np.mean(values)) if values else None


def load_runs(rows: Iterable[Mapping[str, str]],
              info: Mapping[str, DialogueInfo]) -> dict[str, ModelRun]:
    """Group score rows into complete, paired runs per model; raise ``IncompleteRun`` if not."""
    raw: dict[str, dict[tuple[str, str, int], dict[int, TurnResult]]] = defaultdict(
        lambda: defaultdict(dict))
    problems: list[str] = []
    for line, row in enumerate(rows, start=2):  # line 1 is the header
        did, cond, seed = row["dialogue_id"], row["condition"], int(row["seed"])
        if did not in info:
            problems.append(f"line {line}: dialogue {did} has no task file")
            continue
        if cond not in CONDITIONS:
            problems.append(f"line {line}: unknown condition {cond}")
            continue
        cell = raw[row["model"]][cond, did, seed]
        turn = int(row["turn_idx"])
        if turn in cell:
            problems.append(f"line {line}: {row['model']} {cond} seed {seed} {did} turn {turn} "
                            "appears twice")
            continue
        cell[turn] = turn_result(row)
    if not raw and not problems:
        problems.append("no scored turns")
    runs = {}
    for model, cells in sorted(raw.items()):
        complete = {}
        for (cond, did, seed), turns in sorted(cells.items()):
            n = info[did].n_turns
            if sorted(turns) == list(range(n)):
                complete[cond, did, seed] = [turns[i] for i in range(n)]
            else:
                problems.append(f"{model} {cond} seed {seed} {did}: {len(turns)} of {n} turns "
                                "scored")
        pairs = {c: {(d, s) for (cc, d, s) in cells if cc == c} for c in CONDITIONS}
        every = set().union(*pairs.values())
        for c in CONDITIONS:
            if missing := sorted(every - pairs[c]):
                d, s = missing[0]
                problems.append(f"{model} {c}: {len(missing)} dialogue-seed pair(s) that other "
                                f"conditions have are missing, e.g. {d} seed {s}")
        seeds_of: dict[str, set[int]] = defaultdict(set)
        for d, s in every:
            seeds_of[d].add(s)
        if len({frozenset(v) for v in seeds_of.values()}) > 1:
            problems.append(f"{model}: not every dialogue has the same seeds")
        seeds = tuple(sorted(set().union(*seeds_of.values())))
        runs[model] = ModelRun(model, seeds, tuple(sorted(seeds_of)), complete)
    if problems:
        raise IncompleteRun(problems)
    return runs


# ------------------------------------------------------------------ bootstrap


class Bootstrap:
    """Room-clustered resampling: rooms are drawn with replacement, each drawn room bringing all
    its units (dialogues or turns). One set of draws serves every quantity of an analysis."""

    def __init__(self, rooms: Iterable[str], resamples: int = RESAMPLES,
                 seed: int = BOOTSTRAP_SEED):
        self.order = sorted(set(rooms))
        self.index = {r: i for i, r in enumerate(self.order)}
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, len(self.order), size=(resamples, len(self.order)))
        self.counts = np.zeros((resamples, len(self.order)))
        np.add.at(self.counts, (np.arange(resamples)[:, None], draws), 1)

    def means(self, values: Sequence[float], rooms: Sequence[str]) -> np.ndarray:
        """The mean of ``values`` in every resample; nan where no drawn room has a unit."""
        idx = np.array([self.index[r] for r in rooms], dtype=int)
        total = np.bincount(idx, weights=np.asarray(values, float), minlength=len(self.order))
        n = np.bincount(idx, minlength=len(self.order)).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (self.counts @ total) / (self.counts @ n)


def interval(boot: np.ndarray, level: float = LEVEL) -> tuple[float, float]:
    """Percentile interval, ignoring resamples where the quantity is undefined."""
    tail = (1 - level) / 2 * 100
    if np.all(np.isnan(boot)):
        return math.nan, math.nan
    low, high = np.nanpercentile(boot, [tail, 100 - tail])
    return float(low), float(high)


def mcnemar_exact(n01: int, n10: int) -> float:
    """Exact two-sided McNemar p-value from the two discordant counts."""
    n = n01 + n10
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(n01, n10) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


# ------------------------------------------------------------------ analysis


@dataclass(frozen=True)
class Row:
    """One line of the output table."""

    model: str
    analysis: str  # descriptive, confirmatory, sensitivity or exploratory
    quantity: str
    estimate: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    supported: bool | None = None
    n: int | None = None
    n_rooms: int | None = None
    seed: int | None = None
    n01: int | None = None
    n10: int | None = None
    p_value: float | None = None
    note: str = ""


def _contrasts(run: ModelRun, info: Mapping[str, DialogueInfo], dialogues: Sequence[str],
               analysis: str, resamples: int, seed: int, note: str = "") -> list[Row]:
    rooms = [info[d].room for d in dialogues]
    boot = Bootstrap(rooms, resamples, seed)
    rows, above = [], {}
    for name, weights in CONTRASTS.items():
        values = [sum(w * run.dialogue_success(c, d) for c, w in weights.items())
                  for d in dialogues]
        low, high = interval(boot.means(values, rooms))
        above[name] = low > 0
        rows.append(Row(run.model, analysis, name, float(np.mean(values)), low, high,
                        n=len(dialogues), n_rooms=len(boot.order), note=note))
    for hyp, names in HYPOTHESES.items():
        rows.append(Row(run.model, analysis, hyp, supported=all(above[n] for n in names),
                        n=len(dialogues), n_rooms=len(boot.order), note=note))
    return rows


def _h4(run: ModelRun, info: Mapping[str, DialogueInfo], resamples: int,
        seed: int) -> list[Row]:
    turns = [(d, i) for d in run.dialogues for i in range(info[d].n_turns)]
    boot = Bootstrap([info[d].room for d in run.dialogues], resamples, seed)
    gain = {k: run.turn_success("B0", *k) - run.turn_success("A", *k) for k in turns}
    group = [k for k in turns if run.turn_type(*k) in H4_TYPES]
    other = [k for k in turns if run.turn_type(*k) not in H4_TYPES]
    rows = []
    means = {}
    for label, keys in (("correction, undo and reference turns", group),
                        ("other turns", other)):
        if not keys:
            rows.append(Row(run.model, "exploratory", f"H4: B0 - A turn success on {label}",
                            n=0, note="no such turns"))
            continue
        means[label] = boot.means([gain[k] for k in keys], [info[d].room for d, _ in keys])
        low, high = interval(means[label])
        rows.append(Row(run.model, "exploratory", f"H4: B0 - A turn success on {label}",
                        float(np.mean([gain[k] for k in keys])), low, high, n=len(keys),
                        n_rooms=len(boot.order)))
    if len(means) == 2:
        diff = means["correction, undo and reference turns"] - means["other turns"]
        undefined = int(np.isnan(diff).sum())
        low, high = interval(diff)
        rows.append(Row(
            run.model, "exploratory", "H4: (B0 - A) on correction, undo and reference turns "
            "minus on other turns", rows[0].estimate - rows[1].estimate, low, high,
            n=len(turns), n_rooms=len(boot.order),
            note=f"{undefined} resamples without one of the groups" if undefined else ""))
    ucr = {k: (a, b) for k in turns
           if (a := run.ucr("A", *k)) is not None and (b := run.ucr("B0", *k)) is not None}
    if ucr:
        values = [a - b for a, b in ucr.values()]
        low, high = interval(boot.means(values, [info[d].room for d, _ in ucr]))
        rows.append(Row(run.model, "exploratory", "H4: UCR(A) - UCR(B0)", float(np.mean(values)),
                        low, high, n=len(ucr), n_rooms=len(boot.order),
                        note="mean over turns with non-targets"))
    return rows


def _mcnemar(run: ModelRun) -> list[Row]:
    rows = []
    for x, y in MCNEMAR_PAIRS:
        for s in run.seeds:
            n01 = sum(not run.chain(x, d, s) and run.chain(y, d, s) for d in run.dialogues)
            n10 = sum(run.chain(x, d, s) and not run.chain(y, d, s) for d in run.dialogues)
            rows.append(Row(run.model, "exploratory", f"McNemar: {y} vs {x}", n=len(run.dialogues),
                            seed=s, n01=n01, n10=n10, p_value=mcnemar_exact(n01, n10),
                            note=f"n01: only {y} succeeds; n10: only {x} succeeds"))
    return rows


def analyse(run: ModelRun, info: Mapping[str, DialogueInfo], resamples: int = RESAMPLES,
            seed: int = BOOTSTRAP_SEED) -> list[Row]:
    """Every pre-registered quantity for one model."""
    rooms = {info[d].room for d in run.dialogues}
    n_turns = sum(info[d].n_turns for d in run.dialogues)
    rows = []
    for c in CONDITIONS:
        rows.append(Row(run.model, "descriptive", f"dialogue success {c}",
                        float(np.mean([run.dialogue_success(c, d) for d in run.dialogues])),
                        n=len(run.dialogues), n_rooms=len(rooms)))
        rows.append(Row(run.model, "descriptive", f"turn success {c}",
                        float(np.mean([run.turn_success(c, d, i) for d in run.dialogues
                                       for i in range(info[d].n_turns)])),
                        n=n_turns, n_rooms=len(rooms)))
    rows += _contrasts(run, info, run.dialogues, "confirmatory", resamples, seed)
    kept = [d for d in run.dialogues if d not in HINDSIGHT]
    left_out = len(run.dialogues) - len(kept)
    rows += _contrasts(run, info, kept, "sensitivity", resamples, seed,
                       note=f"without the {left_out} hindsight dialogue(s) in this run")
    rows += _h4(run, info, resamples, seed)
    rows += _mcnemar(run)
    return rows


# ------------------------------------------------------------------ output


def _num(v: float | None, signed: bool = False) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{v:+.3f}" if signed else f"{v:.3f}"


def report(run: ModelRun, rows: Sequence[Row]) -> str:
    """A readable summary of one model's rows."""
    first = next(r for r in rows if r.analysis == "confirmatory")
    out = [f"{run.model}: {first.n} dialogues in {first.n_rooms} rooms, seeds "
           f"{', '.join(map(str, run.seeds))}"]
    for what in ("dialogue success", "turn success"):
        out.append(f"  {what:17}" + "".join(
            f"{r.quantity.split()[-1]:>5} {_num(r.estimate)}  " for r in rows
            if r.analysis == "descriptive" and r.quantity.startswith(what)))
    for analysis in ("confirmatory", "sensitivity"):
        part = [r for r in rows if r.analysis == analysis]
        head = (f"{analysis} (95% room-clustered bootstrap, {RESAMPLES} resamples)"
                if analysis == "confirmatory" else f"{analysis}: {part[0].note}, "
                f"{part[0].n} dialogues")
        out.append(f"  {head}")
        for r in part:
            if r.quantity in HYPOTHESES:
                continue
            out.append(f"    {r.quantity:26} {_num(r.estimate, True)}  "
                       f"[{_num(r.ci_low, True)}, {_num(r.ci_high, True)}]")
        out.append("    supported: " + ", ".join(
            f"{r.quantity} {'yes' if r.supported else 'no'}" for r in part
            if r.quantity in HYPOTHESES))
    out.append("  exploratory")
    for r in rows:
        if r.analysis != "exploratory":
            continue
        if r.p_value is not None:
            out.append(f"    {r.quantity}, seed {r.seed}: {r.n01} vs {r.n10}, "
                       f"p = {r.p_value:.3f}")
        else:
            out.append(f"    {r.quantity}: {_num(r.estimate, True)}  "
                       f"[{_num(r.ci_low, True)}, {_num(r.ci_high, True)}]"
                       + (f"  ({r.note})" if r.note else ""))
    return "\n".join(out)


def write_rows(rows: Iterable[Row], path: Path) -> None:
    names = [f.name for f in fields(Row)]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=names, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else int(v) if isinstance(v, bool) else v)
                        for k, v in asdict(r).items()})


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="c5.stats", description=__doc__.split("\n")[0])
    p.add_argument("run_dir", type=Path, help="run directory with scores.csv "
                   "(python -m c5.evaluate score)")
    p.add_argument("--tasks-dir", type=Path, default=Path("tasks"))
    p.add_argument("--out", type=Path, default=None,
                   help="CSV of every quantity (default: <run_dir>/stats.csv)")
    p.add_argument("--figures", action="store_true",
                   help="also draw the figures into <run_dir>/figures/")
    args = p.parse_args(argv)
    scores = args.run_dir / "scores.csv"
    if not scores.exists():
        print(f"{scores} not found: score the run first (python -m c5.evaluate score)")
        return 2
    with scores.open(encoding="utf-8", newline="") as f:
        score_rows = list(csv.DictReader(f))
    info = dialogue_info(args.tasks_dir)
    try:
        runs = load_runs(score_rows, info)
    except IncompleteRun as e:
        print(f"{scores}: not analysed, the run is incomplete or unpaired:")
        for line in e.problems:
            print(f"  {line}")
        return 1
    rows: list[Row] = []
    for run in runs.values():
        model_rows = analyse(run, info)
        rows += model_rows
        print(report(run, model_rows))
        if args.figures:
            from c5.figures import write_figures

            fig_dir = args.run_dir / "figures"
            if len(runs) > 1:
                fig_dir = fig_dir / run.model.replace("/", "_")
            pngs = write_figures(run, model_rows, info, score_rows, fig_dir)
            print(f"{len(pngs)} figures written to {fig_dir}")
    out = args.out or args.run_dir / "stats.csv"
    write_rows(rows, out)
    print(f"{len(rows)} rows written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
