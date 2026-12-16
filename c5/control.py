"""Repair control (exploratory): condition A+S against the main run of the same model.

A+S asks exactly as A and snaps every changed object to the nearest physically valid pose
(``c5.repair``). Its cells are paired with the main run's cells (same dialogues and seeds), and
dialogue success is compared with the pre-registered room-clustered bootstrap
(``c5.stats``). Not part of the pre-registered analysis.

* ``A+S - A``: what physical snapping alone adds to Direct.
* ``B0 - A+S``: what Typed adds beyond physical snapping.
* ``A+C - A+S``: checker feedback against mechanical snapping.

Dialogue success is also given counting goals only, since snapping can move an object off the
relation it was placed for.

``python -m c5.control runs/<repair run> --main runs/<main run> [--tasks-dir tasks]``
writes ``control.csv`` into the repair run's directory.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np

from c5 import stats as st

CONTROL = "A+S"
CONDITIONS = (*st.CONDITIONS, CONTROL)
CONTRASTS: dict[str, dict[str, int]] = {
    "A+S - A": {"A+S": 1, "A": -1},
    "B0 - A+S": {"B0": 1, "A+S": -1},
    "A+C - A+S": {"A+C": 1, "A+S": -1},
}
Rule = Callable[[Mapping[str, str]], bool]


def full(row: Mapping[str, str]) -> bool:
    return st.turn_result(row).success


def goals_only(row: Mapping[str, str]) -> bool:
    return row["all_goal"] == "1"


def dialogue_success(rows: Iterable[Mapping[str, str]], rule: Rule,
                     info: Mapping[str, st.DialogueInfo]) -> dict[tuple[str, str], float]:
    """(condition, dialogue) -> chain success averaged over seeds. Raises ``IncompleteRun``
    unless every condition has every turn of the same dialogues and seeds."""
    turns: dict[tuple[str, str, int], dict[int, bool]] = defaultdict(dict)
    model = set()
    for r in rows:
        if r["condition"] in CONDITIONS:
            turns[r["condition"], r["dialogue_id"], int(r["seed"])][int(r["turn_idx"])] = rule(r)
            model.add(r["model"])
    problems = [f"more than one model: {sorted(model)}"] if len(model) > 1 else []
    if unknown := sorted({d for _, d, _ in turns} - set(info)):
        raise st.IncompleteRun([f"no task file for {len(unknown)} dialogue(s), e.g. {unknown[0]}",
                                *problems])
    cells = {c: {(d, s) for (cc, d, s) in turns if cc == c} for c in CONDITIONS}
    every = set().union(*cells.values())
    problems += [f"{c}: {len(every - cells[c])} dialogue-seed pairs missing"
                 for c in CONDITIONS if every - cells[c]]
    problems += [f"{c} seed {s} {d}: {len(t)} of {info[d].n_turns} turns"
                 for (c, d, s), t in turns.items() if sorted(t) != list(range(info[d].n_turns))]
    if problems:
        raise st.IncompleteRun(problems)
    chains: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for (c, d, _), t in turns.items():
        chains[c, d].append(all(t.values()))
    return {k: float(np.mean(v)) for k, v in chains.items()}


def control_rows(rows: Sequence[Mapping[str, str]], info: Mapping[str, st.DialogueInfo],
                 resamples: int = st.RESAMPLES) -> list[st.Row]:
    model = rows[0]["model"]
    out = []
    for label, rule in (("", full), ("goals only: ", goals_only)):
        ds = dialogue_success(rows, rule, info)
        dialogues = sorted({d for _, d in ds})
        rooms = [info[d].room for d in dialogues]
        boot = st.Bootstrap(rooms, resamples, st.BOOTSTRAP_SEED)
        for c in CONDITIONS:
            values = [ds[c, d] for d in dialogues]
            low, high = st.interval(boot.means(values, rooms))
            out.append(st.Row(model, "exploratory", f"{label}dialogue success {c}",
                              float(np.mean(values)), low, high, n=len(dialogues),
                              n_rooms=len(set(rooms))))
        for name, weights in CONTRASTS.items():
            values = [sum(w * ds[c, d] for c, w in weights.items()) for d in dialogues]
            low, high = st.interval(boot.means(values, rooms))
            out.append(st.Row(model, "exploratory", f"{label}{name}", float(np.mean(values)),
                              low, high, n=len(dialogues), n_rooms=len(set(rooms))))
    return out


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m c5.control", description=__doc__.split("\n")[0])
    p.add_argument("run_dir", type=Path, help="the A+S run, scored (python -m c5.evaluate score)")
    p.add_argument("--main", type=Path, required=True, help="the main run of the same model")
    p.add_argument("--tasks-dir", type=Path, default=Path("tasks"))
    args = p.parse_args(argv)
    for d in (args.run_dir, args.main):
        if not (d / "scores.csv").exists():
            print(f"{d / 'scores.csv'} not found: score the run first", file=sys.stderr)
            return 1
    rows = _read(args.main / "scores.csv") + _read(args.run_dir / "scores.csv")
    try:
        out = control_rows(rows, st.dialogue_info(args.tasks_dir))
    except st.IncompleteRun as e:
        print(f"not compared: {e.problems[0]}", file=sys.stderr)
        return 1
    print(f"{out[0].model} (exploratory repair control)")
    for r in out:
        ci = f"  [{st._num(r.ci_low, True)}, {st._num(r.ci_high, True)}]" if r.ci_low is not None \
            else ""
        print(f"  {r.quantity:36} {st._num(r.estimate, ' - ' in r.quantity)}{ci}")
    st.write_rows(out, args.run_dir / "control.csv")
    print(f"{len(out)} rows written to {args.run_dir / 'control.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
