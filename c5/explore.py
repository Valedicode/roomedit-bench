"""Robustness checks of one scored run. Every result here is exploratory: none of it is in the
pre-registered analysis (docs/prereg.md), and none of it changes a confirmatory result.

1. **Collision tolerance.** Turn success and H1 to H3 again with collisions counted above
   0, 1, 2 (the ``relations.md`` threshold), 5 and 10 cm of interpenetration.
2. **Room-level tests.** Each contrast averaged per room (12 units), with an exact sign-flip
   test (every one of the 2^rooms sign patterns) and a t-interval, next to the bootstrap.
3. **What dialogues fail on.** Dialogue success counting goals only, and for each failed
   dialogue the reasons of its first failed turn (goal, standing, physical).
4. **New failures only.** A turn fails only on what it breaks itself: a missed goal, a
   standing constraint kept in the turn before, or a physical violation (colliding pair, object
   out of bounds, blocked door) the scene before did not have. Only turn success can change:
   a dialogue's first failed turn always fails on something new, so dialogue success under
   this rule equals the pre-registered one. Also dialogue success per seed.

The run is re-scored with ``c5.evaluate`` (which alone reads gold); this module only combines
its per-turn scores.

``python -m c5.explore runs/<run> [--tasks-dir tasks] [--out runs/<run>/explore.csv]``
"""

from __future__ import annotations

import argparse
import itertools
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
from scipy import stats as sps

from c5 import evaluate as ev
from c5 import stats as st

TOLERANCES_M = (0.0, 0.01, 0.02, 0.05, 0.10)
CellKey = tuple[str, str, int]  # (condition, dialogue, seed)
Success = Callable[[ev.CellScore, int], bool]  # (cell, turn index) -> turn succeeds


# ------------------------------------------------------------------ turn rules


def default_success(cell: ev.CellScore, t: int) -> bool:
    return ev.turn_success(cell.turns[t])


def goal_only(cell: ev.CellScore, t: int) -> bool:
    return cell.turns[t].all_goal


def with_tolerance(tol: float) -> Success:
    """Turn success with collisions counted above ``tol`` metres."""
    def success(cell: ev.CellScore, t: int) -> bool:
        s = cell.turns[t]
        phys = s.physical
        if tol == ev.COLLISION_M:
            ok = phys.ok
        else:
            ok = (not phys.out_of_bounds and not phys.blocked_doors
                  and not ev.collisions(cell.logs[t].scene_after, tol))
        return s.all_goal and ok and s.standing_kept == s.standing_total
    return success


def violations(p: ev.Physical) -> set[tuple[str, ...]]:
    return ({("collision", *pair) for pair in p.collisions}
            | {("bounds", o) for o in p.out_of_bounds} | {("door", d) for d in p.blocked_doors})


def new_standing_breaks(cell: ev.CellScore, t: int) -> set[str]:
    """Standing constraints broken at turn t that held at turn t - 1."""
    if t == 0:
        return set()
    prev = cell.turns[t - 1]
    held_before = {**prev.goals, **prev.standing}
    return {c for c, ok in cell.turns[t].standing.items() if not ok and held_before.get(c, True)}


def new_failures_only(cell: ev.CellScore, t: int) -> bool:
    s = cell.turns[t]
    before = violations(cell.turns[t - 1].physical) if t else set()
    return (s.all_goal and not new_standing_breaks(cell, t)
            and not (violations(s.physical) - before))


def failure_reasons(cell: ev.CellScore, t: int) -> str:
    s = cell.turns[t]
    return "+".join(name for name, failed in (
        ("goal", not s.all_goal), ("standing", s.standing_kept < s.standing_total),
        ("physical", not s.physical_ok)) if failed)


# ------------------------------------------------------------------ building runs


def cells_by_key(cells: Sequence[ev.CellScore]) -> dict[CellKey, ev.CellScore]:
    return {(c.logs[0].condition, c.logs[0].dialogue_id, c.logs[0].seed): c for c in cells}


def model_run(cells: Mapping[CellKey, ev.CellScore], info: Mapping[str, st.DialogueInfo],
              success: Success) -> st.ModelRun:
    """The run as ``c5.stats`` sees it, with turn success decided by ``success``."""
    rows = []
    for (cond, did, seed), cell in cells.items():
        for t, s in enumerate(cell.turns):
            ok = success(cell, t)
            rows.append({"model": cell.logs[0].model, "condition": cond, "seed": str(seed),
                         "dialogue_id": did, "turn_idx": str(t), "turn_type": s.turn_type,
                         "all_goal": "1" if ok else "0", "physical_ok": "1",
                         "standing_kept": "0", "standing_total": "0",
                         "non_targets": "", "unintended": ""})
    (run,) = st.load_runs(rows, info).values()
    return run


# ------------------------------------------------------------------ analyses


def success_rows(run: st.ModelRun, info: Mapping[str, st.DialogueInfo], label: str,
                 resamples: int) -> list[st.Row]:
    """Dialogue and turn success per condition and the H1 to H3 contrasts under one rule."""
    rows = []
    for c in st.CONDITIONS:
        rows.append(st.Row(run.model, "exploratory", f"{label}: dialogue success {c}",
                           float(np.mean([run.dialogue_success(c, d) for d in run.dialogues])),
                           n=len(run.dialogues)))
        rows.append(st.Row(run.model, "exploratory", f"{label}: turn success {c}",
                           float(np.mean([run.turn_success(c, d, i) for d in run.dialogues
                                          for i in range(info[d].n_turns)]))))
    for r in st._contrasts(run, info, run.dialogues, "exploratory", resamples,
                           st.BOOTSTRAP_SEED):
        if r.quantity not in st.HYPOTHESES:
            rows.append(st.Row(r.model, r.analysis, f"{label}: {r.quantity}", r.estimate,
                               r.ci_low, r.ci_high, n=r.n, n_rooms=r.n_rooms))
    return rows


def sign_flip_p(values: Sequence[float]) -> float:
    """Exact two-sided sign-flip p-value of the mean of ``values`` against 0."""
    v = np.asarray(values, float)
    signs = np.array(list(itertools.product((1, -1), repeat=len(v))))
    means = np.abs(signs @ v) / len(v)
    return float(np.mean(means >= abs(v.mean()) - 1e-12))


def room_level_rows(run: st.ModelRun, info: Mapping[str, st.DialogueInfo]) -> list[st.Row]:
    rows = []
    rooms = sorted({info[d].room for d in run.dialogues})
    for name, weights in st.CONTRASTS.items():
        per_room = []
        for room in rooms:
            ds = [d for d in run.dialogues if info[d].room == room]
            per_room.append(float(np.mean([
                sum(w * run.dialogue_success(c, d) for c, w in weights.items()) for d in ds])))
        k = len(per_room)
        mean = float(np.mean(per_room))
        half = (float(sps.t.ppf(1 - (1 - st.LEVEL) / 2, k - 1) * np.std(per_room, ddof=1)
                      / np.sqrt(k)) if k > 1 else float("nan"))
        rows.append(st.Row(run.model, "exploratory", f"room level: {name}", mean, mean - half,
                           mean + half, n_rooms=k, p_value=sign_flip_p(per_room),
                           note="t-interval over room means; exact sign-flip p"))
    return rows


def first_failure_rows(cells: Mapping[CellKey, ev.CellScore], model: str) -> list[st.Row]:
    rows = []
    for c in st.CONDITIONS:
        reasons: Counter[str] = Counter()
        for (cond, _, _), cell in cells.items():
            if cond != c:
                continue
            first = next((t for t in range(len(cell.turns)) if not default_success(cell, t)),
                         None)
            if first is not None:
                reasons[failure_reasons(cell, first)] += 1
        total = sum(reasons.values())
        for reason, n in sorted(reasons.items(), key=lambda x: (-x[1], x[0])):
            rows.append(st.Row(model, "exploratory", f"first failure {c}: {reason}",
                               n / total, n=n, note=f"of {total} failed dialogue runs"))
    return rows


def new_failure_rows(cells: Mapping[CellKey, ev.CellScore], info: Mapping[str, st.DialogueInfo],
                     run: st.ModelRun) -> list[st.Row]:
    rows = []
    for c in st.CONDITIONS:
        turns = [(cell, t) for (cond, _, _), cell in cells.items() if cond == c
                 for t in range(len(cell.turns))]
        carried = sum(not default_success(cell, t) and new_failures_only(cell, t)
                      for cell, t in turns)
        rows.append(st.Row(run.model, "exploratory", f"new failures only: turn success {c}",
                           float(np.mean([run.turn_success(c, d, i) for d in run.dialogues
                                          for i in range(info[d].n_turns)])),
                           n=len(turns)))
        rows.append(st.Row(run.model, "exploratory",
                           f"new failures only: turns failing only on carried-over failures {c}",
                           carried / len(turns), n=carried, note=f"of {len(turns)} turns"))
    return rows


def per_seed_rows(run: st.ModelRun) -> list[st.Row]:
    rows = []
    for s in run.seeds:
        rate = {c: float(np.mean([run.chain(c, d, s) for d in run.dialogues]))
                for c in st.CONDITIONS}
        for c in st.CONDITIONS:
            rows.append(st.Row(run.model, "exploratory", f"per seed: dialogue success {c}",
                               rate[c], n=len(run.dialogues), seed=s))
        for name, weights in st.CONTRASTS.items():
            rows.append(st.Row(run.model, "exploratory", f"per seed: {name}",
                               sum(w * rate[c] for c, w in weights.items()),
                               n=len(run.dialogues), seed=s))
    return rows


def explore(cells: Sequence[ev.CellScore], info: Mapping[str, st.DialogueInfo],
            resamples: int = st.RESAMPLES) -> list[st.Row]:
    by_key = cells_by_key(cells)
    default = model_run(by_key, info, default_success)
    rows: list[st.Row] = []
    for tol in TOLERANCES_M:
        run = model_run(by_key, info, with_tolerance(tol))
        rows += success_rows(run, info, f"collision > {tol * 100:g} cm", resamples)
    rows += room_level_rows(default, info)
    rows += success_rows(model_run(by_key, info, goal_only), info, "goals only", resamples)
    rows += first_failure_rows(by_key, default.model)
    rows += new_failure_rows(by_key, info, model_run(by_key, info, new_failures_only))
    rows += per_seed_rows(default)
    return rows


def report(rows: Sequence[st.Row]) -> str:
    out = [f"{rows[0].model} (exploratory)"]
    for r in rows:
        if ((" turn success " in r.quantity and not r.quantity.startswith("new failures"))
                or r.quantity.startswith("per seed: dialogue")):
            continue
        line = f"  {r.quantity:58} {st._num(r.estimate, ' - ' in r.quantity)}"
        if r.ci_low is not None:
            line += f"  [{st._num(r.ci_low, True)}, {st._num(r.ci_high, True)}]"
        if r.p_value is not None:
            line += f"  p = {r.p_value:.3f}"
        if (r.quantity.startswith("first failure")
                or "carried-over" in r.quantity or r.seed is not None):
            line += f"  (n = {r.n}{f', seed {r.seed}' if r.seed is not None else ''})"
        out.append(line)
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m c5.explore", description=__doc__.split("\n")[0])
    p.add_argument("run_dir", type=Path)
    p.add_argument("--tasks-dir", type=Path, default=Path("tasks"))
    p.add_argument("--out", type=Path, help="default: <run_dir>/explore.csv")
    args = p.parse_args(argv)
    cells, problems = ev.score_run(args.run_dir, args.tasks_dir)
    if problems:
        print(f"{len(problems)} problem(s) scoring {args.run_dir}, first: {problems[0]}",
              file=sys.stderr)
        return 1
    info = st.dialogue_info(args.tasks_dir)
    try:
        rows = explore(cells, info)
    except st.IncompleteRun as e:
        print(f"not analysed, the run is incomplete or unpaired: {e.problems[0]}",
              file=sys.stderr)
        return 1
    print(report(rows))
    out = args.out or args.run_dir / "explore.csv"
    st.write_rows(rows, out)
    print(f"{len(rows)} rows written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
