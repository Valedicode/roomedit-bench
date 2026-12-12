"""Secondary metrics of one run, per condition (docs/prereg.md, "Metrics").

Every number here is descriptive and exploratory: the prereg has no interval or test for the
secondary metrics. Most come from the evaluator's ``scores.csv``; calls, tokens, parse failures
and calls to success come from the turn logs, which the evaluator does not copy.

Definitions, pooled over every dialogue and seed of a condition:

- **All-Goal**: share of turns with every goal met.
- **GF**: mean over turns of goals met / goals.
- **PR**: mean over turns with standing constraints of kept / standing.
- **UCR**: mean over turns with non-targets of changed non-targets / non-targets.
- **Untargeted displacement**: mean centre shift (m) of the non-targets still present.
- **Retention (final turn)**: standing constraints kept at each cell's last turn, summed over
  cells, with the count (docs/gold-format.md §6).
- **Invalid placements**: share of turns whose scene has a collision, an object out of bounds,
  a blocked door, or any of the three.
- **Reference accuracy**: share of reference turns scored correct.
- **Turns to first failure**: per cell, the number of turns that succeed before the first one
  that does not (all of them for a successful dialogue); turn success as in ``c5.stats``.
- **Calls to success**: over the turns that succeed, the number of model calls up to and
  including the committed one.
- **Parse failures**: share of model calls whose reply failed schema validation; no-op turns
  are the turns where no call gave a valid reply.
- **Calls, tokens, latency, cost**: means per turn; cost also as the total of the condition.

``python -m c5.secondary runs/<run> [--out-dir runs/<run>]`` writes ``secondary.csv`` and
``secondary.tex``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from c5.stats import CONDITIONS, turn_result

Key = tuple[str, int, str]  # (condition, seed, dialogue_id)


@dataclass(frozen=True)
class Metric:
    name: str
    label: str  # for the LaTeX table
    value: float | None
    count: str  # what the value is over, e.g. "403 turns" or "38/40"


@dataclass(frozen=True)
class LogTurn:
    calls: int
    parse_failures: int
    committed: int | None
    prompt_tokens: int
    completion_tokens: int


def log_turns(run_dir: Path) -> dict[tuple[str, int, str, int], LogTurn]:
    """Per turn, the call counts and tokens of every ``*.jsonl`` cell in a run."""
    out = {}
    for path in sorted(run_dir.glob("*.jsonl")):
        for line in path.read_text("utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            out[d["condition"], d["seed"], d["dialogue_id"], d["turn_idx"]] = LogTurn(
                calls=len(d["attempts"]),
                parse_failures=sum(not a["schema_valid"] for a in d["attempts"]),
                committed=d["committed"],
                prompt_tokens=d["tokens"]["prompt"],
                completion_tokens=d["tokens"]["completion"],
            )
    return out


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _share(flags: Sequence[bool]) -> float | None:
    return _mean([float(f) for f in flags])


def condition_metrics(rows: Sequence[Mapping[str, str]],
                      logs: Mapping[tuple[str, int, str, int], LogTurn]) -> list[Metric]:
    """The secondary metrics of one condition's score rows (every turn of every cell)."""
    def num(r: Mapping[str, str], k: str) -> int:
        return int(r[k])

    n = len(rows)
    turns = f"{n} turns"
    cells: dict[Key, list[Mapping[str, str]]] = defaultdict(list)
    for r in rows:
        cells[r["condition"], int(r["seed"]), r["dialogue_id"]].append(r)
    for c in cells.values():
        c.sort(key=lambda r: int(r["turn_idx"]))
    lt = [logs[r["condition"], int(r["seed"]), r["dialogue_id"], int(r["turn_idx"])]
          for r in rows]
    success = [turn_result(r).success for r in rows]

    gf = [num(r, "goals_met") / num(r, "goals_total") for r in rows if num(r, "goals_total")]
    pr = [num(r, "standing_kept") / num(r, "standing_total")
          for r in rows if num(r, "standing_total")]
    ucr = [num(r, "unintended") / num(r, "non_targets")
           for r in rows if r["non_targets"] not in ("", "0")]
    disp = [float(r["untargeted_displacement"]) for r in rows if r["untargeted_displacement"]]
    final = [c[-1] for c in cells.values()]
    kept = sum(num(r, "standing_kept") for r in final)
    standing = sum(num(r, "standing_total") for r in final)
    ref = [r["reference_correct"] == "1" for r in rows if r["turn_type"] == "reference"]

    first_fail = []
    for c in cells.values():
        k = 0
        while k < len(c) and turn_result(c[k]).success:
            k += 1
        first_fail.append(float(k))
    to_success = [float(t.committed + 1) for t, ok in zip(lt, success, strict=True)
                  if ok and t.committed is not None]
    calls = sum(t.calls for t in lt)
    cost = [float(r["cost"]) for r in rows]

    return [
        Metric("all_goal", "All-Goal", _share([r["all_goal"] == "1" for r in rows]), turns),
        Metric("gf", "Goal fraction (GF)", _mean(gf), f"{len(gf)} turns"),
        Metric("pr", "Preservation rate (PR)", _mean(pr), f"{len(pr)} turns"),
        Metric("ucr", "Unintended-change rate (UCR)", _mean(ucr), f"{len(ucr)} turns"),
        Metric("untargeted_displacement_m", "Untargeted displacement (m)", _mean(disp),
               f"{len(disp)} turns"),
        Metric("retention_final", "Retention at the final turn",
               kept / standing if standing else None, f"{kept}/{standing}"),
        Metric("invalid_any", "Invalid placement, any",
               _share([r["physical_ok"] != "1" for r in rows]), turns),
        Metric("invalid_collision", "\\quad collision",
               _share([num(r, "collisions") > 0 for r in rows]), turns),
        Metric("invalid_bounds", "\\quad out of bounds",
               _share([num(r, "out_of_bounds") > 0 for r in rows]), turns),
        Metric("invalid_door", "\\quad door blocked",
               _share([num(r, "doors_blocked") > 0 for r in rows]), turns),
        Metric("reference_accuracy", "Reference accuracy", _share(ref), f"{len(ref)} turns"),
        Metric("turns_to_first_failure", "Turns before the first failure", _mean(first_fail),
               f"{len(first_fail)} dialogues"),
        Metric("calls_to_success", "Calls to a successful turn", _mean(to_success),
               f"{len(to_success)} turns"),
        Metric("parse_failure_rate", "Parse-failure rate (per call)",
               sum(t.parse_failures for t in lt) / calls if calls else None, f"{calls} calls"),
        Metric("no_op_turns", "No-op turns", _share([t.committed is None for t in lt]), turns),
        Metric("calls_per_turn", "Calls per turn", calls / n if n else None, turns),
        Metric("prompt_tokens_per_turn", "Prompt tokens per turn",
               _mean([float(t.prompt_tokens) for t in lt]), turns),
        Metric("completion_tokens_per_turn", "Completion tokens per turn",
               _mean([float(t.completion_tokens) for t in lt]), turns),
        Metric("latency_s_per_turn", "Latency per turn (s)",
               _mean([float(r["latency"]) for r in rows]), turns),
        Metric("cost_usd_per_turn", "Cost per turn (\\$)", _mean(cost), turns),
        Metric("cost_usd_total", "Cost, total (\\$)", sum(cost), turns),
    ]


def run_metrics(rows: Iterable[Mapping[str, str]],
                logs: Mapping[tuple[str, int, str, int], LogTurn]) -> dict[str, list[Metric]]:
    """Condition -> metrics: the four of the design in their order, then any other (A+S)."""
    by_cond: dict[str, list[Mapping[str, str]]] = defaultdict(list)
    for r in rows:
        by_cond[r["condition"]].append(r)
    order = [c for c in CONDITIONS if c in by_cond] + sorted(set(by_cond) - set(CONDITIONS))
    return {c: condition_metrics(by_cond[c], logs) for c in order}


def write_csv(model: str, metrics: Mapping[str, list[Metric]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["model", "condition", "metric", "value", "count"])
        for cond, ms in metrics.items():
            for m in ms:
                w.writerow([model, cond, m.name,
                            "" if m.value is None else f"{m.value:.6g}", m.count])


def _cell(name: str, v: float | None) -> str:
    if v is None:
        return "--"
    if "tokens" in name:
        return f"{v:,.0f}".replace(",", "{,}")
    if name in ("cost_usd_per_turn",):
        return f"{v:.5f}"
    if name in ("untargeted_displacement_m", "ucr", "parse_failure_rate", "no_op_turns"):
        return f"{v:.3f}"
    return f"{v:.2f}"


def write_tex(metrics: Mapping[str, list[Metric]], path: Path) -> None:
    """A booktabs table: one row per metric, one column per condition."""
    conds = list(metrics)
    lines = [
        "% Secondary metrics (exploratory, descriptive); written by c5.secondary.",
        f"\\begin{{tabular}}{{l{'r' * len(conds)}}}",
        "\\toprule",
        " & ".join(["Metric", *conds]) + " \\\\",
        "\\midrule",
    ]
    first = metrics[conds[0]]
    for i, m in enumerate(first):
        lines.append(" & ".join(
            [m.label, *(_cell(m.name, metrics[c][i].value) for c in conds)]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    path.write_text("\n".join(lines), "utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m c5.secondary", description=__doc__.split("\n")[0])
    p.add_argument("run_dir", type=Path)
    p.add_argument("--out-dir", type=Path, help="default: the run directory")
    args = p.parse_args(argv)
    scores = args.run_dir / "scores.csv"
    if not scores.exists():
        print(f"{scores} not found: run `python -m c5.evaluate score` first", file=sys.stderr)
        return 1
    with scores.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    models = {r["model"] for r in rows}
    if len(models) != 1:
        print(f"expected one model in {scores}, found {sorted(models)}", file=sys.stderr)
        return 1
    logs = log_turns(args.run_dir)
    missing = [r for r in rows
               if (r["condition"], int(r["seed"]), r["dialogue_id"], int(r["turn_idx"]))
               not in logs]
    if missing:
        r = missing[0]
        print(f"{len(missing)} scored turn(s) have no log line, e.g. {r['condition']} seed "
              f"{r['seed']} {r['dialogue_id']} turn {r['turn_idx']}", file=sys.stderr)
        return 1
    metrics = run_metrics(rows, logs)
    out = args.out_dir or args.run_dir
    write_csv(models.pop(), metrics, out / "secondary.csv")
    write_tex(metrics, out / "secondary.tex")
    print(f"wrote {out / 'secondary.csv'} and {out / 'secondary.tex'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
