"""Check that a run's logs follow from the call cache and the current code.

``python -m c5.replay_check runs/<run> [--tasks-dir tasks] [--cache runs/llm_cache.sqlite]``

Every cell of the run is run again into a temporary directory with a cache-only client: no
model is called, no key is needed and the cache file is not changed. Each replayed log line is
compared with the committed one. A cell that needs a call that is not cached stops at that turn
and is reported with the turns it matched before it. Exit status 0 only when every cell matches.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from c5.llm import CacheMiss, LLMClient, OpenRouterBackend
from c5.run import load_tasks, run_cell
from c5.scene import Task


@dataclass
class CellCheck:
    name: str
    turns: int  # turns in the committed log
    matched: int  # leading turns whose replayed line is identical
    problem: str | None = None  # None when every turn matched

    @property
    def ok(self) -> bool:
        return self.problem is None


def check_cell(
    client: LLMClient, path: Path, tasks: dict[str, Task], out_dir: Path,
    temperature: float | None,
) -> CellCheck:
    committed = path.read_text(encoding="utf-8").splitlines()
    first = json.loads(committed[0])
    problem = None
    try:
        run_cell(client, out_dir, model=first["model"], condition=first["condition"],
                 seed=first["seed"], task=tasks[first["dialogue_id"]], temperature=temperature)
    except CacheMiss as e:
        problem = f"not cached: {e}"
    replayed_path = out_dir / path.name
    replayed = (replayed_path.read_text(encoding="utf-8").splitlines()
                if replayed_path.exists() else [])
    matched = 0
    for a, b in zip(replayed, committed, strict=False):
        if a != b:
            break
        matched += 1
    if matched < len(replayed) or (problem is None and len(replayed) != len(committed)):
        problem = f"turn {matched} differs"  # the first divergence, even if a miss followed
    elif problem is not None:
        problem = f"turn {len(replayed)} {problem}"
    return CellCheck(path.name, len(committed), matched, problem)


def check_run(run_dir: Path, tasks_dir: Path, cache: Path, workers: int = 8) -> list[CellCheck]:
    config = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))["config"]
    backend = OpenRouterBackend()
    for model, pin in (config.get("provider") or {}).items():
        if backend.pin_for(model) != pin:
            raise SystemExit(f"{model}: the run used provider {pin!r}, c5/models.py now pins "
                             f"{backend.pin_for(model)!r}; the cache keys would not match")
    client = LLMClient(backend, cache, cache_only=True)
    tasks = {t.dialogue.id: t for t in load_tasks(tasks_dir, config["split"])}
    paths = sorted(run_dir.glob("*.jsonl"))
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=workers) as pool:
        out = Path(tmp)
        return list(pool.map(
            lambda p: check_cell(client, p, tasks, out, config["temperature"]), paths))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="c5.replay_check", description=__doc__.split("\n")[0])
    p.add_argument("run_dir", type=Path)
    p.add_argument("--tasks-dir", type=Path, default=Path("tasks"))
    p.add_argument("--cache", type=Path, default=Path("runs") / "llm_cache.sqlite")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args(argv)
    checks = check_run(args.run_dir, args.tasks_dir, args.cache, args.workers)
    bad = [c for c in checks if not c.ok]
    turns = sum(c.turns for c in checks)
    matched = sum(c.matched for c in checks)
    print(f"{args.run_dir}: {len(checks) - len(bad)} of {len(checks)} cells and {matched} of "
          f"{turns} turns replay identically from the cache")
    for c in bad:
        print(f"  {c.name}: {c.problem} ({c.matched} of {c.turns} turns matched)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
