"""Export the demo API's replay data as static JSON, for a build of ``web/`` without a server.

Every file is the body the running API (``c5.api``) returns for one GET request, fetched
through FastAPI's test client, so the static demo shows exactly what the live one does.
Live sessions need a model and are not exported.

Layout under ``--out`` (default ``web/public/data``), mirroring ``/api/...``:

    health.json  tasks.json  catalogue.json  runs.json
    tasks/<dialogue>.json
    runs/<run>/cells.json
    runs/<run>/cells/<cell>.json        ("+" in a cell name becomes "_plus_")
    runs/<run>/scores/<dialogue>.json

``python -m c5.export_static [--runs test-flash ...] [--tasks-dir tasks] [--runs-dir runs]
[--out web/public/data]``
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import quote

from fastapi.testclient import TestClient

from c5.api import create_app
from c5.llm import LLMClient

DEFAULT_RUNS = ("test-flash", "test-ember", "test-mistral-small")
STATIC_BACKEND = "static"


def file_name(name: str) -> str:
    """A name that every static host serves as written (``web/src/lab/api.ts`` does the same)."""
    return name.replace("+", "_plus_")


def _no_client() -> tuple[LLMClient, str]:
    raise RuntimeError("the static export never starts a live session")


def export(runs: Sequence[str], tasks_dir: Path, runs_dir: Path, out: Path) -> dict[str, int]:
    """Write every file; returns counts of what was written."""
    app = create_app(tasks_dir, runs_dir, client_factory=_no_client)
    http = TestClient(app)

    def get(path: str):
        r = http.get(path)
        if r.status_code != 200:
            raise ValueError(f"GET {path}: {r.status_code} {r.text[:200]}")
        return r.json()

    def write(rel: str, body) -> None:
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(body, separators=(",", ":"), sort_keys=True), "utf-8",
                     newline="\n")

    if out.exists():
        shutil.rmtree(out)
    available = {r["run_id"] for r in get("/api/runs")}
    if missing := [r for r in runs if r not in available]:
        raise ValueError(f"no logs for run(s) {', '.join(missing)} in {runs_dir}")
    write("health.json", {**get("/api/health"), "backend": STATIC_BACKEND})
    tasks = get("/api/tasks")
    write("tasks.json", tasks)
    write("catalogue.json", get("/api/catalogue"))
    write("runs.json", [r for r in get("/api/runs") if r["run_id"] in runs])
    for t in tasks:
        write(f"tasks/{t['dialogue_id']}.json", get(f"/api/tasks/{quote(t['dialogue_id'])}"))
    counts = {"tasks": len(tasks), "runs": len(runs), "cells": 0, "scores": 0}
    for run in runs:
        cells = get(f"/api/runs/{run}/cells")
        write(f"runs/{run}/cells.json", cells)
        for c in cells:
            write(f"runs/{run}/cells/{file_name(c['cell'])}.json",
                  get(f"/api/runs/{run}/cells/{quote(c['cell'])}"))
        counts["cells"] += len(cells)
        for d in sorted({c["dialogue_id"] for c in cells}):
            write(f"runs/{run}/scores/{d}.json",
                  get(f"/api/runs/{run}/scores?dialogue_id={quote(d)}"))
            counts["scores"] += 1
    return counts


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m c5.export_static",
                                description=__doc__.split("\n")[0])
    p.add_argument("--runs", nargs="+", default=list(DEFAULT_RUNS))
    p.add_argument("--tasks-dir", type=Path, default=Path("tasks"))
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("web") / "public" / "data")
    args = p.parse_args(argv)
    try:
        counts = export(args.runs, args.tasks_dir, args.runs_dir, args.out)
    except (OSError, ValueError) as e:
        print(f"not exported: {e}", file=sys.stderr)
        return 1
    size = sum(f.stat().st_size for f in args.out.rglob("*") if f.is_file())
    print(f"{counts['cells']} cells of {counts['runs']} run(s), {counts['tasks']} tasks, "
          f"{size / 1e6:.1f} MB written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

