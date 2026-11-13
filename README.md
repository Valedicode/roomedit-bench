# C5 RoomEdit

A 2×2 experiment on multi-turn language editing of 3D rooms.

|                         | Checker feedback off | Checker feedback on (≤ 2 retries) |
|-------------------------|----------------------|-----------------------------------|
| **Direct pose patch**   | `A`                  | `A+C`                             |
| **Typed action + solver** | `B0`               | `B`                               |

The model edits a room over a dialogue of turns (simple edits, references, corrections, undo).
Everything is scored against hidden constraint sets by an independent evaluator. All logic runs
on 2D oriented boxes on the floor plane; the web viewer is display only.

## Repository layout

```
c5/                 Python core
  scene.py            Pydantic v2 schemas (Room, Box, Scene, TypedAction, PosePatch, ...)
  export_schema.py    JSON Schema + TypeScript type export for the viewer
  geometry.py         oriented-box SAT, bounds, walkable grid + BFS
  llm.py              the only place LLM calls happen (OpenRouter, SQLite cache, cost ledger)
  run.py              resumable runner (model x condition x seed x dialogue)
  checker.py solver.py executor.py agents.py evaluate.py stats.py api.py   (stubs, in progress)
tests/              pytest + hypothesis; tests/fixtures/ holds a tiny hand-made task
tasks/              rooms, dialogues, gold (tracked on purpose; frozen at tag v-freeze)
runs/               cached model calls and JSONL run logs (tracked on purpose)
docs/               source-of-truth docs (relations, conventions, prereg, demo)
web/                Next.js + TypeScript viewer (pnpm)
```

## Setup

Requirements: [conda](https://docs.conda.io), [pnpm](https://pnpm.io) and Node 20+.

```bash
# 1. Python environment (Python 3.12, uv and make come from conda)
conda env create -f environment.yml
conda activate roomedit-bench

# 2. Install the project into that conda env instead of a separate .venv
conda env config vars set UV_PROJECT_ENVIRONMENT="$CONDA_PREFIX" PYTHONNOUSERSITE=1
conda deactivate && conda activate roomedit-bench
uv sync

# 3. Web viewer
cd web && pnpm i
```

On Windows PowerShell use `$env:CONDA_PREFIX` in step 2.

Skip the two `conda env config` variables if you would rather let `uv sync` create `.venv`.

### API key

Only needed for real model calls (`--backend openrouter`). Tests and the default runner use the
offline fake model.

```bash
cp .env.example .env     # then set OPENROUTER_API_KEY
```

`.env` files are gitignored. Never put a key in a tracked file.

## Everyday commands

Run from the repo root inside the conda env.

| Task | Command |
|------|---------|
| Tests | `uv run pytest -q` (or `make test`) |
| Lint | `uv run ruff check` (or `make lint`) |
| Pilot run (offline fake model) | `uv run python -m c5.run --split dev --models flash --seeds 1` |
| Pilot run, real model | add `--backend openrouter` |
| Re-export schema + TS types | `uv run python -m c5.export_schema` |
| API | `uv run uvicorn c5.api:app --reload` |

`make all` chains test, pilot, evaluate, stats and figures. Until `evaluate.py` and `stats.py` are
implemented, those three steps are silent no-ops.

Web, from `web/`:

| Task | Command |
|------|---------|
| Dev server | `pnpm dev` |
| Lint | `pnpm lint` |
| Typecheck | `node node_modules/typescript/bin/tsc --noEmit` |
| Build | `pnpm build` |

### Before every commit

Run only the side you touched.

- Core: `uv run pytest -q` and `uv run ruff check`
- Web: the typecheck and `pnpm lint` above

## How a run works

`c5.run` writes `runs/<run-id>/manifest.json` (config + git SHA) and one JSONL file per cell
(`model x condition x seed x dialogue`), one `TurnLog` per line. Running the same command again
resumes: finished turns are read back from the logs and skipped, and a half-written last line is
discarded. Changing the config under an existing `--run-id` is refused.

Per turn, every condition gets one schema-repair retry. Only `A+C` and `B` get checker retries
(at most 2). The runner currently uses stand-ins for the prompt, executor and checker; they are
marked in `run.py` and are replaced as those modules land.

LLM calls are cached in SQLite (`runs/llm_cache.sqlite`), keyed by a SHA-256 of the model,
messages, schema, temperature and seed, so re-running costs nothing. A cache hit returns the
originally recorded text, tokens and cost.

## Conventions

- Metres. Floor plane `(x, z)`. Yaw in degrees about `+y`, equal to three.js `rotation.y`.
  An object's front is its local `+z`. Degrees become radians in exactly one place
  (`geometry.yaw_rad`).
- The room spans `x ∈ [0, width]`, `z ∈ [0, depth]` (corner origin; to be confirmed in
  `docs/conventions.md`).
- Thresholds come only from `docs/relations.md`. Geometry functions take tolerances as required
  arguments rather than defaulting them.
- Pydantic v2 for all schemas. LLM output is validated against the exported JSON Schema. The web
  types in `web/src/types/` are generated from it and must stay in step (a test checks this).
- All LLM calls go through `c5/llm.py`. Seeded RNG only. No LangGraph in the experiment path.

## Rules of the experiment

1. **Condition parity.** Same scene serialisation, history, preamble and retry budget. Only the
   output schema and the feedback differ.
2. Only `evaluate.py` may read `tasks/**/gold*`.
3. `evaluate.py` must not import `checker.py`, `solver.py` or `executor.py`.
4. Checker feedback uses physical validity and the model's own declared intent, never gold.
5. One schema-repair retry in all four conditions; checker retries only in `A+C` and `B`.
6. After tag `v-freeze`, do not edit `tasks/` or `docs/prereg.md`.

## Git workflow

- Branch from `develop`: `feature/<name>`, `fix/<name>` or `refactor/<name>`. One concern per
  branch. Open pull requests into `develop`, never straight into `main`.
- Small commits, one concern each, staged by explicit path. Message style:
  `(type): lowercase imperative summary` with type `feat`, `fix`, `docs` or `refactor`,
  for example `(fix): measure near between box edges, not centres`.
- For stacked branches use "Create a merge commit", not squash.
