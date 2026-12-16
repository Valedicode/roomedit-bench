# C5 RoomEdit

A 2×2 experiment on multi-turn language editing of 3D rooms.

**Question:** when a language model edits a room over many turns, what helps more: replying with
a typed action that a solver places, or getting feedback from a checker before an edit is
committed?

**Headline:** with DeepSeek V4 Flash on 78 test dialogues, direct pose patches complete 26% of
the dialogues; typed actions raise this to 57% and checker feedback to 54%, so the two help
about equally, and both together reach 67%. The gain comes from physically valid placements.
Tables: `runs/compare/success.tex` and `runs/compare/contrasts.tex`, rebuilt by `make all`.

|                           | Checker feedback off | Checker feedback on (≤ 2 retries) |
|---------------------------|----------------------|-----------------------------------|
| **Direct pose patch**     | `A`                  | `A+C`                             |
| **Typed action + solver** | `B0`                 | `B`                               |

A model edits a room over a dialogue of turns (simple edits, references, corrections, undo).
Every turn is scored against hidden constraint sets by an independent evaluator. All logic runs
on 2D oriented boxes on the floor plane; the web viewer is display only. An exploratory fifth
condition, `A+S`, is the direct pose patch with physical snapping and no checker.

**Demo:** <https://valedicode.github.io/roomedit-bench/> replays every recorded test run in
the browser, all conditions side by side. No model is called there.

The hypotheses, metrics and analysis are pre-registered in [`docs/prereg.md`](docs/prereg.md),
frozen at tag `v-freeze`. It cites `docs/PLAN.md`, the author's project plan, which is not
published; the pre-registration states the hypotheses and the analysis in full.

## Reproducing the results

Every table and figure is rebuilt from the committed logs, offline: no model is called and no
API key is needed.

```bash
make all
git status   # shows no change: the rebuild matches what is committed
```

On Windows, run `make` from Git Bash (with the conda env activated) or WSL: the targets use
POSIX shell loops, which cmd and PowerShell cannot run.

`make all` runs the tests and lint, checks that every gold constraint set is satisfiable, scores
each test run, runs the pre-registered statistics, the secondary metrics, the exploratory
robustness checks and the repair control, draws the figures, storyboards and the human-check
sheet, and scores the human check's answer sheets.

To check that the logs themselves follow from the call cache and the current code, replay a run
(slow, about 1.5 hours a run):

```bash
make replay-check RUN=test-flash
```

### Where the outputs are

| Path | What |
|------|------|
| `runs/<run>/scores.csv` | per-turn scores from the evaluator |
| `runs/<run>/stats.csv` | pre-registered analysis (success per condition, H1–H3 contrasts) |
| `runs/<run>/secondary.csv`, `.tex` | secondary metrics per condition |
| `runs/<run>/explore.csv` | exploratory robustness checks |
| `runs/<run>/figures/` | success, contrasts, per-turn, turn types, components, storyboard, gallery |
| `runs/test-flash-repair/control.csv` | the `A+S` repair control against the main run |
| `runs/compare/` | the cross-model figure and the LaTeX tables |
| `runs/test-flash/human_check/` | the human check: blind rating sheet, both raters' answers, agreement (`agreement.csv`) |

### Runs

| Run | Model | Split | Seeds | Conditions |
|-----|-------|-------|-------|------------|
| `test-flash` | DeepSeek V4 Flash (primary) | test | 3 | A, A+C, B0, B |
| `test-ember` | Muse Ember | test | 3 | A, A+C, B0, B |
| `test-mistral-small` | Mistral Small | test | 3 | A, A+C, B0, B |
| `test-flash-repair` | DeepSeek V4 Flash | test | 3 | A+S |
| `pilot`, `pilot-2`, `pilot-3`, `pilot-ember`, `pilot-mistral-small`, `mini-hard` | | dev / test | 1–2 | A, A+C, B0, B |

The pilot runs were used to develop the prompts and the runner before the freeze; they are kept
for the record and are not part of the analysis.

## Repository layout

```
c5/                   Python core
  scene.py              Pydantic v2 schemas (Room, Box, Scene, TypedAction, PosePatch, ...)
  geometry.py           2D oriented-box geometry: overlap, bounds, walkable grid
  agents.py             condition prompts: the only place prompt wording lives
  llm.py                the only place model calls happen (OpenRouter, SQLite cache, cost ledger)
  models.py             model slugs, provider pins and request settings
  executor.py           apply one model output to the scene history
  solver.py             typed arm: turn a TypedAction into a concrete scene
  checker.py            physical validity, declared intent and monotonicity feedback
  repair.py             physical snapping for the exploratory A+S condition
  run.py                resumable runner (model x condition x seed x dialogue)
  replay_check.py       check that a run's logs follow from the cache and the code
  evaluate.py           evaluator: gold checks and per-turn scores (the only reader of gold)
  stats.py              pre-registered analysis (room-clustered bootstrap)
  secondary.py          secondary metrics
  explore.py            exploratory robustness checks
  control.py            A+S repair control
  figures.py            figures of one run
  compare.py            cross-model figure and LaTeX tables
  render.py             top-down scene drawings, storyboards, failure galleries
  human_check.py        blind human check of the evaluator: sheet and agreement
  api.py                HTTP API of the web demo (replay and live sessions)
  export_schema.py      JSON Schema and TypeScript types for the web viewer
  export_static.py      replay data as static JSON for the GitHub Pages demo
tests/                pytest + hypothesis
tasks/                rooms, dialogues and gold (frozen at tag v-freeze)
runs/                 cached model calls, JSONL run logs and every derived table and figure
docs/                 relations, conventions, gold format, pre-registration
tools/                task generation (tools/taskgen) and the typed-arm oracle
web/                  Next.js + TypeScript + react-three-fiber viewer (pnpm)
```

`tasks/` and `runs/` are tracked on purpose: they are the data the results are built from.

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

On Windows PowerShell use `$env:CONDA_PREFIX` in step 2. Skip the two `conda env config`
variables if you would rather let `uv sync` create `.venv`.

### API key

Only needed for new model calls (`--backend openrouter`, live demo sessions). Reproducing the
results, the tests and the replay demo need none.

```bash
cp .env.example .env     # then set OPENROUTER_API_KEY
```

`.env` files are gitignored. Never put a key in a tracked file.

## Commands

Run from the repo root inside the conda env.

| Task | Command |
|------|---------|
| Everything, offline | `make all` |
| Tests | `make test` (`uv run pytest -q`) |
| Lint | `make lint` (`uv run ruff check`) |
| Score and analyse one run | `make evaluate stats RUN=test-flash` |
| Pilot run, offline fake model | `uv run python -m c5.run --split dev --models flash --seeds 1` |
| Pilot run, real model | `make run-pilot RUN=<new-run-id>` (cached calls cost nothing) |
| Re-export schema and TS types | `uv run python -m c5.export_schema` |
| Demo API | `uv run uvicorn c5.api:app --reload` |
| Static demo data | `make static-demo` |

Web, from `web/`:

| Task | Command |
|------|---------|
| Dev server (with the API running) | `pnpm dev` |
| Lint | `pnpm lint` |
| Typecheck | `node node_modules/typescript/bin/tsc --noEmit` |
| Static build | `NEXT_PUBLIC_C5_STATIC=1 NEXT_PUBLIC_BASE_PATH=/roomedit-bench pnpm build` |

CI runs the core and web checks on every pull request; the Pages workflow redeploys the demo on
every push to `develop`.

### Human check

`make human-check` writes a blind rating sheet of 30 sampled turns. A rater fills a copy of
`answers_blank.csv` from `sheet.pdf` alone; then

```bash
uv run python -m c5.human_check score runs/test-flash <answers.csv> [<answers.csv> ...]
```

reports agreement and Cohen's kappa with the evaluator and between raters. The committed sheets
are the author's (`answers_author.csv`) and an LLM judge's (`answers_llm_judge.csv`); `make all`
rescores them into `agreement.csv`.

## How a run works

`c5.run` writes `runs/<run-id>/manifest.json` (config and git SHA) and one JSONL file per
model x condition x seed x dialogue. Re-running the same command resumes where it stopped, and
changing the config under an existing `--run-id` is refused. Model calls are cached in
`runs/llm_cache.sqlite` (key: model, messages, schema, temperature, seed and provider), so a
re-run costs nothing.

## License

Code: MIT, see [`LICENSE`](LICENSE). Task set and recorded runs (`tasks/`, `runs/`):
CC BY 4.0, see [`LICENSE-DATA`](LICENSE-DATA).
