# roomedit-bench

When a language model edits a room over many turns, what helps more: replying with a typed
action that a solver places, or getting feedback from a checker before an edit is committed?
A pre-registered 2×2 experiment on multi-turn room editing.

[![Replay of a test dialogue in the demo](docs/demo.png)](https://valedicode.github.io/roomedit-bench/)

The [live demo](https://valedicode.github.io/roomedit-bench/) replays every recorded test
dialogue in the browser, all conditions side by side. No model is called there.

## Result

Dialogue success of DeepSeek V4 Flash on 78 test dialogues (403 turns in 12 rooms, 3 seeds):

|                           | Checker feedback off | Checker feedback on (≤ 2 retries) |
|---------------------------|----------------------|-----------------------------------|
| **Direct pose patch**     | `A` 0.26             | `A+C` 0.54                        |
| **Typed action + solver** | `B0` 0.57            | `B` 0.67                          |

Typed actions and checker feedback each roughly double success, with no clear difference between
them, and both together work best. Over direct patches, the gain comes from physically valid
placements. The format effect is the less robust one: it is not clear for a second model, Muse
Ember. Full numbers: `runs/<run>/stats.csv` and `runs/compare/`.

## Quick start

```bash
conda env create -f environment.yml
conda activate roomedit-bench
uv sync
make all      # rebuilds every table and figure from the committed logs, offline
git status    # shows no change
```

No API key is needed. On Windows, run `make` from Git Bash or WSL. Setup options, commands,
outputs and runs are in [`docs/usage.md`](docs/usage.md).

## Repository

```
c5/       Python core: conditions, solver, checker, evaluator, statistics, figures
tests/    pytest and hypothesis tests
tasks/    rooms, dialogues and hidden gold constraints (frozen at tag v-freeze)
runs/     cached model calls, run logs and every derived table and figure
tools/    task generator and the typed-action oracle
web/      replay viewer (Next.js, react-three-fiber)
docs/     relations, conventions, gold format, pre-registration, usage
```

The analysis is pre-registered in [`docs/prereg.md`](docs/prereg.md).

## License

Code: MIT, see [`LICENSE`](LICENSE). Task set and recorded runs (`tasks/`, `runs/`):
CC BY 4.0, see [`LICENSE-DATA`](LICENSE-DATA).
