# Run inside the `roomedit-bench` conda env (uv installs into it via UV_PROJECT_ENVIRONMENT).
UV ?= uv
RUN ?= pilot
SEEDS ?= 2
MODELS ?= flash
WORKERS ?= 16
# The test runs whose tables and figures `make results` rebuilds.
RESULTS_RUNS ?= test-flash test-ember test-mistral-small
# The exploratory repair control (A+S) and the main run it is compared with.
REPAIR_RUN ?= test-flash-repair
REPAIR_MAIN ?= test-flash
# The run the human check samples its turns from.
HUMAN_RUN ?= test-flash

.PHONY: all test lint check-gold results evaluate stats secondary explore repair-control compare render human-check static-demo poster figures replay-check run-pilot

# Offline: no model is called and no key is needed. Rebuilds every committed table and figure
# from the committed logs; afterwards `git status` shows no change.
all: test lint check-gold results explore repair-control compare render human-check

test:
	$(UV) run pytest -q

lint:
	$(UV) run ruff check

check-gold:
	$(UV) run python -m c5.evaluate check-gold --tasks-dir tasks

# Scores, statistics and figures of every test run.
results:
	for r in $(RESULTS_RUNS); do \
		$(UV) run python -m c5.evaluate score runs/$$r --tasks-dir tasks --out runs/$$r/scores.csv && \
		$(UV) run python -m c5.stats runs/$$r --figures && \
		$(UV) run python -m c5.secondary runs/$$r || exit 1; \
	done

# One run: make evaluate stats RUN=test-flash
evaluate:
	$(UV) run python -m c5.evaluate score runs/$(RUN) --tasks-dir tasks --out runs/$(RUN)/scores.csv

stats:
	$(UV) run python -m c5.stats runs/$(RUN)

# Exploratory robustness checks (c5/explore.py), after results
explore:
	for r in $(RESULTS_RUNS); do \
		$(UV) run python -m c5.explore runs/$$r --tasks-dir tasks || exit 1; \
	done

# Exploratory repair control (c5/repair.py, c5/control.py), after results
repair-control:
	$(UV) run python -m c5.evaluate score runs/$(REPAIR_RUN) --tasks-dir tasks --out runs/$(REPAIR_RUN)/scores.csv
	$(UV) run python -m c5.secondary runs/$(REPAIR_RUN)
	$(UV) run python -m c5.control runs/$(REPAIR_RUN) --main runs/$(REPAIR_MAIN) --tasks-dir tasks

# Cross-model figure and LaTeX tables (c5/compare.py), after results and repair-control
compare:
	$(UV) run python -m c5.compare $(addprefix runs/,$(RESULTS_RUNS)) --control runs/$(REPAIR_RUN)

# Top-down storyboard and failure gallery of every test run (c5/render.py), display only
render:
	for r in $(RESULTS_RUNS); do \
		$(UV) run python -m c5.render runs/$$r --tasks-dir tasks || exit 1; \
	done

# Blind rating sheet of the human check (c5/human_check.py). After rating:
#   uv run python -m c5.human_check score runs/$(HUMAN_RUN) <answers.csv> ...
human-check:
	$(UV) run python -m c5.human_check build runs/$(HUMAN_RUN) --tasks-dir tasks

# Replay data for the static demo (web/public/data, gitignored); then, in web/:
#   NEXT_PUBLIC_C5_STATIC=1 NEXT_PUBLIC_BASE_PATH=/roomedit-bench pnpm build
static-demo:
	$(UV) run python -m c5.export_static --runs $(RESULTS_RUNS)

# Poster (poster/poster.tex, A2): needs a LaTeX install, so not part of `all`. The logo is
# copied from the course template to poster/cuhksz-logo.png (gitignored); without it a box shows.
poster:
	cd poster && latexmk -pdf -interaction=nonstopmode poster.tex

secondary:
	$(UV) run python -m c5.secondary runs/$(RUN)

figures:
	$(UV) run python -m c5.stats runs/$(RUN) --figures

# Replays a run from the call cache and compares every log line; slow (about 1.5 h a run).
replay-check:
	$(UV) run python -m c5.replay_check runs/$(RUN) --workers $(WORKERS)

# Real model calls: all four conditions on the dev split, provider pinned (see c5/run.py).
# Cached calls cost nothing; CACHE_ONLY=1 refuses every call that is not cached.
run-pilot:
	$(UV) run python -m c5.run --backend openrouter --tasks-dir tasks --split dev \
		--models $(MODELS) --seeds $(SEEDS) --workers $(WORKERS) --run-id $(RUN) \
		$(if $(CACHE_ONLY),--cache-only)
