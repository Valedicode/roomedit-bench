# Run inside the `roomedit-bench` conda env (uv installs into it via UV_PROJECT_ENVIRONMENT).
UV ?= uv
RUN ?= pilot
SEEDS ?= 2
MODELS ?= flash
WORKERS ?= 16
# The test runs whose tables and figures `make results` rebuilds.
RESULTS_RUNS ?= test-flash test-ember test-mistral-small

.PHONY: all test lint check-gold results evaluate stats secondary explore figures replay-check run-pilot

# Offline: no model is called and no key is needed. Rebuilds every committed table and figure
# from the committed logs; afterwards `git status` shows no change.
all: test lint check-gold results explore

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
