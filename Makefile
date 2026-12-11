# Run inside the `roomedit-bench` conda env (uv installs into it via UV_PROJECT_ENVIRONMENT).
UV ?= uv
RUN ?= pilot
SEEDS ?= 2
MODELS ?= flash
WORKERS ?= 16

.PHONY: test lint check-gold run-pilot evaluate stats figures all

test:
	$(UV) run pytest -q

lint:
	$(UV) run ruff check

check-gold:
	$(UV) run python -m c5.evaluate check-gold --tasks-dir tasks

# Real model calls: all four conditions on the dev split, provider pinned (see c5/run.py).
run-pilot:
	$(UV) run python -m c5.run --backend openrouter --tasks-dir tasks --split dev \
		--models $(MODELS) --seeds $(SEEDS) --workers $(WORKERS) --run-id $(RUN)

# Score one run directory: make evaluate RUN=pilot
evaluate:
	$(UV) run python -m c5.evaluate score runs/$(RUN) --tasks-dir tasks --out runs/$(RUN)/scores.csv

stats:
	$(UV) run python -m c5.stats runs/$(RUN)

figures:
	$(UV) run python -m c5.stats runs/$(RUN) --figures

all: test check-gold run-pilot evaluate stats figures
