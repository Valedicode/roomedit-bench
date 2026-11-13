# Run inside the `roomedit-bench` conda env (uv installs into it via UV_PROJECT_ENVIRONMENT).
UV ?= uv

.PHONY: test lint run-pilot evaluate stats figures all

test:
	$(UV) run pytest -q

lint:
	$(UV) run ruff check

run-pilot:
	$(UV) run python -m c5.run --split dev --models flash --seeds 1

evaluate:
	$(UV) run python -m c5.evaluate

stats:
	$(UV) run python -m c5.stats

figures:
	$(UV) run python -m c5.stats --figures

all: test run-pilot evaluate stats figures
