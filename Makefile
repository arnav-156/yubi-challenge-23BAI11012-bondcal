IMAGE ?= bondcal:latest
PORT ?= 8000

.PHONY: run build test lint fmt serve docker-serve bench install clean

## One command for evaluators: build the image, run the full pipeline on sample data.
## Reports land in ./reports; the exit code is non-zero if any invariant fails.
run: build
	mkdir -p reports
	docker run --rm -u $$(id -u):$$(id -g) -v "$(CURDIR)/reports:/app/reports" $(IMAGE)

build:
	docker build -t $(IMAGE) .

install:
	uv sync --frozen

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

fmt:
	uv run ruff format .
	uv run ruff check --fix .

## Local API + UI on http://127.0.0.1:$(PORT) (trains the sample model first if needed).
serve:
	test -f artifacts/card.json || uv run bondcal run-all --profile sample
	uv run bondcal serve --port $(PORT)

docker-serve: build
	docker run --rm -p $(PORT):8000 $(IMAGE) sh -c "bondcal run-all --profile sample && bondcal serve --host 0.0.0.0 --port 8000"

bench:
	uv run python scripts/bench_latency.py

## Removes generated, untracked state only (artifacts and the local audit DB).
clean:
	rm -rf artifacts bondcal.db bondcal.db-wal bondcal.db-shm .pytest_cache .ruff_cache .hypothesis
