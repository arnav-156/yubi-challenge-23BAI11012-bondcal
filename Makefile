IMAGE ?= bondcal:latest
PORT ?= 8000

.PHONY: run build test lint fmt serve docker-serve bench install clean kaggle-data kaggle-run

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

## Real data (needs `uvx --from kaggle --with six kaggle auth login` and the competition rules accepted).
KAGGLE = uvx --from kaggle --with six kaggle
kaggle-data:
	mkdir -p data/kaggle/raw
	test -f data/kaggle/raw/train.zip || $(KAGGLE) competitions download -c benchmark-bond-trade-price-challenge -f train.zip -p data/kaggle/raw
	test -f data/kaggle/raw/train.csv || uv run python -m zipfile -e data/kaggle/raw/train.zip data/kaggle/raw
	uv run python scripts/analyze_kaggle.py
	uv run python scripts/prepare_kaggle.py

kaggle-run:
	uv run bondcal run-all --profile full --reports reports/kaggle/full --artifacts artifacts_kaggle

## Removes generated, untracked state only (artifacts and the local audit DB).
clean:
	rm -rf artifacts bondcal.db bondcal.db-wal bondcal.db-shm .pytest_cache .ruff_cache .hypothesis
