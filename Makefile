.PHONY: setup ingest features train eval predict test lint clean all

PY := uv run python
PKG := worldcup_ml

setup:
	uv sync --extra dev

ingest:
	$(PY) -m $(PKG).ingest.cli

features:
	$(PY) -m $(PKG).features.cli

train:
	$(PY) -m $(PKG).models.cli train

eval:
	$(PY) -m $(PKG).eval.cli

predict:
	$(PY) -m $(PKG).serve.cli $(if $(DATE),--date $(DATE),) $(if $(FIXTURES),--fixtures $(FIXTURES),)

test:
	uv run pytest -ra

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

format:
	uv run ruff format src tests

clean:
	rm -rf data/features/* data/cache/*

all: ingest features train eval
