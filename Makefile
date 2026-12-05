IMAGE   ?= yubi-auditor:latest
N       ?= 5000
SEED    ?= 42
WORKERS ?= 4
PY      ?= .venv/bin/python

.PHONY: build run test local-run local-test lock digest clean

build:
	docker build -t $(IMAGE) .

## One command: build, generate, audit, evaluate, report -> ./out
run: build
	mkdir -p out
	docker run --rm --network none --user "$$(id -u):$$(id -g)" -v "$(CURDIR)/out:/app/out" $(IMAGE) \
		run --out /app/out --n $(N) --seed $(SEED) --workers $(WORKERS)

test: build
	docker run --rm --network none --entrypoint python $(IMAGE) -m pytest

## Same thing without Docker (needs: python3 -m venv .venv && .venv/bin/pip install -r requirements.lock)
local-run:
	PYTHONHASHSEED=0 PYTHONPATH=src $(PY) -m auditor run --out out --n $(N) --seed $(SEED) --workers $(WORKERS)

local-test:
	PYTHONHASHSEED=0 $(PY) -m pytest

## Regenerate the hash-pinned lockfile for the Docker target (py3.11, linux).
lock:
	.venv/bin/uv pip compile pyproject.toml --extra dev --generate-hashes \
		--python-version 3.11 --python-platform linux -o requirements.lock

## Print the current multi-arch digest of python:3.11-slim.
digest:
	docker buildx imagetools inspect python:3.11-slim | grep -m1 Digest

clean:
	rm -rf out .pytest_cache .hypothesis
