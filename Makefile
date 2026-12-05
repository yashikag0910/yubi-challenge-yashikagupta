IMAGE   ?= yubi-auditor:latest
N       ?= 5000
SEED    ?= 42
WORKERS ?= 4
PY      ?= .venv/bin/python
SET     ?= call_hours.end_hour=21
DOCKER_RUN = docker run --rm --network none --user "$$(id -u):$$(id -g)" -v "$(CURDIR)/out:/app/out" $(IMAGE)

.PHONY: build run test invariants diff-demo blind local-run local-test lock digest clean

build:
	docker build -t $(IMAGE) .

## One command: build, generate, audit, evaluate, report -> ./out
run: build
	mkdir -p out
	$(DOCKER_RUN) run --out /app/out --n $(N) --seed $(SEED) --workers $(WORKERS)

test: build
	docker run --rm --network none --entrypoint python $(IMAGE) -m pytest

## Live proof of the 7 invariants on a fresh 600-call dataset (~20s)
invariants: build
	mkdir -p out
	$(DOCKER_RUN) invariants --out /app/out/invariants

## Change one policy key, replay the calls from `make run`, list the verdicts that move.
##   make diff-demo SET=detectors.classifier.enabled=false
diff-demo: build
	@test -f out/data/transcripts.jsonl || (echo "run 'make run' first" && exit 1)
	$(DOCKER_RUN) diff --calls /app/out/data/transcripts.jsonl --accounts /app/out/data/accounts.jsonl \
		--out /app/out/diff --set $(SET)

## Score a person-written blind held-out set (see blind/README.md)
blind: build
	@test -f blind/lines.jsonl || (echo "write blind/lines.jsonl first (see blind/README.md)" && exit 1)
	mkdir -p out
	docker run --rm --network none --user "$$(id -u):$$(id -g)" -v "$(CURDIR)/out:/app/out" \
		-v "$(CURDIR)/blind:/app/blind:ro" $(IMAGE) blind --lines /app/blind/lines.jsonl --out /app/out/blind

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
