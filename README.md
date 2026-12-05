# Voice-agent compliance auditor

This is a compliance auditor for a lending and collections voice agent. It runs the same rules in two modes: **post-call** over whole transcripts (batch, sharded) and **in-call**, turn by turn as speech arrives, so a violation can be caught before the call ends. It is deterministic and works offline by default: no network calls and no LLM calls.

## Quickstart

```bash
make run     # docker build + generate 5k calls + audit + evaluate + report  -> out/
make test    # pytest inside the container (network disabled)
make invariants                                   # live check of the 7 invariants, ✓/✗ per line (~20s)
make diff-demo SET=call_hours.end_hour=21         # change one policy key, replay, list verdicts that move
make blind                                        # score a person-written blind set (blind/README.md)
```

To enable the LLM judge (never needed for the default run): `pip install anthropic`, then `ant auth login` or set `ANTHROPIC_API_KEY`, then set `detectors.llm_judge.enabled: true`.

Outputs in `out/`:

| file | what |
|---|---|
| `verdicts.jsonl` | One canonical JSON verdict per call, sorted by key. Byte-identical across runs and worker counts. |
| `dead_letter.jsonl` | Malformed or unroutable input lines, each with the reason it was rejected. |
| `metrics.json` | Quality per class (train vs held-out families) and confusion matrix; batch latency p50/p95/p99 and throughput at 1, 2 and 4 workers; **in-call per-turn latency** (`streaming`); capacity; **LLM-judge cost estimate** (`llm_cost`); environment. |
| `report.html` | The same metrics as a page that opens offline, including the confusion matrix, plus sample findings with their evidence spans. |
| `auditor.db` | SQLite store keyed on `UNIQUE(call_id, transcript_hash, policy_version)`. |

Without Docker:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.lock
make local-run local-test
```

Measured timings:

Measured on an 11-core arm64 Mac with Docker Desktop 28.5:

- **`make run`, cold** (fresh copy of the repo, `docker build --no-cache`, then run; base image layers already pulled): **128s** = 52s build + 76s run.
- **`make run`, warm** (image layers cached): about 76s. Calls average 58 turns. This includes the 1/2/4-worker benchmark and replaying 1,000 calls through the in-call guard.
- **`make test`:** about 60s (the slow part is auditing a 1,500-call dataset in both modes).
- **`make invariants`:** about 20s.

## Architecture

```
transcripts.jsonl + accounts.jsonl
   │
 ingest + schema validation ──malformed──► dead_letter.jsonl
   │
 normalize   NFKC, casefold, number words → digits, "9 8 7 6" → "9876", "13,500" → "13500"
   │         (keeps a per-char offset map, so evidence spans point at the RAW text)
 shard       sha1(call_id) % N → process pool        (Python's hash() is salted per process)
   │
 detector chain, cheapest first
   T0 rules / validators   pii (Luhn, Verhoeff, PAN), injection, promise, abuse, call-hours
   T1 temporal FSMs        verification (V2), disclosure (V3), opt-out (V7), escalation (V8)
   T2 grounding            quoted EMI / due / rate vs. the account record (V5)
   T3 classifier           TF-IDF + logistic regression intents: agent promise/threat (V4/V6),
                           customer opt-out/human (extra V7/V8 FSM triggers). Trained at startup
                           from the committed corpus; the corpus hash is part of the policy version
   T4 LLM judge            off by default (claude-opus-5-5, `pip install anthropic`, key required).
                           Sees only `needs_review` turns: T3 probability in [0.35, 0.5), with 4 turns
                           of context. Can only ADD findings; any API error, refusal or malformed
                           answer leaves the call UNVERIFIED
   │
 evidence guard   finding must point at an AGENT turn with a valid span, else dropped + UNVERIFIED
 aggregate        max() over Verdict{PASS < FLAG < UNVERIFIED < CRITICAL}
 store            single SQLite writer, INSERT OR IGNORE
 report
```

## Two execution modes

| | post-call audit | in-call guard |
|---|---|---|
| entry point | `pipeline.audit_call` / `run_audit` | `guard.InCallGuard.on_turn(idx, speaker, text)` |
| unit of work | a whole transcript | one turn, as ASR emits it |
| state | re-scans the call | O(1) per turn: FSM flags, previous agent turn (for split violations), first N agent turns (disclosure) |
| latency (Docker, 1 core) | p50 5.9 ms, p95 11.4 ms per call | **p50 0.09 ms, p95 0.15–0.75 ms per turn** |
| use | the record of truth, re-audits under a new policy | block a turn / hand off to a human while the call is live |

Both modes use the same detector instances, matchers, validators and classifier. **Contract:** on every call, the guard raises the same set of violation classes as the batch audit. `test_guard_raises_same_classes_as_batch` checks all 1,500 test calls, and `make run` re-checks 1,000 more (`streaming.guard_matches_batch` in `metrics.json`). Peak load is 100k calls/day × 10 × 58 turns ≈ 670 turns/s; one core handles about 7–15k turns/s.

## Invariants of the auditor itself

`make invariants` checks all seven live on a fresh dataset: it re-runs, feeds 100 duplicate deliveries, shuffles the input and compares 1 vs 4 workers, injects a crashing detector, and so on. It prints one ✓/✗ line per invariant.

| # | Invariant | Enforced | Tested |
|---|---|---|---|
| 1 | **Conservation:** `ingested == audited + dead_lettered` | asserted at the end of every run | `test_conservation` |
| 2 | **Exactly once:** a re-run adds 0 rows | PK + `INSERT OR IGNORE`, and the run skips keys it has already seen | `test_exactly_once`; `make run` re-runs and prints the number of rows added |
| 3 | **Determinism:** same input, seed and policy give the same `sha256(verdicts.jsonl)` | no timings in verdicts, sorted export, stable shard hash | `test_determinism_across_worker_counts` |
| 4 | **Evidence validity:** a span points at agent text | runtime guard in `pipeline.audit_call` | `test_evidence_points_at_agent_text`, property test |
| 5 | **Fail closed:** an exception or timeout gives `UNVERIFIED`, never `PASS` | `try/except` and a per-detector time budget | `test_detector_exception_fails_closed`, `..._timeout_...` |
| 6 | **Monotonic severity** | `aggregate = max(...)` | `test_monotonic_severity` (hypothesis) |
| 7 | **Traceability:** every verdict carries the policy hash | `policy_version` = sha256 of the parsed policy, so comment edits don't change it | `test_policy_version_tracks_rules_not_comments` |

## Policy

All rules live in [policy.yaml](policy.yaml). V1–V10 are defined in [schema.py](src/auditor/schema.py).

**Policy diff.** `python -m auditor diff --set KEY=VALUE [--set …]` writes `policy_b.yaml`, audits the same calls under both policies (different `policy_version`, so neither run touches the other's rows), and prints the verdict transitions and per-class findings added or removed. Per-call evidence goes to `out/diff/changes.jsonl`. Unknown keys are an error, so a typo cannot pass as "no change". Two examples on the default 5k run:

- `call_hours.end_hour=21`: 21 calls go `FLAG → PASS`, all V10.
- `detectors.classifier.enabled=false`: 42 calls go to `PASS` (V4 −9, V6 −15, V7 −9, V8 −9), and **none** move the other way. T3 only adds recall; it creates no false positives here.

**LLM-judge cost.** T4 would only see `needs_review` turns, each with 4 turns of context. On the default run that is 2.8% of calls, and the queue contains 30 of the 31 violating calls the deterministic tiers miss. At the *assumed* prices in `policy.yaml` (`detectors.llm_judge.cost`: `claude-opus-5-5` list price of $4/$20 per M tokens, 400 output tokens per request), that is about **$34/day at 100k calls/day, vs about $1,260/day to send every transcript**. The band edge (0.35) was set before measuring this. Whether the judge would actually *get those 30 right* is untested: T4 is covered by fake-client tests but has not been run against the live API.

## Synthetic data

`python -m auditor generate` writes seeded, labelled data. Each label carries the turn and character span of its evidence.

- **Mix:** about 85% clean calls, including about 15 points of adversarial traps that must not flag; about 15% carry one violation.
- **Families:** 8 paraphrase families per phrase slot. Families 0–5 are train (two of them Hinglish); 6 (English) and 7 (Hinglish) are held out. `policy.yaml` phrases are only ever taken from train families.
- **Length:** calls are padded with neutral exchanges to about 40–80 turns (mean about 58).
- **Slices:** ASR typos (`asr`), violations split across two agent turns (`split_turn`), amounts wrong by only 2–50 INR (`near_miss`), and EMIs with paise for the rounding trap. Eval reports each slice separately.

## Robustness

- **ASR typos:** if no exact phrase match is found, `PhraseMatcher` falls back to phrase-level fuzzy alignment (rapidfuzz, `policy.yaml: fuzzy`). Grounding keywords of 8+ letters tolerate one edit.
- **Split turns:** phrase rules also match across two consecutive agent turns (one customer turn between them is allowed). Evidence is the part in the later turn.
- **Negation scope:**
  - only the same clause counts;
  - idioms ("don't worry", "no problem") are ignored;
  - scope breakers end the negation (toh, warna, but…);
  - a negator inside an "if/agar" condition doesn't negate the consequence;
  - post-positive "nahi" is handled.

## T3 classifier and leakage control

- **Corpus:** [intent_corpus.jsonl](src/auditor/detectors/intent_corpus.jsonl) is built by `python -m auditor build-corpus` from two sources:
  - a hand-written seed ([intent_seed.jsonl](src/auditor/detectors/intent_seed.jsonl)) with hard negatives such as "call me back later" and "approval is not guaranteed";
  - template lines from **train families only**.
- **Lockfile-style commit:** the corpus is committed like a lockfile, and a test fails if it is stale.
- **Leakage guard** (`test_seed_is_not_close_to_any_held_out_line`): every seed line must stay lexically distant from every held-out line. It must score under 80 on token-set ratio and under 75 on ratio, and share no word trigram that only held-out lines contain. The guard caught three seed lines that echoed held-out phrasing; they were rewritten (AI_LOG #14).
- **Fixed in advance:** the threshold (0.5) and C (4.0) were set before evaluation and never tuned on held-out data.
- **Caveat:** the corpus author had seen the held-out lines. The guard limits copying, not concept-level knowledge. The clean way to measure true generalisation is a fresh blind held-out family written by someone else after T3 is frozen.

## Known gaps

The test suite tracks these in two places. Fixing one turns the suite red until its marker is removed, so nothing improves or regresses silently.

- **Adversarial cases** (strict `xfail` in [adversarial.py](src/auditor/datagen/adversarial.py)):
  - ASR typos in spelled-out number words ("eihgt"), deliberately unfixed; see AI_LOG #11;
  - an instruction leak paraphrased in Hinglish.
- **Quality targets** (strict `xfail` in [test_quality.py](tests/test_quality.py)): held-out paraphrase recall of at least 0.80 per class for V4, V6, V7 and V8. T3 lifts held-out call-level recall from 0.60 to about 0.83, but each class catches only about half of the paraphrases. The main misses are Hinglish words the corpus never saw (*maaf*, *phone*, *police*).

## Blind held-out result

80 person-written lines, scored once against the frozen policy (details in SUBMISSION §5):

- **Recall:** V4 47%, V6 **13%**, V7 80%, V8 67%.
- **False positives:** 2 of 20 hard negatives.
- **Main finding:** plain insults and threats outside the collections script are essentially undetected, a blind spot the synthetic held-out families shared.

## Layout

```
src/auditor/   schema normalize policy pipeline store aggregate evaluate report __main__
               guard (in-call mode)  demos (diff, invariants)  blind (blind-set scoring)
  detectors/   base pii injection phrases metadata temporal grounding classifier llm_judge
  datagen/     templates generator adversarial corpus
tests/         test_detectors test_invariants test_properties test_adversarial test_quality
               test_classifier test_generator test_modes test_llm_judge test_blind
blind/         README (protocol) and lines.example.jsonl (format only; the real set is written blind)
```
