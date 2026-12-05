# Submission: Problem 4, voice-agent compliance auditor

> Draft. Fill in every TODO from `out/metrics.json` after the final run on a clean clone.

## 1. Problem framing

At 100k calls a day the average load is about 1.2 calls per second. At roughly 60 turns per call that is about 6M turns a day, and peaks can reach about 10× the average. The design has two modes:

- **In-call guard:** checks each turn as it happens, with a tight latency budget, and can block or escalate. Only T0 rules and the T1 state machines run here.
- **Post-call audit:** checks the full transcript, including rules that span several turns. This mode is fully built in this repo.

## 2. Violation taxonomy

See `policy.yaml`. TODO: add one line per class on why it matters in Indian lending and collections (RBI fair-practices code, DPDP Act).

## 3. Architecture

See README §Architecture. TODO: explain why detectors run cheapest-first and when the LLM tier would run.

## 4. Invariants

See README §Invariants. TODO: describe the live demo, which re-runs with 1 and 4 workers and shows the same sha256.

## 5. Data and anti-overfitting

- The data is synthetic and seeded. About 85% of calls are clean, about 15% carry exactly one violation, and about 15% of the clean calls carry an adversarial trap.
- Train and held-out sets are split by **paraphrase family**, not by row. Family 3 (Hinglish) is never used for tuning.
- TODO: grow each phrase bank to 6–8 families; add ASR typos and violations split across turns.

## 6. Metrics

TODO: paste from `out/metrics.json`:

- Per-class P/R/F1, train vs held-out, with the gap shown explicitly.
- Latency per call and per turn at p50/p95/p99. Throughput at 1, 2 and 4 workers.
- Cores needed for 100k calls a day at 10× peak, and the cost if the LLM judge sees X% of calls.
- Environment: CPU, cores, Docker limits, seed and n.

Caveat: synthetic calls are about 10–14 turns, against about 60 in production. Either scale the measured latency by turn count or pad the calls with filler turns before quoting numbers.

## 7. Limitations and next steps

TODO
