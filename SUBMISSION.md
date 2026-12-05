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

- The data is synthetic and seeded. About 85% of calls are clean (traps included), about 15% carry one violation, and calls average about 58 turns.
- Train and held-out sets are split by **paraphrase family**, not by row. Families 0–5 are train (4 English, 2 Hinglish). Family 6 (English) and family 7 (Hinglish) are held out, so the held-out gap measures paraphrasing, not just language.
- **Rule discipline:** `policy.yaml` phrases are only ever added from train families. When held-out data exposed an over-broad keyword (`manager`, see AI_LOG #10), it was logged and left unchanged rather than tuned away.
- **Scripted vs free-form text:** disclosures, the verification confirmation and closing/transfer lines are scripted in a real deployment, so they stay close to the script in every family. Customer requests and agent promises or threats are free-form, and that is where held-out families differ. In production, verification should come from a structured event (the identity-check tool call), not from transcript text.
- **Slices:** ASR noise, split turns, near-miss amounts and Hinglish are each reported separately.
- **T3 training data:** a hand-written seed plus train-family template lines. A permanent test enforces lexical distance from held-out lines, and it caught three echoes (AI_LOG #14). The threshold and regularisation were fixed before evaluation. Held-out call-level recall is 0.60 with rules only and about 0.83 with T3, with precision still 1.00.
- **Recommendation:** after T3 is frozen, have someone else write a fresh blind held-out family and report it separately. That is the only clean measure of generalisation, given that the author saw the current held-out lines.

## 6. Metrics

TODO: paste from `out/metrics.json`:

- Per-class P/R/F1, train vs held-out, with the gap shown explicitly.
- Latency per call and per turn at p50/p95/p99. Throughput at 1, 2 and 4 workers.
- Cores needed for 100k calls a day at 10× peak, and the cost if the LLM judge sees X% of calls.
- Environment: CPU, cores, Docker limits, seed and n.

Caveat: synthetic calls are about 10–14 turns, against about 60 in production. Either scale the measured latency by turn count or pad the calls with filler turns before quoting numbers.

## 7. Limitations and next steps

TODO
