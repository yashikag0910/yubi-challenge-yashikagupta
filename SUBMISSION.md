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

From `out/metrics.json` after `make run` (seed 42, n=5000, 4 workers; Docker on an 11-core arm64 Mac, no cgroup CPU limit). Quality numbers are deterministic. Latency numbers depend on the machine. Re-time on a clean clone before submitting.

**Quality (call level, rows = violating calls).** The train vs held-out gap is the honest number.

| split | calls | precision | recall | F1 |
|---|---|---|---|---|
| train families 0–5 | 3,751 | 1.000 | 0.998 | 0.999 |
| held-out families 6–7 | 1,226 | 1.000 | **0.833** | 0.909 |

- **Held-out per-class recall:** V1/V2/V3/V5/V9/V10 1.00; V6 0.83; **V4, V7 and V8 0.50**. These are paraphrases that neither rules nor T3 recognise. The confusion matrix in `report.html` shows every miss goes to `none`; no class is confused with another.
- **Slices (recall):** ASR typos 0.97, split turns 0.89, near-miss amounts 1.00, Hinglish 0.93, English 0.97.
- **Traps:** 0 false positives across 8 trap kinds, 726 calls.

**Latency and throughput**

- **Post-call batch:** per call p50/p95/p99 = 5.9 / 11.4 / 14.8 ms (calls average 58 turns). Throughput is 186 / 402 / 582 calls/s at 1 / 2 / 4 workers.
- **In-call guard:** per turn p50/p95/p99 = 0.10 / 0.15 / 0.27 ms on one core, about 15k turns/s. This leaves essentially all of a ~300 ms conversational turn budget to ASR, the LLM and TTS.

**Capacity at 100k calls/day, 10× peak**

- **Peak load:** 11.6 calls/s, or about 670 turns/s.
- **Cores needed:** one core covers either mode with more than 10× headroom, before any LLM tier.

**LLM judge (T4) cost if enabled.** Only `needs_review` turns are sent, i.e. T3 probability in [0.35, 0.5), with 4 turns of context.

- **Queue size:** 2.8% of calls. The queue contains 30 of the 31 violating calls the deterministic tiers miss.
- **Price assumptions:** $3/$15 per M input/output tokens and 600 + 200 tokens overhead. These are assumptions in `policy.yaml`, not quotes.
- **Estimate:** about $16/day, vs about $650/day to judge every transcript.

**Demos**

- **`make invariants`:** 7/7 checks pass.
- **`make diff-demo`:** see README §Policy.

## 7. Limitations and next steps

TODO
