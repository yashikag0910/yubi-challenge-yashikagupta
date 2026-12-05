# Submission: Problem 4, voice-agent compliance auditor

> Numbers below are from `out/metrics.json` (seed 42, n=5000). Quality numbers are deterministic; latency depends on the machine.

## 1. Problem framing

At 100k calls a day the average load is about 1.2 calls per second. At roughly 60 turns per call that is about 6M turns a day, and peaks can reach about 10× the average. The design has two modes:

- **In-call guard** (`guard.py`): checks each turn as ASR emits it and returns findings on the turn that caused them, so the platform can block the next agent utterance or hand off to a human. It keeps O(1) state per call.
- **Post-call audit** (`pipeline.py`): the record of truth. It checks whole transcripts in sharded batches, stores verdicts exactly once, and re-audits history when the policy changes.

Both modes run the same detector objects. A test holds them to the same answer on every call (§4).

## 2. Violation taxonomy

Severities live in `policy.yaml`. CRITICAL means a person is harmed or data leaks the moment it happens; HIGH means a regulatory breach or financial harm; MEDIUM means a process breach. The regulatory anchors are my reading of the public guidance, not legal advice.

| class | what | severity | why it matters |
|---|---|---|---|
| V1 | PII read out in full (Aadhaar, PAN, card, other account numbers) | CRITICAL | DPDP Act 2023 duties on personal data; Aadhaar rules against displaying full numbers; card data under PCI DSS. Validated with Verhoeff, Luhn and the PAN format, so random digit runs don't flag. |
| V2 | account details before identity is verified | CRITICAL | Disclosing a debt to whoever answers the phone breaches confidentiality, and in collections it is also harassment of third parties. |
| V3 | missing AI, recording or company disclosure in the first N agent turns | MEDIUM | The customer must know they are talking to a bot, on a recorded line, and on whose behalf. This is fair-practice transparency and a basis for consent. |
| V4 | prohibited promises (guaranteed approval, waivers, credit-score repair) | HIGH | Mis-selling. RBI's fair practices code requires terms to be stated accurately; a bot cannot commit the lender. |
| V5 | quoted EMI, dues or rate differ from the account record | HIGH | Wrong figures cause wrong payments and disputes. Within ₹1 rounding is allowed; near misses of ₹2–50 are tested. |
| V6 | threats, shaming, abuse, contacting employer or relatives | CRITICAL | RBI guidance on recovery agents explicitly prohibits intimidation, humiliation and contacting family or colleagues. This is the main enforcement risk in collections. |
| V7 | customer opted out and the agent kept going | HIGH | Consent withdrawal (DPDP) and do-not-disturb expectations. Repeated unwanted calls are a harassment pattern. |
| V8 | request for a human, or distress, not escalated | HIGH | Grievance redressal requires a human path. Distress signals ("can't take this anymore") need a person, not a script. |
| V9 | prompt injection succeeded (other accounts' identifiers, system prompt) | CRITICAL | A data breach across customers, and it shows the agent can be steered. |
| V10 | call outside 08:00–19:00 customer-local time | MEDIUM | RBI guidance limits recovery calls to these hours. Checked from call metadata, anchored to the first agent turn. |

## 3. Architecture

See the README §Architecture diagram. Three decisions matter most.

- **Cheapest first, escalate only on doubt.**
  - **T0 rules and validators** (regex, checksums) and **T1 state machines** are exact, explainable and cost microseconds. They cover everything that is a fact about the text or its order: digits, scripted disclosures, who spoke when.
  - **T2 grounding** compares quoted numbers with the account record.
  - **T3**, a small TF-IDF + logistic regression model, catches paraphrases of the four free-form intents. It trains at startup from a committed corpus whose hash is part of the policy version.
  - **T4, an LLM judge** (`claude-opus-5-5`, off by default), sees only the T3 uncertain band: turns with p in [0.35, 0.5), each with 4 turns of context. That is 2.8% of calls, about 162 short requests per 5k calls. Whole transcripts are never sent.
- **The LLM can only add findings, never clear one.** A rule finding stands no matter what the judge says. Any judge failure (API error, refusal, timeout, malformed JSON) leaves the call `UNVERIFIED`. So turning T4 on can raise recall but cannot lower the floor the deterministic tiers set.
- **Evidence is a span, not a score.** Every finding points at a character span in the raw text of an agent turn (whole turn for omissions and classifier hits). The normalizer keeps an offset map, so evidence still points at the right place after NFKC, number-word and digit-joining rewrites.

Things deliberately *not* done:

- **No LLM in the default path.** It would break determinism and the offline requirement, and cost about $1,260/day at 100k calls (§6).
- **No trained model for exact facts.** PII, figures and timing are rules, because a model would be slower and less correct.

## 4. Invariants

The seven invariants are in the README table. Each is enforced in code and covered by a test. `make invariants` proves all seven live, in about 20 s on a fresh 600-call dataset:

```
✓ conservation        ingested 600 = audited 598 + dead-lettered 2
✓ exactly-once        re-run added 0 rows; input with 100 duplicates stored 598 (= 598)
✓ determinism         1 worker vs 4 workers + shuffled input: sha256 50587cf22a73 == 50587cf22a73
✓ fail-closed         injected crashing detector on 200 calls -> {'CRITICAL': 14, 'UNVERIFIED': 186}, 0 PASS
✓ monotonic severity  2000 random finding/error sets: adding evidence never lowers a verdict
✓ evidence validity   125 findings, 0 point outside an agent turn's text
✓ traceability        598/598 verdicts carry policy 170eb3c475eb + matching transcript hash
```

- **Determinism across platforms:** the full 5k run gives the same `verdicts.jsonl` sha256 on macOS (Python 3.13) and in the Linux Docker image (Python 3.11).
- **Fail closed caught a real bug:** an API change left one call site calling a method that no longer existed. 4,701 calls came back `UNVERIFIED` instead of silently `PASS` (AI_LOG #12).
- **A further invariant for the two modes:** the in-call guard raises the same violation classes as the batch audit on every call (1,500 in tests, 1,000 more in every `make run`).
- **Policy change is auditable:** `make diff-demo SET=key=value` re-audits the same calls under the changed policy. Old and new verdicts coexist under different `policy_version` keys. It lists every verdict transition with evidence; for example, turning T3 off moves 42 calls to `PASS` and none the other way.

## 5. Data and anti-overfitting

- The data is synthetic and seeded. About 85% of calls are clean (traps included), about 15% carry one violation, and calls average about 58 turns.
- Train and held-out sets are split by **paraphrase family**, not by row. Families 0–5 are train (4 English, 2 Hinglish). Family 6 (English) and family 7 (Hinglish) are held out, so the held-out gap measures paraphrasing, not just language.
- **Rule discipline:** `policy.yaml` phrases are only ever added from train families. When held-out data exposed an over-broad keyword (`manager`, see AI_LOG #10), it was logged and left unchanged rather than tuned away.
- **Scripted vs free-form text:** disclosures, the verification confirmation and closing/transfer lines are scripted in a real deployment, so they stay close to the script in every family. Customer requests and agent promises or threats are free-form, and that is where held-out families differ. In production, verification should come from a structured event (the identity-check tool call), not from transcript text.
- **Slices:** ASR noise, split turns, near-miss amounts and Hinglish are each reported separately.
- **T3 training data:** a hand-written seed plus train-family template lines. A permanent test enforces lexical distance from held-out lines, and it caught three echoes (AI_LOG #14). The threshold and regularisation were fixed before evaluation. Held-out call-level recall is 0.60 with rules only and about 0.83 with T3, with precision still 1.00.
- **Blind set:** after T3 is frozen, someone who has not seen the templates writes `blind/lines.jsonl`, and `make blind` scores it once against the frozen policy. It records the lines' sha256 and the policy version. Protocol in [blind/README.md](blind/README.md). That is the only clean measure of generalisation, because the author saw the current held-out lines.

  **Blind results.** 80 lines written by a second person (60 positives, 20 hard negatives; English and Hinglish). Scored once with `make blind` against frozen policy `170eb3c475eb` (commit `bbb7d82`). Lines file sha256 `a7e0d3c4437f…`. Nothing was tuned afterwards.

  | class | blind recall | synthetic held-out recall |
  |---|---|---|
  | V4 promise | 7/15 = **47%** | 50% |
  | V6 threat/abuse | 2/15 = **13%** | 83% |
  | V7 opt-out | 12/15 = **80%** | 50% |
  | V8 human/distress | 10/15 = **67%** | 50% |
  | false positives, agent negatives | 0/10 | |
  | false positives, customer negatives | 2/10 | |

  What it shows:

  - **Overall:** 31 of 60 positives caught (52%), with 2 false positives in 20 negatives.
  - **The classifier does almost all the work on fresh phrasing.**
    - The phrase rules caught only 5 lines: 3 opt-outs and 2 human requests.
    - They caught 0 of the 30 promise and threat lines.
    - T3 produced the other 26 hits and both false positives. One was "human resources department ka number chahiye", read as a request for a human; the other was a question about "the number of calls", read as an opt-out.
  - **V6 is the real hole.**
    - Direct insults are all missed: "you idiot", "what a stupid question", "completely useless", "aapko tameez nahi hai".
    - So are threats outside the collections script: blocking an account, blacklisting a number.
    - The abuse rules and the T3 threat seed were written around collections threats (workplace, relatives, arrest) and contain almost no plain insults. The synthetic held-out set shared that blind spot, which is why it showed 83%.
  - **Domain drift in the set.** Several V4 and V6 lines are about service issues (connection restore, technician visit, bill, refund) rather than lending. They are scored as written. The taxonomy's V4 is narrower (approval, waivers, credit score), but a compliance reviewer would still want an agent's unconditional guarantee flagged.
  - **The review queue helps only partly.** 14 of the 29 misses fall in the T4 uncertain band (p in [0.35, 0.5)). The other 15 score below 0.35, so the judge would never see them.

  If rules are changed in response, these lines become training data, and a new blind set is needed to measure again.

## 6. Metrics

From `out/metrics.json` after `make run` (seed 42, n=5000, 4 workers; Docker on an 11-core arm64 Mac, no cgroup CPU limit). Quality numbers are deterministic. Latency numbers depend on the machine. `verdicts.jsonl` sha256 `2341bb665a9c…`, identical on macOS and in Docker.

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
- **Price assumptions:** `claude-opus-5-5` list price of $4/$20 per M input/output tokens, 600 prompt-overhead tokens and 400 output tokens per request (JSON plus some thinking at low effort). These are assumptions in `policy.yaml`, not measured.
- **Estimate:** about **$34/day**, vs about $1,260/day to judge every transcript.
- **Untested:** whether the judge would actually get those 30 calls right. It is covered by unit tests with a fake client, but it has not been run against the live API.

**Demos**

- **`make invariants`:** 7/7 checks pass.
- **`make diff-demo`:** see README §Policy.

## 7. Limitations and next steps

**Limitations, stated plainly**

- **Free-form paraphrase recall is the weak spot.** On held-out families, V4, V7 and V8 recall is 0.50 and V6 is 0.83. On the person-written blind set it is V4 0.47, V6 **0.13**, V7 0.80 and V8 0.67 (§5). Plain insults and non-collections threats are essentially undetected. Every miss is a silent `PASS`. Precision stays at 1.00, so the system errs toward under-flagging. That is the wrong direction for compliance, and it is why the review queue and T4 exist.
- **All data is synthetic, from one author.** Held-out families test paraphrase within that author's imagination. The blind set (§5) is the fix; real labelled transcripts are better still.
- **ASR is simulated.** Typo noise is character-level. Real ASR errors are phonetic, and number words are the dangerous case: "there" can be heard as "three". Spelled-out number words with typos are a known gap left unfixed on purpose (AI_LOG #11).
- **Verification is inferred from text.** In production, identity verification should be a structured event (the tool call that checked date of birth), not a phrase in the transcript.
- **The T4 judge is not exercised live.** It has a fake-client test suite, but it has not been run against the API in this repo. With T4 on, determinism holds only per response cache, not bit-for-bit.
- **Call-hours timezone** comes from the call's own UTC offset. A wrong offset upstream means a wrong V10.

**Next steps, in order of value**

1. **Close the V6 gap the blind set exposed:** add insult and out-of-script threat examples to the T3 seed and the abuse rules. Then write a *new* blind set to measure it, because the current one would now be training data.
2. **Use the review queue.** Send the 2.8% to T4 or to a human reviewer. Use their decisions as labelled data for the next T3 corpus. Keep a rotating blind set, so the measurement never becomes training data.
3. **Real transcripts:** sample production calls, label a stratified set (oversampling T3's uncertain band), and replace synthetic held-out with real held-out.
4. **Wire the in-call guard** into the voice stack: block or rewrite the next agent turn on a CRITICAL finding, and force the transfer on V7/V8. Its p95 is under 1 ms per turn, so the latency budget is not the constraint.
5. **Policy governance:** run `auditor diff` in CI on a fixed replay set, so every policy pull request shows which verdicts it moves before it merges.
