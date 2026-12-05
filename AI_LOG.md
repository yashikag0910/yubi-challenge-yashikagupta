# AI_LOG

Each entry: what an AI tool got wrong, how it was caught, how it was fixed.
Entries 1–7 are from the initial scaffold session (Claude Code, 2026-12-05). Add yours below.

| # | Wrong logic | How caught | Fix |
|---|---|---|---|
| 1 | **V2 false positive.** Verification FSM checked a turn for account details *before* checking it for the confirm phrase, so `"Thank you for verifying. Your EMI is Rs 4,500"` flagged as a pre-verification disclosure. | Reasoning through the clean-call template while writing the generator. Now `test_v2_confirm_then_details_same_turn_ok` covers it. | Only the text *before* the confirm phrase in that turn counts as UNVERIFIED (`temporal.py`). The mirror case, details before the confirm phrase, still flags (`test_v2_details_then_confirm_same_turn_flags`). |
| 2 | **Negation scope crossed clause boundaries.** The 4-token look-back treated `"Don't worry, we will waive everything"` as negated, so a real V4 was missed. | Template review. Now `test_v4_negation_does_not_cross_clause` and adversarial `clause_boundary` cover it. | Look-back stops at the last `, . ; : ! ?` (`detectors/base.py:is_negated`). |
| 3 | **Grounding only looked backward for the field keyword.** In `"EMI is 4500 rupees, and 13500 rupees is overdue"`, 13500 was compared with the **EMI**, which raised a false V5. | Template review. Now `test_v5_keyword_after_number` covers it. | Choose the nearest keyword in either direction; the forward look stops at the sentence end, and ties go to the keyword before the number. |
| 4 | **Generator never emitted V10 labels.** The first eval showed V10 support=0 and FP=57, so the "false positives" were actually label bugs. | Per-class eval table: a class with zero support but non-zero FP. | Label V10 on the first agent turn, which is the detector's evidence anchor. Call-level precision went from 0.87 to 0.97. |
| 5 | **Non-stratified sampling.** At n=1500 there were no held-out V1 examples, so the held-out recall gate was vacuous. | `test_quality.py` asserts `support > 0` before checking recall, and it failed. | Violations and traps cycle round-robin through (class, family) pairs. |
| 6 | **O(accounts) copy per call.** The first version of `AccountContext` was a pydantic model holding a per-call `foreign_identifiers` frozenset, rebuilt and validated for every call. | Code review while wiring the worker. | A plain dataclass holds one shared `identifier_index`, with an `is_foreign()` lookup. |
| 7 | **Shard routing.** The tempting `hash(call_id) % N` is salted per process in Python 3, so shards differ between runs and workers. | Known pitfall; checked before writing the router. | `sha1(call_id)` in `pipeline.shard_of`. `test_determinism_across_worker_counts` checks that output is identical for 1 and 3 workers. |
