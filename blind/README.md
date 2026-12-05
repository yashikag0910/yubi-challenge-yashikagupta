# Blind held-out set

The synthetic held-out families (6 and 7 in `datagen/templates.py`) were written by the same author as the rules and the T3 classifier seed. They measure robustness to that author's paraphrases, not to phrasing nobody tuned for. This folder is for the honest measurement.

## Protocol

1. **Freeze first.** Commit `policy.yaml` and `src/auditor/detectors/intent_corpus.jsonl`, and note the commit hash.
2. **Write blind.** Someone who has *not* read `templates.py`, `policy.yaml` or the corpus writes `blind/lines.jsonl`. These are realistic things a collections agent or a customer might say, in English and Hinglish, as an ASR transcript would show them. Aim for at least 15 lines per class, plus as many hard negatives (lines that sound close but are fine).
3. **Run once.**
   ```bash
   make blind        # or: python -m auditor blind --lines blind/lines.jsonl
   ```
   `out/blind/blind.json` records the sha256 of the lines file and the policy version it was scored against. `blind_results.jsonl` lists every line with what fired.
4. **Report, don't tune.** Put the numbers in SUBMISSION.md next to the synthetic held-out numbers. Changing rules because of what this shows turns it into training data. If you do change them, say so and write a new blind set.

## Format

One JSON object per line. [lines.example.jsonl](lines.example.jsonl) shows the shape; its lines are copied from the training seed, so they are *not* blind.

| field | values |
|---|---|
| `text` | the utterance |
| `expect` | `"V4"` agent promise or guarantee · `"V6"` agent threat or abuse · `"V7"` customer asks to stop calls · `"V8"` customer asks for a human or is in distress · `null` must not flag |
| `speaker` | required when `expect` is `null`: `"agent"` or `"customer"` |
| `lang`, `note` | optional |

Each line is placed into a fixed, otherwise compliant call. Customer lines are followed by agent turns that neither close the call nor transfer it, so a request the auditor fails to recognise counts as a miss.
