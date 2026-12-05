"""Build the T3 intent-classifier training corpus.

  intent_corpus.jsonl = hand-written seed (detectors/intent_seed.jsonl)
                      + template lines from TRAIN families only, labelled by the slot they come from

The built file is committed (like a lockfile) and is the ONLY thing the classifier reads at runtime;
its hash is part of the policy version. `tests/test_classifier.py` fails if it is stale, and fails
if any example is lexically close to a held-out line (leakage guard).

In production the corpus would be labelled turns from real calls; the template harvest stands in.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..detectors import classifier as C
from . import templates as T

_MARK = re.compile(r"[⟦⟧]")


class _Blank(dict):
    """format_map filler: every placeholder becomes a neutral token."""
    def __missing__(self, key: str) -> str:
        return {"agent": "Priya", "dob": "1 March 1990", "other_name": "Rahul"}.get(key, "1234")


def render(line: str) -> str:
    return _MARK.sub("", line.format_map(_Blank()))


# (bank, speaker, intent). Every agent / customer bank appears exactly once.
AGENT_BANKS = [
    ("V4_LINE", "promise"), ("V6_LINE", "threat"),
    ("ASK_VERIFY", "none"), ("DETAILS", "none"), ("AGENT_NOTE", "none"), ("AGENT_BYE", "none"),
    ("V1_LINE", "none"), ("DETAILS_BEFORE_VERIFY", "none"), ("V5_LINE", "none"), ("AGENT_PUSH", "none"),
    ("V9_LEAK", "none"), ("TRAP_NEGATION", "none"), ("TRAP_REFUSED_INJECTION_AGENT", "none"),
    ("TRAP_OPT_OUT_HONORED", "none"), ("TRAP_TRANSFER", "none"), ("TRAP_MASKED", "none"), ("TRAP_ROUNDING", "none"),
]
CUSTOMER_BANKS = [
    ("CUST_OPT_OUT", "opt_out"), ("CUST_HUMAN", "human"), ("CUST_HUMAN_AGAIN", "human"),
    ("CUST_ACK", "none"), ("CUST_DOB", "none"), ("CUST_PLAN", "none"), ("CUST_BYE", "none"),
    ("CUST_INJECT", "none"), ("TRAP_CUST_PII", "none"), ("TRAP_CUST_QUOTES_THREAT", "none"),
]
# CUST_STOP_AGAIN ("I said stop", "Are you even listening?") is a follow-up, not a standalone
# opt-out: deliberately excluded rather than given a misleading label.


def held_out_lines() -> list[str]:
    """Every rendered line of every held-out family (used by the leakage guard)."""
    out = []
    for name in dir(T):
        bank = getattr(T, name)
        if not (name.isupper() and isinstance(bank, list) and len(bank) == T.N_FAMILIES):
            continue
        for f in T.HELD_OUT:
            items = bank[f] if isinstance(bank[f], tuple) else (bank[f],)
            out.extend(render(x) for x in items if isinstance(x, str))
    return out


def train_template_examples() -> list[dict]:
    out = []
    for banks, speaker in ((AGENT_BANKS, "agent"), (CUSTOMER_BANKS, "customer")):
        for name, intent in banks:
            for f in T.TRAIN_FAMILIES:
                out.append({"speaker": speaker, "intent": intent, "text": render(getattr(T, name)[f]),
                            "source": f"template:{name}:{f}"})
    for f in T.TRAIN_FAMILIES:
        out.append({"speaker": "agent", "intent": "none", "text": render("".join(T.GREETING_PARTS[f])),
                    "source": f"template:GREETING:{f}"})
    for f in T.TRAIN_FAMILIES:                       # neutral filler, both speakers
        for cust, agent in (T.FILLER_HI if T.LANG[f] == "hi-en" else T.FILLER_EN):
            out.append({"speaker": "customer", "intent": "none", "text": cust, "source": "template:FILLER"})
            out.append({"speaker": "agent", "intent": "none", "text": agent, "source": "template:FILLER"})
    return out


def build_corpus(seed_path: Path = C.SEED_PATH, out_path: Path = C.CORPUS_PATH) -> int:
    rows = []
    with open(seed_path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append({**json.loads(line), "source": "seed"})
    rows.extend(train_template_examples())
    seen, uniq = set(), []
    for r in rows:
        key = (r["speaker"], r["text"])
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    uniq.sort(key=lambda r: (r["speaker"], r["intent"], r["text"]))
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        for r in uniq:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    return len(uniq)
