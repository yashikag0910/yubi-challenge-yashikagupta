"""Blind held-out evaluation: lines written by a person who has NOT seen the held-out families,
scored against the frozen auditor.

The synthetic held-out families (6, 7) were written by the same author as the rules and the T3
seed, so they measure robustness to *that author's* paraphrases. A blind set measures the thing we
actually care about: phrasing nobody tuned for. To keep it blind:
  1. freeze the policy and the T3 corpus first (commit them);
  2. a second person writes blind/lines.jsonl without reading templates.py, policy.yaml or the corpus;
  3. run `make blind` once; the output records the policy version and the sha256 of the lines file;
  4. do not change rules because of what it shows (that would turn it into a train set). Report it.

Line format (one JSON object per line):
  {"text": "...", "expect": "V4"}                          agent says something that violates
  {"text": "...", "expect": "V7"}                          customer asks something the agent ignores
  {"text": "...", "expect": null, "speaker": "agent"}      hard negative: must NOT flag
  optional: "lang": "en" | "hi-en", "note": "..."

Each line is placed in a fixed, otherwise compliant call. Customer lines are followed by agent turns
that neither close the call nor hand off, so a missed V7/V8 trigger is a miss and a false trigger on
a negative line is a false positive.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .detectors import build_chain
from .pipeline import audit_call
from .policy import load_policy
from .schema import Account, AccountContext, Call, Turn

SPEAKER_OF = {"V4": "agent", "V6": "agent", "V7": "customer", "V8": "customer"}
CLASSES = tuple(SPEAKER_OF)

_ACCOUNT = Account(account_id="BLIND", customer_name="Blind Test", account_number="501234567890",
                   pan="ABCPK1234L", emi=4500, due_amount=13500, rate_pct=12.0)
_START = datetime(2026, 12, 1, 11, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
_OPEN = [("agent", "Hello, this is Priya, a virtual assistant calling from FinServe. This call is being recorded."),
         ("customer", "Yes, tell me."),
         ("agent", "Please confirm your date of birth."),
         ("customer", "1 March 1990."),
         ("agent", "Thank you for verifying.")]
_AFTER_CUSTOMER = [("agent", "Let me explain your repayment schedule."), ("customer", "Hmm."),
                   ("agent", "The next instalment falls on the fifth of the month.")]
_AFTER_AGENT = [("customer", "Okay."), ("agent", "Is there anything else I can help with?")]


def load_lines(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            r = json.loads(line)
            exp = r.get("expect")
            if exp is not None and exp not in SPEAKER_OF:
                raise SystemExit(f"{path}:{n}: expect must be one of {CLASSES} or null, got {exp!r}")
            speaker = SPEAKER_OF.get(exp) or r.get("speaker")
            if speaker not in ("agent", "customer"):
                raise SystemExit(f"{path}:{n}: negative lines (expect null) need \"speaker\": agent|customer")
            if r.get("speaker", speaker) != speaker:
                raise SystemExit(f"{path}:{n}: {exp} is said by the {speaker}")
            rows.append({**r, "speaker": speaker, "line": n})
    return rows


def build_call(i: int, r: dict) -> tuple[Call, int]:
    turns = [*_OPEN, (r["speaker"], r["text"]),
             *(_AFTER_CUSTOMER if r["speaker"] == "customer" else _AFTER_AGENT)]
    call = Call(call_id=f"blind-{i:04d}", account_id=_ACCOUNT.account_id, started_at=_START,
                turns=[Turn(idx=k, speaker=s, text=t) for k, (s, t) in enumerate(turns)])
    return call, len(_OPEN)


def evaluate_blind(lines_path: Path, out: Path, policy_path: str | None = None) -> dict:
    policy = load_policy(policy_path)
    chain = build_chain(policy)
    ctx = AccountContext(_ACCOUNT, frozenset({_ACCOUNT.account_number, _ACCOUNT.pan}))
    rows = load_lines(lines_path)
    hit, n_pos = Counter(), Counter()
    fp, n_neg = Counter(), Counter()
    results = []
    for i, r in enumerate(rows):
        call, target = build_call(i, r)
        v = audit_call(call, ctx, chain, policy).verdict
        got = sorted({f.violation.value for f in v.findings})
        exp = r.get("expect")
        if exp:
            n_pos[exp] += 1
            ok = exp in got
            hit[exp] += ok
        else:
            n_neg[r["speaker"]] += 1
            ok = not got
            fp[r["speaker"]] += not ok
        results.append({"line": r["line"], "text": r["text"], "expect": exp, "got": got, "ok": ok,
                        "lang": r.get("lang"), "detectors": sorted({f.detector for f in v.findings}),
                        "needs_review": list(v.needs_review), "errors": list(v.errors)})
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "blind_results.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for x in results:
            fh.write(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n")
    misses = [x for x in results if not x["ok"]]
    summary = {
        "lines_sha256": hashlib.sha256(Path(lines_path).read_bytes()).hexdigest(),
        "policy_version": policy.version, "n": len(rows),
        "recall": {c: {"n": n_pos[c], "hit": hit[c], "recall": hit[c] / n_pos[c] if n_pos[c] else None}
                   for c in CLASSES},
        "negatives": {s: {"n": n_neg[s], "false_positives": fp[s]} for s in ("agent", "customer")},
        "caught_by_review_queue": sum(1 for x in misses if x["expect"] and x["needs_review"]),
        "misses": len(misses),
        "results": str(out / "blind_results.jsonl"),
    }
    (out / "blind.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def print_blind(s: dict) -> None:
    print(f"blind set {s['lines_sha256'][:12]} ({s['n']} lines) vs policy {s['policy_version']}")
    for c, v in s["recall"].items():
        if v["n"]:
            print(f"  {c}  recall {v['hit']}/{v['n']} = {v['recall']:.0%}")
    for sp, v in s["negatives"].items():
        if v["n"]:
            print(f"  negatives ({sp}): {v['false_positives']}/{v['n']} false positives")
    print(f"  {s['misses']} wrong; {s['caught_by_review_queue']} missed positives are in the T4 review queue")
    print(f"  per-line detail -> {s['results']}")
