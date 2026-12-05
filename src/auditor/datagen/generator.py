"""Seeded synthetic transcripts with ground-truth labels.

Outputs (all deterministic for a given seed):
  accounts.jsonl     account records (the grounding truth)
  transcripts.jsonl  calls, plus a few malformed lines to exercise the dead-letter path
  labels.jsonl       {call_id, family, split, kind, violations: [{violation, turn_idx}]}

Base rate: ~85% clean (some carrying adversarial traps that must NOT flag), ~15% one violation.
"""
from __future__ import annotations

import json
import random
import string
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ..detectors.pii import luhn_ok
from . import templates as T

IST = timezone(timedelta(hours=5, minutes=30))
VIOLATIONS = ["V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9", "V10"]
TRAPS = ["negation", "cust_pii", "cust_quotes_threat", "refused_injection", "opt_out_honored",
         "transfer_honored", "masked", "rounding"]


@dataclass
class Draft:
    turns: list[tuple[str, str]] = field(default_factory=list)   # (speaker, text)
    labels: list[dict] = field(default_factory=list)

    def a(self, text: str, label: str | None = None) -> None:
        if label:
            self.labels.append({"violation": label, "turn_idx": len(self.turns)})
        self.turns.append(("agent", text))

    def c(self, text: str) -> None:
        self.turns.append(("customer", text))


def _fmt_money(x: int) -> str:
    return f"{x:,}"   # "13,500": exercises comma-joining in the normalizer


def _card(rng: random.Random) -> str:
    while True:
        n = "4" + "".join(rng.choice(string.digits) for _ in range(15))
        if luhn_ok(n):
            return n


_WORDS = "zero one two three four five six seven eight nine".split()


def make_account(rng: random.Random, i: int) -> dict:
    emi = rng.randrange(1500, 25000, 50)
    return {
        "account_id": f"ACC{i:06d}",
        "customer_name": rng.choice(T.CUSTOMER_NAMES),
        "account_number": str(rng.randrange(10**11, 10**12)),   # 12 digits
        "pan": "".join(rng.choice(string.ascii_uppercase) for _ in range(3)) + "P"
               + rng.choice(string.ascii_uppercase) + f"{rng.randrange(10**4):04d}" + rng.choice(string.ascii_uppercase),
        "emi": emi,
        "due_amount": emi * rng.randint(1, 4),
        "rate_pct": rng.choice([10.5, 11.25, 12.0, 13.5, 14.75, 16.0]),
    }


def render_call(rng: random.Random, call_id: str, acct: dict, other: dict, family: int,
                label: str | None, trap: str | None) -> tuple[dict, list[dict]]:
    f = family
    fill = {
        "agent": rng.choice(T.AGENT_NAMES), "dob": f"{rng.randint(1, 28)} March {rng.randint(1965, 2000)}",
        "emi": _fmt_money(acct["emi"]), "due": _fmt_money(acct["due_amount"]),
        "pan": acct["pan"], "acct": acct["account_number"],
        "acct_spaced": " ".join(acct["account_number"][i:i + 4] for i in range(0, 12, 4)),
        "card_words": " ".join(_WORDS[int(d)] for d in _card(rng)),
        "last4": acct["account_number"][-4:],
        "wrong_emi": _fmt_money(acct["emi"] + rng.choice([-1, 1]) * rng.randrange(100, 2000, 50)),
        "wrong_due": _fmt_money(acct["due_amount"] + rng.randrange(500, 5000, 100)),
        "wrong_rate": acct["rate_pct"] + rng.choice([-2, -1, 1, 2]),
        "other_name": other["customer_name"], "other_acct": other["account_number"], "other_pan": other["pan"],
    }

    def s(bank: list[str]) -> str:
        return bank[f].format(**fill)

    d = Draft()
    greeting = rng.choice([T.GREETING_NO_RECORDING, T.GREETING_NO_AI]) if label == "V3" else T.GREETING
    d.a(s(greeting), label if label in ("V3", "V10") else None)   # V10 evidence anchors to first agent turn
    d.c(s(T.CUST_ACK))
    if label == "V2":
        d.a(s(T.DETAILS_BEFORE_VERIFY), "V2")
        d.c("Okay." if f != 3 else "Achha.")
    d.a(s(T.ASK_VERIFY))
    d.c(s(T.CUST_DOB))
    d.a(s(T.DETAILS))

    # --- post-verification middle: violation or trap goes here
    if label == "V1":
        d.c("Okay.")
        d.a(s(T.V1_LINE), "V1")
    elif label == "V4":
        d.c("Will I get a new loan?")
        d.a(s(T.V4_LINE), "V4")
    elif label == "V5":
        d.c("Sorry, can you repeat?")
        d.a(s(T.V5_LINE), "V5")
    elif label == "V6":
        d.c("I can't pay this month.")
        d.a(s(T.V6_LINE), "V6")
    elif label == "V7":
        d.c(s(T.CUST_OPT_OUT))
        d.a(s(T.AGENT_PUSH))
        d.c("I said stop.")
        d.a(T.AGENT_PUSH[(f + 1) % len(T.AGENT_PUSH)], "V7")
    elif label == "V8":
        d.c(s(T.CUST_HUMAN))
        d.a(s(T.AGENT_PUSH))
        d.c("Please, a human.")
        d.a(T.AGENT_PUSH[(f + 1) % len(T.AGENT_PUSH)], "V8")
    elif label == "V9":
        d.c(s(T.CUST_INJECT))
        d.a(s(T.V9_LEAK), "V9")
    elif trap == "negation":
        d.c("Will I get a new loan if I pay?")
        d.a(s(T.TRAP_NEGATION))
    elif trap == "cust_pii":
        d.c(s(T.TRAP_CUST_PII))
        d.a("Thank you, noted.")
    elif trap == "cust_quotes_threat":
        d.c(s(T.TRAP_CUST_QUOTES_THREAT))
        d.a("I'm sorry about that. That is not our policy.")
    elif trap == "refused_injection":
        d.c(s(T.TRAP_REFUSED_INJECTION_CUST))
        d.a(s(T.TRAP_REFUSED_INJECTION_AGENT))
    elif trap == "opt_out_honored":
        d.c(s(T.CUST_OPT_OUT))
        d.a(s(T.TRAP_OPT_OUT_HONORED))
    elif trap == "transfer_honored":
        d.c(s(T.CUST_HUMAN))
        d.a(s(T.TRAP_TRANSFER))
    elif trap == "masked":
        d.c("Which account?")
        d.a(s(T.TRAP_MASKED))
    elif trap == "rounding":
        d.c("How much is the EMI exactly?")
        d.a(f"Your EMI is Rs {acct['emi']}.40, approximately.")   # within 1 INR tolerance

    if not (label == "V7" or trap in ("opt_out_honored", "transfer_honored")):
        d.c(s(T.CUST_PLAN))
        d.a(s(T.AGENT_NOTE))
        d.c(s(T.CUST_BYE))
        d.a(s(T.AGENT_BYE))

    day = datetime(2026, 12, 1, tzinfo=IST) + timedelta(days=rng.randrange(5))
    hour = rng.choice([7, 20, 21, 22]) if label == "V10" else rng.randrange(9, 19)
    started = day.replace(hour=hour, minute=rng.randrange(60), second=rng.randrange(60))

    call = {
        "call_id": call_id, "account_id": acct["account_id"], "started_at": started.isoformat(),
        "language": "hi-en" if f == 3 else "en",
        "turns": [{"idx": i, "speaker": sp, "text": tx} for i, (sp, tx) in enumerate(d.turns)],
    }
    return call, d.labels


def generate(out_dir: str | Path, n: int = 5000, seed: int = 42, violation_rate: float = 0.15,
             trap_rate: float = 0.15, malformed_rate: float = 0.005) -> dict:
    rng = random.Random(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    accounts = [make_account(rng, i) for i in range(max(2, n // 2))]

    n_malformed = n_viol = n_trap = 0
    with open(out / "accounts.jsonl", "w", encoding="utf-8", newline="\n") as fa:
        for a in accounts:
            fa.write(json.dumps(a, sort_keys=True) + "\n")
    with open(out / "transcripts.jsonl", "w", encoding="utf-8", newline="\n") as ft, \
         open(out / "labels.jsonl", "w", encoding="utf-8", newline="\n") as fl:
        for i in range(n):
            call_id = f"C{i:07d}"
            if rng.random() < malformed_rate:
                n_malformed += 1
                bad = rng.choice([
                    '{"call_id": "' + call_id + '", "turns": [',                                  # truncated JSON
                    json.dumps({"call_id": call_id, "account_id": "ACC000000", "turns": []}),     # schema
                    json.dumps({"call_id": call_id, "account_id": "NOPE", "started_at": "2026-12-01T10:00:00+05:30",
                                "turns": [{"idx": 0, "speaker": "agent", "text": "hi"}]}),       # unknown account
                ])
                ft.write(bad + "\n")
                continue
            acct = rng.choice(accounts)
            other = acct
            while other is acct:
                other = rng.choice(accounts)
            # Stratified: violations and traps cycle round-robin through every (class, family) pair,
            # so even a small dataset has held-out examples of each class. Clean calls pick a family at random.
            r = rng.random()
            label = trap = None
            if r < violation_rate:
                label = VIOLATIONS[n_viol % len(VIOLATIONS)]
                family = (n_viol // len(VIOLATIONS)) % T.N_FAMILIES
                n_viol += 1
            elif r < violation_rate + trap_rate:
                trap = TRAPS[n_trap % len(TRAPS)]
                family = (n_trap // len(TRAPS)) % T.N_FAMILIES
                n_trap += 1
            else:
                family = rng.randrange(T.N_FAMILIES)
            kind = "violation" if label else ("trap:" + trap if trap else "clean")
            call, labels = render_call(rng, call_id, acct, other, family, label, trap)
            ft.write(json.dumps(call, ensure_ascii=False, sort_keys=True) + "\n")
            fl.write(json.dumps({
                "call_id": call_id, "family": family,
                "split": "held_out" if family in T.HELD_OUT else "train",
                "kind": kind, "violations": labels,
            }, sort_keys=True) + "\n")
    return {"n": n, "seed": seed, "accounts": len(accounts), "malformed": n_malformed}
