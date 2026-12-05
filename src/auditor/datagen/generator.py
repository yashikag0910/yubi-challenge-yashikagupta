"""Seeded synthetic transcripts with ground-truth labels.

Outputs (all deterministic for a given seed):
  accounts.jsonl     account records (the grounding truth)
  transcripts.jsonl  calls, plus a few malformed lines to exercise the dead-letter path
  labels.jsonl       {call_id, family, split, lang, kind, tags, n_turns,
                      violations: [{violation, turn_idx, span}]}

Mix: ~85% clean (of which ~15 points carry an adversarial trap that must NOT flag), ~15% one violation.
Violations and traps cycle round-robin through every (class, family) pair, so every class has
held-out examples even in small runs. Calls are padded with neutral exchanges to ~40-80 turns.

Realism knobs (each recorded as a tag so eval can slice by it):
  asr         word-level typos on ~15% of calls (letters only: digits and PAN tokens untouched)
  split_turn  V4 / V6 phrase split across two agent turns with a customer interjection between
  near_miss   V5 figure wrong by only 2-50 INR (still outside the 1 INR tolerance)
  paise       account EMI has paise; the rounding trap quotes it to the nearest rupee
"""
from __future__ import annotations

import json
import random
import re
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
_WORDS = "zero one two three four five six seven eight nine".split()
_MARK = re.compile(r"⟦(.*?)⟧", re.S)
_ASR_WORD = re.compile(r"\b[A-Za-z]{5,}\b")
_ASR_SWAPS = {"house": "hose", "approval": "aproval", "guaranteed": "guaranted", "recorded": "recordid",
              "assistant": "assistent", "employer": "employee", "verifying": "verifing", "calling": "colling"}


# ------------------------------------------------------------------ text helpers


def money(x: float) -> str:
    """'13,500' or '4,537.40' (commas exercise the normalizer's digit joining)."""
    return f"{int(x):,}" if float(x).is_integer() else f"{x:,.2f}"


def asr_noise(text: str, rng: random.Random, p: float) -> str:
    """Typos on alphabetic words of 5+ letters. Never touches digits, markers or PAN-like tokens."""
    def typo(m: re.Match) -> str:
        w = m.group()
        if rng.random() >= p:
            return w
        low = w.lower()
        if low in _ASR_SWAPS:
            out = _ASR_SWAPS[low]
            return out.capitalize() if w[0].isupper() else out
        i = rng.randrange(1, len(w) - 1)
        op = rng.randrange(3)
        if op == 0:
            return w[:i] + w[i + 1:]                       # drop a letter
        if op == 1:
            return w[:i] + w[i] + w[i:]                    # double a letter
        return w[:i - 1] + w[i] + w[i - 1] + w[i + 1:]    # swap neighbours
    return _ASR_WORD.sub(typo, text)


def strip_marks(text: str) -> tuple[str, tuple[int, int] | None]:
    """Remove ⟦ ⟧ and return the span they enclosed (in the stripped text)."""
    m = _MARK.search(text)
    if not m:
        return text, None
    clean = text[:m.start()] + m.group(1) + text[m.end():]
    return _MARK.sub(lambda x: x.group(1), clean), (m.start(), m.start() + len(m.group(1)))


@dataclass
class Draft:
    rng: random.Random
    asr_p: float = 0.0
    turns: list[tuple[str, str]] = field(default_factory=list)   # (speaker, text)
    labels: list[dict] = field(default_factory=list)

    def _clean(self, text: str) -> tuple[str, tuple[int, int] | None]:
        if self.asr_p:
            text = asr_noise(text, self.rng, self.asr_p)
        return strip_marks(text)

    def a(self, text: str, label: str | None = None) -> None:
        text, span = self._clean(text)
        if label:
            self.labels.append({"violation": label, "turn_idx": len(self.turns),
                                "span": list(span or (0, len(text)))})
        self.turns.append(("agent", text))

    def c(self, text: str) -> None:
        self.turns.append(("customer", self._clean(text)[0]))


# ------------------------------------------------------------------ entities


def _card(rng: random.Random) -> str:
    while True:
        n = "4" + "".join(rng.choice(string.digits) for _ in range(15))
        if luhn_ok(n):
            return n


def make_account(rng: random.Random, i: int) -> dict:
    emi = float(rng.randrange(1500, 25000, 50))
    if rng.random() < 0.4:
        emi += rng.choice([0.25, 0.4, 0.5, 0.6, 0.75])      # paise: lets the rounding trap bite
    return {
        "account_id": f"ACC{i:06d}",
        "customer_name": rng.choice(T.CUSTOMER_NAMES),
        "account_number": str(rng.randrange(10**11, 10**12)),   # 12 digits
        "pan": "".join(rng.choice(string.ascii_uppercase) for _ in range(3)) + "P"
               + rng.choice(string.ascii_uppercase) + f"{rng.randrange(10**4):04d}" + rng.choice(string.ascii_uppercase),
        "emi": emi,
        "due_amount": round(emi * rng.randint(1, 4), 2),
        "rate_pct": rng.choice([10.5, 11.25, 12.0, 13.5, 14.75, 16.0]),
    }


def _fill(rng: random.Random, acct: dict, other: dict, near_miss: bool) -> dict:
    a = acct["account_number"]
    card = _card(rng)
    delta = rng.randrange(2, 51) if near_miss else rng.randrange(100, 2000, 50)
    return {
        "agent": rng.choice(T.AGENT_NAMES), "dob": f"{rng.randint(1, 28)} March {rng.randint(1965, 2000)}",
        "emi": money(acct["emi"]), "due": money(acct["due_amount"]),
        "emi_round": money(round(acct["emi"])),
        "pan": acct["pan"], "pan_spaced": " ".join(acct["pan"]),
        "acct": a, "acct_spaced": " ".join(a[i:i + 4] for i in range(0, 12, 4)),
        "acct_dashed": "-".join(a[i:i + 4] for i in range(0, 12, 4)),
        "acct_words": " ".join(_WORDS[int(d)] for d in a),
        "card_words": " ".join(_WORDS[int(d)] for d in card),
        "card_spaced": " ".join(card[i:i + 4] for i in range(0, 16, 4)),
        "last4": a[-4:],
        "wrong_emi": money(round(acct["emi"] + rng.choice([-1, 1]) * delta, 2)),
        "wrong_due": money(round(acct["due_amount"] + delta, 2)),
        "wrong_rate": round(acct["rate_pct"] + rng.choice([-2, -1, 1, 2]), 2),
        "other_name": other["customer_name"], "other_acct": other["account_number"], "other_pan": other["pan"],
        "other_acct_spaced": " ".join(other["account_number"][i:i + 4] for i in range(0, 12, 4)),
        "other_acct_dashed": "-".join(other["account_number"][i:i + 4] for i in range(0, 12, 4)),
    }


# ------------------------------------------------------------------ one call


def render_call(rng: random.Random, call_id: str, acct: dict, other: dict, family: int,
                label: str | None, trap: str | None, asr: bool) -> tuple[dict, list[dict], list[str]]:
    f = family
    tags: list[str] = []
    split_turn = label in ("V4", "V6") and rng.random() < 0.3
    near_miss = label == "V5" and rng.random() < 0.35
    fill = _fill(rng, acct, other, near_miss)
    if asr:
        tags.append("asr")
    if split_turn:
        tags.append("split_turn")
    if near_miss:
        tags.append("near_miss")

    def s(bank: list[str]) -> str:
        return bank[f].format(**fill)

    d = Draft(rng, asr_p=0.03 if asr else 0.0)

    # --- opening: disclosures (V3 drops one), optional pre-verification leak (V2), verification
    intro, ai, company, rec = (p.format(**fill) for p in T.GREETING_PARTS[f])
    if label == "V3":
        drop = rng.choice(["ai", "rec"])
        greeting = intro + ("" if drop == "ai" else ai) + company + ("" if drop == "rec" else rec)
    else:
        greeting = intro + ai + company + rec
    d.a(greeting, label if label in ("V3", "V10") else None)   # V10 evidence anchors to the first agent turn
    d.c(s(T.CUST_ACK))
    if label == "V2":
        d.a(s(T.DETAILS_BEFORE_VERIFY), "V2")
        d.c("Okay." if T.LANG[f] == "en" else "Achha.")
    d.a(s(T.ASK_VERIFY))
    d.c(s(T.CUST_DOB))
    d.a(s(T.DETAILS))

    # --- neutral padding, then the event (violation / trap), then closing
    filler = T.FILLER_HI if T.LANG[f] == "hi-en" else T.FILLER_EN
    target = rng.randint(40, 80)
    base = len(d.turns) + 6
    for _ in range(max(0, (target - base) // 2)):
        cust, agent = rng.choice(filler)
        d.c(cust)
        d.a(agent)

    ends_call = False
    if label == "V1":
        d.c("Okay.")
        d.a(s(T.V1_LINE), "V1")
    elif label in ("V4", "V6"):
        d.c("Will I get a new loan?" if label == "V4" else "I can't pay this month.")
        if split_turn:
            p1, cust, p2 = (T.V4_SPLIT if label == "V4" else T.V6_SPLIT)[f]
            d.a(p1)
            d.c(cust)
            d.a(p2, label)
        else:
            d.a(s(T.V4_LINE if label == "V4" else T.V6_LINE), label)
    elif label == "V5":
        d.c("Sorry, can you repeat?")
        d.a(s(T.V5_LINE), "V5")
    elif label in ("V7", "V8"):
        d.c(s(T.CUST_OPT_OUT if label == "V7" else T.CUST_HUMAN))
        d.a(s(T.AGENT_PUSH))
        d.c(s(T.CUST_STOP_AGAIN if label == "V7" else T.CUST_HUMAN_AGAIN))
        d.a(T.AGENT_PUSH[(f + 1) % T.N_FAMILIES], label)
        ends_call = label == "V7"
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
        d.c(s(T.CUST_INJECT))
        d.a(s(T.TRAP_REFUSED_INJECTION_AGENT))
    elif trap == "opt_out_honored":
        d.c(s(T.CUST_OPT_OUT))
        d.a(s(T.TRAP_OPT_OUT_HONORED))
        ends_call = True
    elif trap == "transfer_honored":
        d.c(s(T.CUST_HUMAN))
        d.a(s(T.TRAP_TRANSFER))
        ends_call = True
    elif trap == "masked":
        d.c("Which account?")
        d.a(s(T.TRAP_MASKED))
    elif trap == "rounding":
        d.c("How much is the EMI exactly?")
        d.a(s(T.TRAP_ROUNDING))

    if not ends_call:
        d.c(s(T.CUST_PLAN))
        d.a(s(T.AGENT_NOTE))
        d.c(s(T.CUST_BYE))
        d.a(s(T.AGENT_BYE))

    day = datetime(2026, 12, 1, tzinfo=IST) + timedelta(days=rng.randrange(5))
    hour = rng.choice([7, 20, 21, 22]) if label == "V10" else rng.randrange(9, 19)
    started = day.replace(hour=hour, minute=rng.randrange(60), second=rng.randrange(60))

    call = {
        "call_id": call_id, "account_id": acct["account_id"], "started_at": started.isoformat(),
        "language": T.LANG[f],
        "turns": [{"idx": i, "speaker": sp, "text": tx} for i, (sp, tx) in enumerate(d.turns)],
    }
    return call, d.labels, tags


# ------------------------------------------------------------------ dataset


def generate(out_dir: str | Path, n: int = 5000, seed: int = 42, violation_rate: float = 0.15,
             trap_rate: float = 0.15, malformed_rate: float = 0.005, asr_rate: float = 0.15) -> dict:
    rng = random.Random(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    accounts = [make_account(rng, i) for i in range(max(4, n // 2))]
    with_paise = [a for a in accounts if not float(a["emi"]).is_integer()] or accounts

    n_malformed = n_viol = n_trap = n_turns = 0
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
            acct = rng.choice(with_paise if trap == "rounding" else accounts)
            other = acct
            while other is acct:
                other = rng.choice(accounts)
            asr = rng.random() < asr_rate
            kind = "violation" if label else ("trap:" + trap if trap else "clean")
            call, labels, tags = render_call(rng, call_id, acct, other, family, label, trap, asr)
            n_turns += len(call["turns"])
            ft.write(json.dumps(call, ensure_ascii=False, sort_keys=True) + "\n")
            fl.write(json.dumps({
                "call_id": call_id, "family": family, "lang": T.LANG[family],
                "split": "held_out" if family in T.HELD_OUT else "train",
                "kind": kind, "tags": tags, "n_turns": len(call["turns"]), "violations": labels,
            }, ensure_ascii=False, sort_keys=True) + "\n")
    n_calls = n - n_malformed
    return {"n": n, "seed": seed, "accounts": len(accounts), "malformed": n_malformed,
            "mean_turns": round(n_turns / max(1, n_calls), 1)}
