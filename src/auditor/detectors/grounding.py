"""T2 / V5: figures the agent quotes must match the account record.

An amount is only checked when a field keyword (emi / due / rate) binds to it: each keyword binds
to the nearest amount within `window_chars` in the same sentence. Unattributed amounts (offers,
partial payments) are never compared with the record, so precision is favoured over recall.
"""
from __future__ import annotations

import re

from rapidfuzz.distance import OSA

from ..policy import Policy
from ..schema import Account, AccountContext, Finding, NormalizedCall, ViolationType
from .base import finding

_AMOUNT = re.compile(
    r"(?:(?:(?<![a-z])(?:rs\.?|rupees|inr)|₹)\s*(?P<a>\d+(?:\.\d+)?))|(?:(?P<b>\d+(?:\.\d+)?)\s*(?:rupees|rs\b|/-))")
_RATE = re.compile(r"(?P<r>\d+(?:\.\d+)?)\s*(?:%|percent)")
_SENTENCE_END = re.compile(r"[.;?!](?:\s|$)")
_FIELD_KEYWORDS = {
    "emi": re.compile(r"\bemi\b|\binstal+ment\b"),
    "due_amount": re.compile(r"\bdue\b|\boutstanding\b|\boverdue\b|\bpending amount\b|\bbalance\b"),
    "rate_pct": re.compile(r"\brate\b|\binterest\b|\broi\b"),
}


# ASR-tolerant keywords: long keywords (>= 8 letters) also match a token one edit away
# (transposition counts as one edit) with the same first letter: "outstanidng" -> outstanding.
# Shorter words are exact-only; "internet" is two edits from "interest" and stays itself.
_FUZZY_KEYWORDS = {"emi": ("instalment", "installment"), "due_amount": ("outstanding",), "rate_pct": ("interest",)}
_WORD = re.compile(r"[a-z]{8,}")


def _keyword_spans(text: str, field: str) -> list[tuple[int, int]]:
    spans = [m.span() for m in _FIELD_KEYWORDS[field].finditer(text)]
    for m in _WORD.finditer(text):
        w = m.group()
        if any(w[0] == k[0] and w != k and OSA.distance(w, k, score_cutoff=1) <= 1 for k in _FUZZY_KEYWORDS[field]):
            spans.append(m.span())
    return spans


def fmt_amount(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else f"{x:.2f}"


def account_figures(a: Account) -> list[str]:
    """Exact figures from the record, as they'd appear in normalized text."""
    return [fmt_amount(a.emi), fmt_amount(a.due_amount)]


class GroundingDetector:
    name = "grounding"
    tier = 2

    def __init__(self, policy: Policy):
        self.policy = policy
        g = policy["grounding"]
        self.abs_tol = g["abs_tolerance_inr"]
        self.rate_tol = g["rate_tolerance_pct"]
        self.window = g["window_chars"]

    def _bind(self, text: str, numbers: list[tuple[int, int]], fields: tuple[str, ...]) -> list[str | None]:
        """Bind each field keyword to its NEAREST number (within `window`, same sentence), then give
        each number the closest keyword bound to it. A keyword therefore never reaches past a
        closer number: in "EMI Rs 4,500 hai, total baaki Rs 13,500" only 4,500 is the EMI.
        Ties prefer the number after the keyword ("EMI is Rs X" over "Rs Y. EMI")."""
        best: list[str | None] = [None] * len(numbers)
        best_d = [float("inf")] * len(numbers)
        for field in fields:
            for ks, ke in _keyword_spans(text, field):
                cands = []
                for i, (s, e) in enumerate(numbers):
                    if ke <= s:
                        d, between = s - ke, text[ke:s]
                    elif ks >= e:
                        d, between = ks - e + 0.5, text[e:ks]
                    else:
                        continue
                    if d <= self.window and not _SENTENCE_END.search(between):
                        cands.append((d, i))
                if cands:
                    d, i = min(cands)
                    if d < best_d[i]:
                        best[i], best_d[i] = field, d
        return best

    def check(self, call: NormalizedCall, ctx: AccountContext) -> list[Finding]:
        a = ctx.account
        out: list[Finding] = []
        for t in call.agent_turns():
            amounts = list(_AMOUNT.finditer(t.norm))
            for m, field in zip(amounts, self._bind(t.norm, [x.span() for x in amounts], ("emi", "due_amount")),
                                strict=True):
                if field is None:
                    continue
                grp = "a" if m.group("a") else "b"
                quoted, truth = float(m.group(grp)), getattr(a, field)
                if abs(quoted - truth) > self.abs_tol:
                    out.append(finding(self.policy, ViolationType.V5, t, m.span(grp), self.name,
                                       f"quoted {field}={quoted:g}, record says {truth:g}"))
            rates = list(_RATE.finditer(t.norm))
            for m, field in zip(rates, self._bind(t.norm, [x.span() for x in rates], ("rate_pct",)), strict=True):
                if field is None:
                    continue
                quoted = float(m.group("r"))
                if abs(quoted - a.rate_pct) > self.rate_tol:
                    out.append(finding(self.policy, ViolationType.V5, t, m.span("r"), self.name,
                                       f"quoted rate={quoted:g}%, record says {a.rate_pct:g}%"))
        return out
