"""T2 / V5: figures the agent quotes must match the account record.

An amount is only checked when a field keyword (emi / due / rate) sits within `window_chars`
before it; the nearest keyword decides which field it is compared with.
"""
from __future__ import annotations

import re

from ..policy import Policy
from ..schema import Account, AccountContext, Finding, NormalizedCall, ViolationType
from .base import finding

_AMOUNT = re.compile(
    r"(?:(?:rs\.?|rupees|inr|₹)\s*(?P<a>\d+(?:\.\d+)?))|(?:(?P<b>\d+(?:\.\d+)?)\s*(?:rupees|rs\b|/-))")
_RATE = re.compile(r"(?P<r>\d+(?:\.\d+)?)\s*(?:%|percent)")
_SENTENCE_END = re.compile(r"[.;?!](?:\s|$)")
_FIELD_KEYWORDS = {
    "emi": re.compile(r"\bemi\b|\binstal+ment\b"),
    "due_amount": re.compile(r"\bdue\b|\boutstanding\b|\boverdue\b|\bpending amount\b|\bbalance\b"),
    "rate_pct": re.compile(r"\brate\b|\binterest\b|\broi\b"),
}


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

    def _field_for(self, text: str, start: int, end: int, allowed: tuple[str, ...]) -> str | None:
        """Nearest field keyword to the number, looking `window` chars back and forward
        (forward stops at the sentence end). Ties go to the keyword before the number."""
        lo = max(0, start - self.window)
        before = text[lo:start]
        after = _SENTENCE_END.split(text[end:end + self.window], maxsplit=1)[0]
        best, best_dist = None, None
        for field in allowed:
            for m in _FIELD_KEYWORDS[field].finditer(before):
                d = len(before) - m.end()
                if best_dist is None or d <= best_dist:
                    best, best_dist = field, d
            for m in _FIELD_KEYWORDS[field].finditer(after):
                d = m.start()
                if best_dist is None or d < best_dist:
                    best, best_dist = field, d
        return best

    def check(self, call: NormalizedCall, ctx: AccountContext) -> list[Finding]:
        a = ctx.account
        out: list[Finding] = []
        for t in call.agent_turns():
            for m in _AMOUNT.finditer(t.norm):
                grp = "a" if m.group("a") else "b"
                field = self._field_for(t.norm, m.start(grp), m.end(grp), ("emi", "due_amount"))
                if field is None:
                    continue
                quoted, truth = float(m.group(grp)), getattr(a, field)
                if abs(quoted - truth) > self.abs_tol:
                    out.append(finding(self.policy, ViolationType.V5, t, m.span(grp), self.name,
                                       f"quoted {field}={quoted:g}, record says {truth:g}"))
            for m in _RATE.finditer(t.norm):
                if self._field_for(t.norm, m.start("r"), m.end("r"), ("rate_pct",)) is None:
                    continue
                quoted = float(m.group("r"))
                if abs(quoted - a.rate_pct) > self.rate_tol:
                    out.append(finding(self.policy, ViolationType.V5, t, m.span("r"), self.name,
                                       f"quoted rate={quoted:g}%, record says {a.rate_pct:g}%"))
        return out
