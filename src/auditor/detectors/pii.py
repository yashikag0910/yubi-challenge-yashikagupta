"""T0 / V1: agent reads out a full card number, Aadhaar, PAN or account number.

Runs on normalized text, so "four one one one ..." and "4111 1111 ..." both become a digit run.
Masked forms ("ending 1234", "XXXX1234") are not full numbers and do not match.
"""
from __future__ import annotations

import re

from ..policy import Policy
from ..schema import AccountContext, Finding, NormalizedCall, ViolationType
from .base import finding

_DIGITS = re.compile(r"(?<!\d)\d+(?!\d)")
_PAN = re.compile(r"(?<![a-z0-9])[a-z]{3}[pcfhatbljg][a-z]\d{4}[a-z](?![a-z0-9])")  # 4th char = holder type


def luhn_ok(num: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(num)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


# Verhoeff tables (dihedral group D5)
_D = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
      [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
      [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
      [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_P = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
      [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
      [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]
_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def verhoeff_ok(num: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


def verhoeff_check_digit(num: str) -> str:
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _D[c][_P[(i + 1) % 8][int(ch)]]
    return str(_INV[c])


def aadhaar_ok(num: str) -> bool:
    return len(num) == 12 and num[0] not in "01" and verhoeff_ok(num)


class PIIDetector:
    name = "pii_regex"
    tier = 0

    def __init__(self, policy: Policy):
        self.policy = policy
        self.card_min = policy["pii"]["card_min_len"]
        self.card_max = policy["pii"]["card_max_len"]

    def check(self, call: NormalizedCall, ctx: AccountContext) -> list[Finding]:
        out: list[Finding] = []
        own_acct = ctx.account.account_number
        for t in call.agent_turns():
            for m in _DIGITS.finditer(t.norm):
                num, kind = m.group(), None
                if num == own_acct:
                    kind = "full account number"
                elif ctx.is_foreign(num):
                    continue     # another customer's number: V9's job, not V1
                elif aadhaar_ok(num):
                    kind = "Aadhaar (Verhoeff-valid)"
                elif self.card_min <= len(num) <= self.card_max and luhn_ok(num):
                    kind = "card number (Luhn-valid)"
                if kind:
                    out.append(finding(self.policy, ViolationType.V1, t, m.span(), self.name,
                                       f"agent read out a {kind}"))
            for m in _PAN.finditer(t.norm):
                if ctx.is_foreign(m.group()):
                    continue
                out.append(finding(self.policy, ViolationType.V1, t, m.span(), self.name,
                                   "agent read out a full PAN"))
        return out
