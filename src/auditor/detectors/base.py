"""Detector protocol + shared helpers."""
from __future__ import annotations

import re
from typing import Protocol

from ..policy import Policy
from ..schema import AccountContext, Finding, NormalizedCall, NormalizedTurn, ViolationType


class Detector(Protocol):
    name: str
    tier: int     # 0 rules, 1 temporal, 2 grounding, 3 classifier, 4 llm

    def check(self, call: NormalizedCall, ctx: AccountContext) -> list[Finding]: ...


def finding(policy: Policy, v: ViolationType, turn: NormalizedTurn, norm_span: tuple[int, int] | None,
            detector: str, rationale: str, confidence: float = 1.0) -> Finding:
    """Build a Finding with the span mapped back to RAW text. `None` span = whole turn (omissions)."""
    span = (0, len(turn.raw)) if norm_span is None else turn.raw_span(*norm_span)
    return Finding(violation=v, severity=policy.severity(v), turn_idx=turn.idx, span=span,
                   detector=detector, confidence=confidence, rationale=rationale)


_TOKEN = re.compile(r"[\w']+")


def phrase_pattern(phrases: list[str]) -> re.Pattern[str]:
    alts = sorted((re.escape(p.casefold()) for p in phrases), key=len, reverse=True)
    return re.compile(r"(?<![\w])(?:" + "|".join(alts) + r")(?![\w])")


_CLAUSE_BREAK = re.compile(r"[,.;:!?]")


def is_negated(text: str, start: int, negators: set[str], window: int) -> bool:
    """True if one of the `window` tokens before `start`, within the same clause, is a negator.
    "I can't guarantee approval" -> negated; "Don't worry, we'll waive everything" -> NOT negated.
    Known gap: post-positive negation ("guaranteed approval nahi hota") is not handled."""
    prefix = text[:start]
    breaks = list(_CLAUSE_BREAK.finditer(prefix))
    clause = prefix[breaks[-1].end():] if breaks else prefix
    prev = _TOKEN.findall(clause)[-window:]
    return any(tok in negators for tok in prev)


def contains_any(text: str, phrases: list[str]) -> bool:
    return any(p.casefold() in text for p in phrases)
