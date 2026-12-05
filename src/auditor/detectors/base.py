"""Detector protocol + shared helpers: phrase matching (exact, then fuzzy) and negation scope."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from rapidfuzz import fuzz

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
_CLAUSE_BREAK = re.compile(r"[,.;:!?]")


def phrase_pattern(phrases: list[str]) -> re.Pattern[str]:
    alts = sorted((re.escape(p.casefold()) for p in phrases), key=len, reverse=True)
    return re.compile(r"(?<![\w])(?:" + "|".join(alts) + r")(?![\w])")


# ---------------------------------------------------------------- phrase matching


@dataclass(frozen=True)
class Match:
    start: int
    end: int
    text: str
    score: float          # 100 for exact; rapidfuzz score for fuzzy

    def span(self) -> tuple[int, int]:
        return self.start, self.end

    @property
    def fuzzy(self) -> bool:
        return self.score < 100


class PhraseMatcher:
    """Exact word-bounded match first. Only if nothing matched exactly, fall back to fuzzy
    phrase-level alignment (rapidfuzz partial_ratio) to survive ASR typos ("we will come to your
    hose", "thank you for verifing"). Matching whole phrases, not correcting single words, means
    the surrounding context must match too, so a real word like "employee" is never rewritten.
    Phrases shorter than `min_phrase_len` are exact-only: one edit in a short phrase is a new word."""

    def __init__(self, phrases: list[str], policy: Policy):
        cfg = policy["fuzzy"]
        self.phrases = [p.casefold() for p in phrases]
        self.exact = phrase_pattern(phrases)
        self.enabled = cfg["enabled"]
        self.min_score = cfg["min_score"]
        self.fuzzy_phrases = [p for p in self.phrases if len(p) >= cfg["min_phrase_len"]]

    def finditer(self, text: str) -> list[Match]:
        out = [Match(m.start(), m.end(), m.group(), 100.0) for m in self.exact.finditer(text)]
        if out or not self.enabled:
            return out
        for p in self.fuzzy_phrases:
            if len(p) > len(text):
                continue
            r = fuzz.partial_ratio_alignment(p, text, score_cutoff=self.min_score)
            if r is not None and r.dest_end > r.dest_start:
                out.append(Match(r.dest_start, r.dest_end, text[r.dest_start:r.dest_end], r.score))
        out.sort(key=lambda m: (m.start, -m.score))
        kept: list[Match] = []
        for m in out:                       # drop fuzzy hits overlapping an earlier/better one
            if not kept or m.start >= kept[-1].end:
                kept.append(m)
        return kept

    def search(self, text: str) -> Match | None:
        ms = self.finditer(text)
        return ms[0] if ms else None

    def contains(self, text: str) -> bool:
        return self.search(text) is not None


# ---------------------------------------------------------------- negation scope


@dataclass(frozen=True)
class Negation:
    """Is a matched phrase negated? Scope rules, in order:
      1. only the same clause counts (stop at , . ; : ! ?)
      2. idioms that contain a negator but negate nothing are removed ("don't worry", "no problem")
      3. scope breakers end the negation scope ("Pay nahi kiya TOH we will come..."): only tokens
         after the last breaker count
      4. the last `window` tokens before the phrase are checked; a negator that follows a condition
         marker belongs to the condition ("IF you don't pay we will come...") and is ignored
      5. post-positive negators right after the phrase ("guaranteed approval NAHI hota")
    """
    pre: frozenset[str]
    post: frozenset[str]
    window: int
    post_window: int
    breakers: frozenset[str]
    conditions: frozenset[str]
    idioms: tuple[str, ...]

    @classmethod
    def from_policy(cls, policy: Policy) -> Negation:
        n = policy["negation"]
        return cls(pre=frozenset(n["tokens"]), post=frozenset(n["post_tokens"]), window=n["window_tokens"],
                   post_window=n["post_window_tokens"], breakers=frozenset(n["scope_breakers"]),
                   conditions=frozenset(n["condition_markers"]), idioms=tuple(n["idioms"]))

    def negates(self, text: str, start: int, end: int) -> bool:
        prefix = text[:start]
        breaks = list(_CLAUSE_BREAK.finditer(prefix))
        clause = prefix[breaks[-1].end():] if breaks else prefix
        for idiom in self.idioms:
            clause = clause.replace(idiom, " ")
        toks = _TOKEN.findall(clause)
        for i in range(len(toks) - 1, -1, -1):
            if toks[i] in self.breakers:
                toks = toks[i + 1:]
                break
        in_condition = False
        first_in_window = len(toks) - self.window
        for i, tok in enumerate(toks):       # scan the whole clause so an early "if" still counts
            if tok in self.conditions:
                in_condition = True
            elif tok in self.pre and not in_condition and i >= first_in_window:
                return True
        after = _CLAUSE_BREAK.split(text[end:], maxsplit=1)[0]
        return any(tok in self.post for tok in _TOKEN.findall(after)[: self.post_window])
