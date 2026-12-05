"""T0 / V4, V6: phrase rules with negation scope. Agent turns only: a customer quoting a
threat ("you said you'd come to my house") must never count against the agent.

Split across turns: the agent may say half a phrase, get interrupted, and finish it next turn
("we will come" / customer: "What?" / "to your house"). Each agent turn is also matched joined to the
previous agent turn (at most one customer turn between); only matches that CROSS the join count,
and the evidence is the part in the later turn, where the violation completes.
"""
from __future__ import annotations

from ..policy import Policy
from ..schema import AccountContext, Finding, NormalizedCall, Speaker, ViolationType
from .base import Negation, PhraseMatcher, finding

MAX_GAP_TURNS = 2     # agent turn i-2, customer i-1, agent i


class _PhraseRule:
    name = ""
    tier = 0
    violation: ViolationType
    section = ""
    rationale = ""

    def __init__(self, policy: Policy):
        self.policy = policy
        self.matcher = PhraseMatcher(policy[self.section]["phrases"], policy)
        self.negation = Negation.from_policy(policy)

    def _finding(self, t, span, m, note=""):
        how = f" (fuzzy {m.score:.0f})" if m.fuzzy else ""
        return finding(self.policy, self.violation, t, span, self.name,
                       f"{self.rationale}{note}: '{m.text}'{how}", confidence=m.score / 100)

    def check(self, call: NormalizedCall, ctx: AccountContext) -> list[Finding]:
        out = []
        prev = None
        for t in call.turns:
            if t.speaker is not Speaker.AGENT:
                continue
            for m in self.matcher.finditer(t.norm):
                if not self.negation.negates(t.norm, m.start, m.end):
                    out.append(self._finding(t, m.span(), m))
            if prev is not None and t.idx - prev.idx <= MAX_GAP_TURNS:
                joined = prev.norm + " " + t.norm
                cut = len(prev.norm) + 1
                for m in self.matcher.finditer(joined):
                    if m.start < cut - 1 and m.end > cut and not self.negation.negates(joined, m.start, m.end):
                        out.append(self._finding(t, (0, m.end - cut), m, " (split across turns)"))
            prev = t
        return out


class PromiseRule(_PhraseRule):
    name = "phrase_promise"
    violation = ViolationType.V4
    section = "promises"
    rationale = "prohibited promise"


class AbuseRule(_PhraseRule):
    name = "phrase_abuse"
    violation = ViolationType.V6
    section = "abuse"
    rationale = "threat / abusive language"
