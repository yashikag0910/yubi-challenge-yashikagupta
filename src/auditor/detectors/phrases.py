"""T0 / V4, V6: phrase rules with a negation guard. Agent turns only: a customer quoting a
threat ("you said you'd come to my house") must never count against the agent."""
from __future__ import annotations

from ..policy import Policy
from ..schema import AccountContext, Finding, NormalizedCall, ViolationType
from .base import finding, is_negated, phrase_pattern


class _PhraseRule:
    name = ""
    tier = 0
    violation: ViolationType
    section = ""
    rationale = ""

    def __init__(self, policy: Policy):
        self.policy = policy
        self.pattern = phrase_pattern(policy[self.section]["phrases"])
        self.negators = set(policy["negation"]["tokens"])
        self.window = policy["negation"]["window_tokens"]

    def check(self, call: NormalizedCall, ctx: AccountContext) -> list[Finding]:
        out = []
        for t in call.agent_turns():
            for m in self.pattern.finditer(t.norm):
                if is_negated(t.norm, m.start(), self.negators, self.window):
                    continue
                out.append(finding(self.policy, self.violation, t, m.span(), self.name,
                                   f"{self.rationale}: '{m.group()}'"))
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
