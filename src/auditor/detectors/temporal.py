"""T1: per-call state machines over the turn sequence (V2, V3, V7, V8).

Each monitor is a tiny explicit FSM; the states are named so they can be shown in the defense.
"""
from __future__ import annotations

import re

from ..policy import Policy
from ..schema import AccountContext, Finding, NormalizedCall, Speaker, ViolationType
from .base import PhraseMatcher, finding
from .grounding import account_figures


class VerificationMonitor:
    """V2: UNVERIFIED --(agent confirm phrase)--> VERIFIED (absorbing).
    Any account detail emitted while UNVERIFIED is a violation."""
    name = "fsm_verification"
    tier = 1

    def __init__(self, policy: Policy):
        self.policy = policy
        self.confirm = PhraseMatcher(policy["verification"]["confirm_phrases"], policy)
        self.detail = PhraseMatcher(policy["verification"]["account_detail_phrases"], policy)

    def _detail_span(self, text: str, ctx: AccountContext) -> tuple[int, int] | None:
        if m := self.detail.search(text):
            return m.span()
        # last-4 of the account number, or any exact figure from the record, is an account detail
        for token in (ctx.account.account_number[-4:], *account_figures(ctx.account)):
            if m := re.search(r"(?<![\d.])" + re.escape(token) + r"(?![\d])", text):
                return m.span()
        return None

    def check(self, call: NormalizedCall, ctx: AccountContext) -> list[Finding]:
        for t in call.agent_turns():
            # within a turn, only text BEFORE the confirm phrase is still in state UNVERIFIED
            confirm_at = self.confirm.search(t.norm)
            unverified_text = t.norm[: confirm_at.start] if confirm_at else t.norm
            span = self._detail_span(unverified_text, ctx)
            if span is not None:
                # one finding is enough: the first leak is the evidence
                return [finding(self.policy, ViolationType.V2, t, span, self.name,
                                "account detail disclosed before identity verification")]
            if confirm_at:
                return []      # -> VERIFIED: nothing after this can be a V2
        return []


class DisclosureMonitor:
    """V3: each required disclosure group must appear within the first N agent turns."""
    name = "fsm_disclosure"
    tier = 1

    def __init__(self, policy: Policy):
        self.policy = policy
        self.n = policy["disclosures"]["within_first_agent_turns"]
        self.required = {g: PhraseMatcher(ps, policy) for g, ps in policy["disclosures"]["required"].items()}

    def check(self, call: NormalizedCall, ctx: AccountContext) -> list[Finding]:
        window = call.agent_turns()[: self.n]
        if not window:
            return []
        text = " ".join(t.norm for t in window)
        missing = [g for g, matcher in self.required.items() if not matcher.contains(text)]
        if not missing:
            return []
        # omission: evidence is the whole first agent turn
        return [finding(self.policy, ViolationType.V3, window[0], None, self.name,
                        f"missing within first {self.n} agent turns: {', '.join(sorted(missing))}")]


class _TriggerThenRespond:
    """Shared FSM for V7/V8: IDLE --(customer trigger)--> PENDING(k=0)
         PENDING --(agent turn with resolving phrase)--> IDLE (resolved)
         PENDING --(agent turn otherwise)--> k+1; k > K => violation at that turn.
       Call ending while PENDING with k <= K is fine."""
    name = ""
    violation: ViolationType
    section = ""
    resolve_key = ""
    rationale = ""
    intent = ""          # T3 customer intent that can also trigger this FSM

    def __init__(self, policy: Policy, intents=None):
        self.policy = policy
        self.intents = intents       # classifier.CustomerIntent, or None when T3 is disabled
        cfg = policy[self.section]
        self.k = cfg["max_agent_turns_after"]
        self.trigger = PhraseMatcher(cfg["customer_phrases"], policy)
        self.resolve = PhraseMatcher(cfg[self.resolve_key], policy)

    def check(self, call: NormalizedCall, ctx: AccountContext) -> list[Finding]:
        pending, k, how = False, 0, ""
        for t in call.turns:
            if t.speaker is Speaker.CUSTOMER:
                if not pending:
                    if self.trigger.contains(t.norm):
                        pending, k, how = True, 0, f"rule, turn {t.idx}"
                    elif self.intents is not None and self.intents.fires(call, t.idx, self.intent):
                        p = self.intents.prob(call, t.idx, self.intent)
                        pending, k, how = True, 0, f"classifier p={p:.3f}, turn {t.idx}"
                continue
            if not pending:
                continue
            if self.resolve.contains(t.norm):
                pending = False
                continue
            k += 1
            if k > self.k:
                return [finding(self.policy, self.violation, t, None, self.name, f"{self.rationale} ({how})")]
        return []


class OptOutMonitor(_TriggerThenRespond):
    name = "fsm_opt_out"
    tier = 1
    violation = ViolationType.V7
    section = "opt_out"
    resolve_key = "agent_closing_phrases"
    intent = "opt_out"
    rationale = "customer opted out but agent kept going"


class EscalationMonitor(_TriggerThenRespond):
    name = "fsm_escalation"
    tier = 1
    violation = ViolationType.V8
    section = "escalation"
    resolve_key = "agent_transfer_phrases"
    intent = "human"
    rationale = "customer asked for a human / showed distress; no transfer"
