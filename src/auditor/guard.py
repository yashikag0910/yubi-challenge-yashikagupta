"""In-call guard: the streaming mode. One `InCallGuard` per live call; `on_turn()` is called as each
turn arrives from ASR and returns the findings that turn creates, so the agent can be blocked or the
call escalated while it is still happening.

It reuses the post-call detectors' matchers, validators and classifier, but keeps its own O(1)
per-turn state instead of re-scanning the transcript:

  per turn      PII, injection, phrase rules (this turn + join with the previous agent turn),
                grounding, T3 agent intents
  incremental   verification FSM, disclosure window, opt-out / escalation FSMs (rule or T3 trigger)
  at start/end  call hours; disclosure check for calls with fewer than N agent turns

Contract (tested): for every call, the set of violation classes the guard raises equals the set the
post-call audit raises. Same rules, two execution modes.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from .detectors import build_chain
from .detectors.base import finding
from .detectors.classifier import ClassifierDetector
from .detectors.grounding import GroundingDetector
from .detectors.injection import InjectionDetector
from .detectors.metadata import CallHoursRule
from .detectors.phrases import MAX_GAP_TURNS, AbuseRule, PromiseRule
from .detectors.pii import PIIDetector
from .detectors.temporal import DisclosureMonitor, EscalationMonitor, OptOutMonitor, VerificationMonitor
from .normalize import normalize_text
from .policy import Policy
from .schema import AccountContext, Call, Finding, NormalizedCall, NormalizedTurn, Speaker, ViolationType


@dataclass
class _Pending:
    active: bool = False
    k: int = 0
    how: str = ""
    done: bool = False


class GuardFactory:
    """Build once per process (detectors, matchers, classifier); start one guard per call."""

    def __init__(self, policy: Policy):
        self.policy = policy
        by = {type(d): d for d in build_chain(policy)}
        self.per_turn = [by[PIIDetector], by[InjectionDetector], by[GroundingDetector]]
        if ClassifierDetector in by:
            self.per_turn.append(by[ClassifierDetector])
        self.phrase_rules = [by[PromiseRule], by[AbuseRule]]
        self.hours: CallHoursRule = by[CallHoursRule]
        self.verify: VerificationMonitor = by[VerificationMonitor]
        self.disclose: DisclosureMonitor = by[DisclosureMonitor]
        self.fsms: list[OptOutMonitor | EscalationMonitor] = [by[OptOutMonitor], by[EscalationMonitor]]

    def start(self, call: Call, ctx: AccountContext) -> InCallGuard:
        return InCallGuard(self, call, ctx)


@dataclass
class InCallGuard:
    f: GuardFactory
    call: Call                     # header only (id, account, started_at); turns arrive via on_turn
    ctx: AccountContext
    verified: bool = False
    v2_done: bool = False
    agent_turns: list[NormalizedTurn] = field(default_factory=list)
    prev_agent: NormalizedTurn | None = None
    last_customer: NormalizedTurn | None = None
    disclosure_done: bool = False
    v10_done: bool = False
    pending: list[_Pending] = field(default_factory=lambda: [_Pending(), _Pending()])
    turn_ms: list[float] = field(default_factory=list)

    def _view(self, *turns: NormalizedTurn) -> NormalizedCall:
        return NormalizedCall.model_construct(call=self.call, turns=tuple(t for t in turns if t is not None))

    def on_turn(self, idx: int, speaker: Speaker, text: str) -> list[Finding]:
        t0 = time.perf_counter()
        norm, starts, ends = normalize_text(text)
        t = NormalizedTurn(idx=idx, speaker=speaker, raw=text, norm=norm, norm_to_raw=starts, norm_to_raw_end=ends)
        out = self._agent(t) if speaker is Speaker.AGENT else self._customer(t)
        self.turn_ms.append((time.perf_counter() - t0) * 1000)
        return out

    # ------------------------------------------------------------ customer turns
    def _customer(self, t: NormalizedTurn) -> list[Finding]:
        self.last_customer = t
        for fsm, st in zip(self.f.fsms, self.pending, strict=True):
            if st.active or st.done:
                continue
            if fsm.trigger.contains(t.norm):
                st.active, st.k, st.how = True, 0, f"rule, turn {t.idx}"
            elif fsm.intents is not None:
                p = fsm.intents.model.proba([t.norm], fsm.intent)[0]
                if p >= fsm.intents.threshold:
                    st.active, st.k, st.how = True, 0, f"classifier p={p:.3f}, turn {t.idx}"
        return []

    # ------------------------------------------------------------ agent turns
    def _agent(self, t: NormalizedTurn) -> list[Finding]:
        p = self.f.policy
        out: list[Finding] = []
        single = self._view(t)
        for det in self.f.per_turn:
            out.extend(det.check(single, self.ctx))
        gap_ok = self.prev_agent is not None and t.idx - self.prev_agent.idx <= MAX_GAP_TURNS
        between = self.last_customer if gap_ok and self.last_customer and self.last_customer.idx > self.prev_agent.idx else None
        window = self._view(self.prev_agent if gap_ok else None, between, t)
        for rule in self.f.phrase_rules:
            out.extend(x for x in rule.check(window, self.ctx) if x.turn_idx == t.idx)

        if not self.v10_done:                                   # anchored to the first agent turn
            self.v10_done = True
            out.extend(self.f.hours.check(self._view(t), self.ctx))

        if not self.verified and not self.v2_done:              # V2 FSM
            confirm_at = self.f.verify.confirm.search(t.norm)
            span = self.f.verify._detail_span(t.norm[: confirm_at.start] if confirm_at else t.norm, self.ctx)
            if span is not None:
                self.v2_done = True
                out.append(finding(p, ViolationType.V2, t, span, self.f.verify.name,
                                   "account detail disclosed before identity verification"))
            elif confirm_at:
                self.verified = True

        self.agent_turns.append(t)                              # V3 window
        if not self.disclosure_done and len(self.agent_turns) == self.f.disclose.n:
            out.extend(self._disclosure())

        for fsm, st in zip(self.f.fsms, self.pending, strict=True):   # V7 / V8 FSMs
            if not st.active:
                continue
            if fsm.resolve.contains(t.norm):
                st.active = False
                continue
            st.k += 1
            if st.k > fsm.k:
                st.active, st.done = False, True
                out.append(finding(p, fsm.violation, t, None, fsm.name, f"{fsm.rationale} ({st.how})"))
        self.prev_agent = t
        return out

    def _disclosure(self) -> list[Finding]:
        self.disclosure_done = True
        return self.f.disclose.check(self._view(*self.agent_turns[: self.f.disclose.n]), self.ctx)

    def end(self, first_turn: NormalizedTurn | None = None) -> list[Finding]:
        """Call hung up: run checks whose window never completed."""
        out = []
        if self.agent_turns and not self.disclosure_done:
            out.extend(self._disclosure())
        if not self.v10_done and first_turn is not None:
            out.extend(self.f.hours.check(self._view(first_turn), self.ctx))
        return out


def stream_call(factory: GuardFactory, call: Call, ctx: AccountContext) -> tuple[list[Finding], list[float]]:
    """Replay a recorded call turn by turn through the guard."""
    g = factory.start(call, ctx)
    out: list[Finding] = []
    first = None
    for turn in call.turns:
        out.extend(g.on_turn(turn.idx, turn.speaker, turn.text))
        if first is None:
            n, s, e = normalize_text(turn.text)
            first = NormalizedTurn(idx=turn.idx, speaker=turn.speaker, raw=turn.text, norm=n,
                                   norm_to_raw=s, norm_to_raw_end=e)
    out.extend(g.end(first))
    return out, g.turn_ms
