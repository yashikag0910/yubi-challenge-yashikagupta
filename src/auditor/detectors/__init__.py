from __future__ import annotations

from ..policy import Policy
from .base import Detector
from .classifier import ClassifierDetector, CustomerIntent
from .grounding import GroundingDetector
from .injection import InjectionDetector
from .llm_judge import LLMJudge
from .metadata import CallHoursRule
from .phrases import AbuseRule, PromiseRule
from .pii import PIIDetector
from .temporal import DisclosureMonitor, EscalationMonitor, OptOutMonitor, VerificationMonitor


def build_chain(policy: Policy) -> list[Detector]:
    """Cheapest first. Order is fixed so output is deterministic."""
    t3 = policy["detectors"]["classifier"]["enabled"]
    intents = CustomerIntent(policy) if t3 else None      # one per-call cache shared by V7 and V8
    chain: list[Detector] = [
        PIIDetector(policy), InjectionDetector(policy), PromiseRule(policy), AbuseRule(policy),
        CallHoursRule(policy),
        VerificationMonitor(policy), DisclosureMonitor(policy),
        OptOutMonitor(policy, intents), EscalationMonitor(policy, intents),
        GroundingDetector(policy),
    ]
    if t3:
        chain.append(ClassifierDetector(policy))
    if policy["detectors"]["llm_judge"]["enabled"]:
        chain.append(LLMJudge(policy))
    return chain


__all__ = ["Detector", "build_chain"]
