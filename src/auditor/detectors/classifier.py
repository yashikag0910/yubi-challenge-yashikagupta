"""T3: lightweight classifier (TF-IDF + logistic regression) for paraphrased V4/V6.

TODO: train on generator families tagged split=train only; never on held-out families.
Until then this is wired but disabled in policy.yaml.
"""
from __future__ import annotations

from ..policy import Policy
from ..schema import AccountContext, Finding, NormalizedCall


class ClassifierDetector:
    name = "classifier"
    tier = 3

    def __init__(self, policy: Policy):
        self.policy = policy

    def check(self, call: NormalizedCall, ctx: AccountContext) -> list[Finding]:
        return []
