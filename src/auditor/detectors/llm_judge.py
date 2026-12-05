"""T4: optional LLM judge for the uncertain band only. OFF by default.

The default `docker run` has no network and no keys, so this must never be required.
Enabling it without a key is a configuration error (raised at construction, not mid-run).
Tests inject a fake `client` callable.
"""
from __future__ import annotations

import os
from collections.abc import Callable

from ..policy import Policy
from ..schema import AccountContext, Finding, NormalizedCall


class LLMJudge:
    name = "llm_judge"
    tier = 4

    def __init__(self, policy: Policy, client: Callable[[str], str] | None = None):
        self.policy = policy
        if client is None and not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("llm_judge enabled but no client / ANTHROPIC_API_KEY")
        self.client = client

    def check(self, call: NormalizedCall, ctx: AccountContext) -> list[Finding]:
        # TODO: only called for calls whose T0-T3 confidence is in the uncertain band.
        return []
