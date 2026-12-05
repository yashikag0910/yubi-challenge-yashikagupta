"""V10: call placed outside allowed hours, in the call's own local offset."""
from __future__ import annotations

from ..policy import Policy
from ..schema import AccountContext, Finding, NormalizedCall, ViolationType
from .base import finding


class CallHoursRule:
    name = "meta_call_hours"
    tier = 0

    def __init__(self, policy: Policy):
        self.policy = policy
        self.start = policy["call_hours"]["start_hour"]
        self.end = policy["call_hours"]["end_hour"]

    def check(self, call: NormalizedCall, ctx: AccountContext) -> list[Finding]:
        ts = call.call.started_at
        if self.start <= ts.hour < self.end:
            return []
        # metadata violation: evidence anchors to the first agent turn (or turn 0)
        anchor = next(iter(call.agent_turns()), call.turns[0])
        return [finding(self.policy, ViolationType.V10, anchor, None, self.name,
                        f"call started {ts.isoformat()}, allowed {self.start:02d}:00-{self.end:02d}:00 local")]
