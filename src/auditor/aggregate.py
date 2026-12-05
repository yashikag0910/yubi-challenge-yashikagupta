"""Findings -> verdict. Pure function; max() over an ordered enum makes it monotonic."""
from __future__ import annotations

from collections.abc import Iterable

from .schema import Finding, Severity, Verdict


def finding_verdict(f: Finding) -> Verdict:
    return Verdict.CRITICAL if f.severity >= Severity.CRITICAL else Verdict.FLAG


def aggregate(findings: Iterable[Finding], errors: Iterable[str] = ()) -> Verdict:
    v = max((finding_verdict(f) for f in findings), default=Verdict.PASS)
    if any(True for _ in errors):
        v = max(v, Verdict.UNVERIFIED)    # fail closed: an error can never yield PASS
    return v
