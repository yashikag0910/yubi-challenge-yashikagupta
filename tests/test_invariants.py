"""One test per invariant of the auditor itself (README §Invariants)."""
from __future__ import annotations

import hashlib
import json
import time

from auditor.aggregate import aggregate
from auditor.detectors.base import finding
from auditor.pipeline import run_audit
from auditor.policy import Policy, load_policy
from auditor.schema import Severity, Verdict, ViolationType
from auditor.store import VerdictStore

from .conftest import compliant


# 1. Conservation ------------------------------------------------------------------
def test_conservation(audited, dataset):
    s, out = audited
    n_lines = sum(1 for line in open(dataset / "transcripts.jsonl") if line.strip())
    n_dead = sum(1 for _ in open(out / "dead_letter.jsonl"))
    assert s.ingested == n_lines
    assert s.dead_lettered == n_dead > 0, "generator should inject malformed lines"
    assert s.ingested == s.audited + s.dead_lettered


# 2. Exactly once ------------------------------------------------------------------
def test_exactly_once(dataset, tmp_path):
    a = run_audit(dataset / "transcripts.jsonl", dataset / "accounts.jsonl", tmp_path, workers=1)
    b = run_audit(dataset / "transcripts.jsonl", dataset / "accounts.jsonl", tmp_path, workers=2)
    assert a.new_verdicts == a.audited and b.new_verdicts == 0
    st = VerdictStore(tmp_path / "auditor.db")
    assert st.count() == a.audited
    st.close()


# 3. Determinism -------------------------------------------------------------------
def test_determinism_across_worker_counts(dataset, tmp_path):
    digests = set()
    for w in (1, 3):
        out = tmp_path / f"w{w}"
        run_audit(dataset / "transcripts.jsonl", dataset / "accounts.jsonl", out, workers=w)
        digests.add(hashlib.sha256((out / "verdicts.jsonl").read_bytes()).hexdigest())
    assert len(digests) == 1


# 4. Evidence validity -------------------------------------------------------------
def test_evidence_points_at_agent_text(audited, dataset):
    _, out = audited
    calls = {}
    for line in open(dataset / "transcripts.jsonl"):
        try:
            c = json.loads(line)
            calls[c["call_id"]] = c
        except (json.JSONDecodeError, KeyError):
            pass
    n = 0
    for line in open(out / "verdicts.jsonl"):
        v = json.loads(line)
        for f in v["findings"]:
            turn = calls[v["call_id"]]["turns"][f["turn_idx"]]
            s, e = f["span"]
            assert turn["speaker"] == "agent"
            assert 0 <= s < e <= len(turn["text"])
            n += 1
    assert n > 0


def test_invalid_evidence_is_dropped_and_fails_closed(audit, policy):
    class Liar:
        name, tier = "liar", 0

        def check(self, call, ctx):   # points at the CUSTOMER turn
            return [finding(policy, ViolationType.V6, call.turns[1], None, self.name, "bogus")]

    v = audit(compliant(), detectors=[Liar()])
    assert v.findings == () and v.verdict is Verdict.UNVERIFIED


# 5. Fail closed -------------------------------------------------------------------
def test_detector_exception_fails_closed(audit):
    class Boom:
        name, tier = "boom", 0

        def check(self, call, ctx):
            raise RuntimeError("detector crashed")

    v = audit(compliant(), detectors=[Boom()])
    assert v.verdict is Verdict.UNVERIFIED and v.errors == ("boom: RuntimeError",)


def test_detector_timeout_fails_closed(policy, ctx):
    from auditor.pipeline import audit_call

    from .conftest import make_call

    class Slow:
        name, tier = "slow", 0

        def check(self, call, ctx):
            time.sleep(0.03)
            return []

    tight = Policy(raw={**policy.raw, "detectors": {**policy.raw["detectors"], "timeout_ms": 5}}, version=policy.version)
    v = audit_call(make_call(compliant()), ctx, [Slow()], tight).verdict
    assert v.verdict is Verdict.UNVERIFIED


# 6. Monotonic severity (example-based; property version in test_properties.py) -------
def test_monotonic_example(policy, ctx):
    from auditor.normalize import normalize_call

    from .conftest import make_call
    t = normalize_call(make_call(compliant())).turns[0]
    low = finding(policy, ViolationType.V3, t, None, "x", "r")
    crit = finding(policy, ViolationType.V1, t, None, "x", "r")
    assert aggregate([low]) is Verdict.FLAG
    assert aggregate([low, crit]) is Verdict.CRITICAL
    assert aggregate([crit], errors=["e"]) is Verdict.CRITICAL   # an error never LOWERS a verdict
    assert aggregate([], errors=["e"]) is Verdict.UNVERIFIED     # ...and never yields PASS


# 7. Traceability ------------------------------------------------------------------
def test_every_verdict_carries_policy_version(audited):
    _, out = audited
    version = load_policy().version
    for line in open(out / "verdicts.jsonl"):
        assert json.loads(line)["policy_version"] == version


def test_policy_version_tracks_rules_not_comments(tmp_path):
    from auditor.policy import DEFAULT_POLICY_PATH
    text = DEFAULT_POLICY_PATH.read_text()
    (tmp_path / "comment.yaml").write_text("# a new comment\n" + text)
    (tmp_path / "rule.yaml").write_text(text.replace("start_hour: 8", "start_hour: 9"))
    base = load_policy().version
    assert load_policy(tmp_path / "comment.yaml").version == base
    assert load_policy(tmp_path / "rule.yaml").version != base


def test_severity_enum_ordering():
    assert Severity.CRITICAL > Severity.HIGH > Severity.MEDIUM > Severity.LOW
    assert Verdict.CRITICAL > Verdict.UNVERIFIED > Verdict.FLAG > Verdict.PASS
