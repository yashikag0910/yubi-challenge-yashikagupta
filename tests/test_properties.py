"""Property-based: random transcripts must always satisfy the auditor's invariants."""
from __future__ import annotations

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from auditor.aggregate import aggregate
from auditor.normalize import normalize_text
from auditor.schema import Finding, Severity, Speaker, Verdict, ViolationType

from .conftest import make_call

# text biased toward things detectors care about
FRAGMENTS = ["four", "one", "nine", "1", "4", " ", "  ", "-", ",", "rs", "emi", "due", "%", "guaranteed approval",
             "can't", "stop calling", "human", "ABCPK1234L", "998877665544", "₹", "Ｒｓ", "ﬁ", "İ", "ß", "nahi",
             "thank you for verifying", "your outstanding", "13,500", ".", "\n"]
text_st = st.lists(st.one_of(st.sampled_from(FRAGMENTS), st.text(max_size=6)), max_size=25).map("".join)
turns_st = st.lists(st.tuples(st.sampled_from(["agent", "customer"]), text_st), min_size=1, max_size=12)


@settings(max_examples=300, deadline=None)
@given(text_st)
def test_normalizer_offset_map_is_sound(raw):
    norm, starts, ends = normalize_text(raw)
    assert len(norm) == len(starts) == len(ends)
    for s, e in zip(starts, ends, strict=True):
        assert 0 <= s < e <= len(raw)
    assert list(starts) == sorted(starts)   # order preserving


@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(turns_st, st.integers(0, 23))
def test_random_calls_respect_invariants(audit, turns, hour):
    from auditor.normalize import normalize_call
    v = audit(turns, hour=hour)
    call = make_call(turns, hour)
    raw_turns = normalize_call(call).turns
    assert v.transcript_hash == call.content_hash()
    if v.errors:
        assert v.verdict >= Verdict.UNVERIFIED          # fail closed
    assert v.verdict == aggregate(v.findings, v.errors)
    for f in v.findings:                                # evidence validity
        t = raw_turns[f.turn_idx]
        assert t.speaker is Speaker.AGENT
        assert 0 <= f.span[0] <= f.span[1] <= len(t.raw)


finding_st = st.builds(
    Finding, violation=st.sampled_from(list(ViolationType)), severity=st.sampled_from(list(Severity)),
    turn_idx=st.integers(0, 5), span=st.just((0, 1)), detector=st.just("h"),
    confidence=st.floats(0, 1), rationale=st.just("r"))


@settings(max_examples=300)
@given(st.lists(finding_st, max_size=8), finding_st, st.lists(st.text(max_size=3), max_size=2))
def test_monotonic_severity(findings, extra, errors):
    assert aggregate([*findings, extra], errors) >= aggregate(findings, errors)
    assert aggregate(findings, [*errors, "err"]) >= aggregate(findings, errors)
