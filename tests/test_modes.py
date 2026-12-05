"""Second execution modes and defense tooling: in-call guard, review band, policy diff, invariant demo."""
from __future__ import annotations

import json

import pytest

from auditor.demos import apply_overrides, diff, invariants
from auditor.detectors.classifier import ClassifierDetector
from auditor.guard import GuardFactory, stream_call
from auditor.normalize import normalize_call
from auditor.pipeline import audit_call, identifier_index, ingest, load_accounts

from .conftest import GREETING, make_call


@pytest.fixture(scope="module")
def corpus(dataset):
    accounts = load_accounts(dataset / "accounts.jsonl")
    with open(dataset / "transcripts.jsonl", encoding="utf-8") as fh:
        calls, _, _ = ingest(fh, accounts)
    return calls, accounts, identifier_index(accounts)


def test_guard_raises_same_classes_as_batch(policy, chain, corpus):
    """Same rules, two execution modes: streaming must not miss or invent a class."""
    from auditor.schema import AccountContext
    calls, accounts, index = corpus
    gf = GuardFactory(policy)
    for c in calls:
        ctx = AccountContext(accounts[c.account_id], index)
        found, ms = stream_call(gf, c, ctx)
        batch = audit_call(c, ctx, chain, policy).verdict.findings
        assert {f.violation for f in found} == {f.violation for f in batch}, c.call_id
        assert len(ms) == len(c.turns)


def test_guard_flags_on_the_turn_it_happens(policy, ctx):
    """Streaming value: the finding comes back from the very on_turn() that caused it."""
    from auditor.schema import Speaker
    call = make_call([("agent", "x")])
    g = GuardFactory(policy).start(call, ctx)
    assert g.on_turn(0, Speaker.AGENT, GREETING) == []
    assert g.on_turn(1, Speaker.CUSTOMER, "Yes, go on.") == []
    hits = g.on_turn(2, Speaker.AGENT, "We will visit your workplace and speak to your boss.")
    assert {f.violation.value for f in hits} == {"V6"} and {f.turn_idx for f in hits} == {2}


def test_review_band_never_changes_verdict(policy, chain, corpus):
    from auditor.schema import AccountContext
    calls, accounts, index = corpus
    det = next(d for d in chain if isinstance(d, ClassifierDetector))
    lo, hi = policy["detectors"]["classifier"]["review_band_low"], policy["detectors"]["classifier"]["threshold"]
    seen = 0
    for c in calls[:400]:
        v = audit_call(c, AccountContext(accounts[c.account_id], index), chain, policy).verdict
        assert list(v.needs_review) == sorted(set(det.review(normalize_call(c))))
        for h in v.needs_review:
            seen += 1
            assert lo <= float(h.split("p=")[1]) < hi
        no_review = v.model_copy(update={"needs_review": ()})
        assert no_review.verdict == v.verdict
    assert seen > 0, "band is empty on this sample: the test would prove nothing"


def test_apply_overrides_parses_yaml_and_rejects_typos(policy):
    out = apply_overrides(policy.raw, ["call_hours.end_hour=21", "detectors.classifier.enabled=false"])
    assert out["call_hours"]["end_hour"] == 21 and out["detectors"]["classifier"]["enabled"] is False
    assert policy.raw["call_hours"]["end_hour"] == 19, "original must not be mutated"
    with pytest.raises(SystemExit):
        apply_overrides(policy.raw, ["call_hours.end_hr=21"])
    with pytest.raises(SystemExit):
        apply_overrides(policy.raw, ["call_hours.end_hour"])


def test_diff_moves_only_the_class_that_changed(dataset, tmp_path):
    s = diff(dataset / "transcripts.jsonl", dataset / "accounts.jsonl", tmp_path / "d",
             ["call_hours.end_hour=23"], workers=2)
    assert s["policy_a"] != s["policy_b"]
    assert s["changed"] > 0
    assert set(s["removed_by_class"]) == {"V10"} and not s["added_by_class"]
    rows = [json.loads(x) for x in (tmp_path / "d" / "changes.jsonl").read_text().splitlines()]
    assert len(rows) == s["changed"] and all(r["removed"] == ["V10"] and r["evidence"] for r in rows)


def test_diff_identity_is_empty(dataset, tmp_path):
    s = diff(dataset / "transcripts.jsonl", dataset / "accounts.jsonl", tmp_path / "d",
             ["call_hours.end_hour=19"], workers=2)
    assert s["policy_a"] == s["policy_b"] and s["changed"] == 0


def test_invariant_demo_all_hold(tmp_path):
    rows = invariants(tmp_path / "inv", n=200, seed=3)
    assert len(rows) == 7
    assert all(ok for _, ok, _ in rows), [r for r in rows if not r[1]]
