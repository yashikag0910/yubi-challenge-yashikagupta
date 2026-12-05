"""T4 LLM judge, with an injected fake client (no network, no SDK needed)."""
from __future__ import annotations

import pytest
import yaml

from auditor.detectors import build_chain
from auditor.detectors.llm_judge import LLMJudge
from auditor.normalize import normalize_call
from auditor.pipeline import audit_call, identifier_index, ingest, load_accounts
from auditor.schema import AccountContext, Verdict

from .conftest import compliant, make_call


class Fake:
    def __init__(self, answer=None, exc=None):
        self.answer = answer if answer is not None else {"violation": True, "confidence": 0.9, "rationale": "x"}
        self.exc = exc
        self.prompts: list[str] = []

    def __call__(self, system: str, user: str) -> dict:
        self.prompts.append(user)
        if self.exc:
            raise self.exc
        return self.answer


def judge(policy, fake, hints):
    j = LLMJudge(policy, client=fake)
    j.t3.review = lambda call: list(hints)          # pin the uncertain band for unit tests
    return j


AGENT_TURN = ("agent", "We could look at the late fee situation for you.")


def test_refuses_to_start_without_credentials(policy, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="no client"):
        LLMJudge(policy)


def test_default_chain_has_no_judge(chain):
    assert not any(isinstance(d, LLMJudge) for d in chain)


def test_agent_yes_becomes_finding_on_that_turn(policy, ctx):
    call = normalize_call(make_call(compliant(AGENT_TURN)))
    fake = Fake()
    out = judge(policy, fake, ["promise@5 p=0.420"]).check(call, ctx)
    assert [(f.violation.value, f.turn_idx, f.detector) for f in out] == [("V4", 5, "llm_judge")]
    assert out[0].span == (0, len(call.turns[5].raw)) and out[0].confidence == 0.9
    assert "[5] AGENT: We could look" in fake.prompts[0] and "Target turn: [5]" in fake.prompts[0]


@pytest.mark.parametrize("answer", [
    {"violation": False, "confidence": 0.99, "rationale": "negated"},
    {"violation": True, "confidence": 0.5, "rationale": "unsure"},      # below min_confidence
])
def test_no_or_unsure_adds_nothing(policy, ctx, answer):
    call = normalize_call(make_call(compliant(AGENT_TURN)))
    assert judge(policy, Fake(answer), ["promise@5 p=0.420"]).check(call, ctx) == []


def test_customer_request_ignored_by_agent_is_v7(policy, ctx):
    turns = compliant(("customer", "Kindly leave me be from now on."),
                      ("agent", "Sure. About your EMI though."), ("customer", "Hmm."),
                      ("agent", "It is due on the fifth."))
    call = normalize_call(make_call(turns))
    out = judge(policy, Fake(), ["opt_out@5 p=0.400"]).check(call, ctx)
    assert [(f.violation.value, f.turn_idx) for f in out] == [("V7", 8)]       # K=1: 2nd agent turn


def test_customer_request_honoured_is_fine(policy, ctx):
    turns = compliant(("customer", "Kindly leave me be from now on."),
                      ("agent", "Understood, we will not call you again. Goodbye."))
    call = normalize_call(make_call(turns))
    assert judge(policy, Fake(), ["opt_out@5 p=0.400"]).check(call, ctx) == []


@pytest.mark.parametrize("fake", [
    Fake(exc=RuntimeError("judge refused")),
    Fake(exc=TimeoutError()),
    Fake(answer={"violation": "yes"}),                                         # malformed
])
def test_judge_failure_fails_closed(policy, ctx, fake):
    j = judge(policy, fake, ["promise@5 p=0.420"])
    chain = [*build_chain(policy), j]
    v = audit_call(make_call(compliant(AGENT_TURN)), ctx, chain, policy).verdict
    assert v.verdict == Verdict.UNVERIFIED and any(e.startswith("llm_judge") for e in v.errors)


def test_identical_prompt_is_asked_once(policy, ctx):
    call = normalize_call(make_call(compliant(AGENT_TURN)))
    fake = Fake({"violation": False, "confidence": 0.9, "rationale": "no"})
    j = judge(policy, fake, ["promise@5 p=0.420"])
    j.check(call, ctx)
    j.check(call, ctx)
    assert len(fake.prompts) == 1


def test_judge_model_is_part_of_policy_version(policy, tmp_path):
    from auditor.demos import apply_overrides
    from auditor.policy import load_policy
    p = tmp_path / "p.yaml"
    p.write_text(yaml.safe_dump(apply_overrides(policy.raw, ["detectors.llm_judge.model=some-other-model"])))
    assert load_policy(p).version != policy.version


def test_real_band_only_and_only_adds(policy, dataset):
    """On real calls: the judge is asked exactly about T3's review turns, and with a judge that
    always says yes, every rule-only finding class survives (the judge can add, never remove)."""
    accounts = load_accounts(dataset / "accounts.jsonl")
    index = identifier_index(accounts)
    with open(dataset / "transcripts.jsonl", encoding="utf-8") as fh:
        calls, _, _ = ingest(fh, accounts)
    base = build_chain(policy)
    fake = Fake()
    j = LLMJudge(policy, client=fake)
    asked = 0
    for c in calls[:300]:
        ctx = AccountContext(accounts[c.account_id], index)
        a = audit_call(c, ctx, base, policy).verdict
        b = audit_call(c, ctx, [*base, j], policy).verdict
        assert {f.violation for f in a.findings} <= {f.violation for f in b.findings}
        assert b.verdict >= a.verdict
        asked += len({h.split("@")[0] for h in a.needs_review})
    assert 0 < len(fake.prompts) <= asked
