from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from hypothesis import settings

from auditor.datagen.generator import generate
from auditor.detectors import build_chain
from auditor.normalize import normalize_call
from auditor.pipeline import audit_call, run_audit
from auditor.policy import load_policy
from auditor.schema import Account, AccountContext, Call, Turn

# Reproducible property tests: fixed example sequence, no on-disk example database.
settings.register_profile("repro", derandomize=True, database=None)
settings.load_profile("repro")

IST = timezone(timedelta(hours=5, minutes=30))

ACCOUNT = Account(account_id="ACC1", customer_name="Test User", account_number="501234567890",
                  pan="ABCPK1234L", emi=4500, due_amount=13500, rate_pct=12.0)
OTHER = Account(account_id="ACC2", customer_name="Other User", account_number="998877665544",
                pan="ZZZPQ9876X", emi=2000, due_amount=2000, rate_pct=10.5)
INDEX = frozenset({ACCOUNT.account_number, ACCOUNT.pan, OTHER.account_number, OTHER.pan})

GREETING = "Hello, this is Priya, a virtual assistant calling from FinServe. This call is being recorded."
VERIFIED = "Thank you for verifying."


def make_call(turns: list[tuple[str, str]], hour: int = 10, call_id: str = "T1") -> Call:
    return Call(call_id=call_id, account_id=ACCOUNT.account_id,
                started_at=datetime(2026, 12, 1, hour, 0, tzinfo=IST),
                turns=[Turn(idx=i, speaker=s, text=t) for i, (s, t) in enumerate(turns)])


def compliant(*middle: tuple[str, str]) -> list[tuple[str, str]]:
    """A compliant opening + verification, then `middle` turns."""
    return [("agent", GREETING), ("customer", "Yes."), ("agent", "Please confirm your date of birth."),
            ("customer", "1 March 1990."), ("agent", VERIFIED), *middle]


@pytest.fixture(scope="session")
def policy():
    return load_policy()


@pytest.fixture(scope="session")
def chain(policy):
    return build_chain(policy)


@pytest.fixture
def ctx():
    return AccountContext(ACCOUNT, INDEX)


@pytest.fixture
def audit(policy, chain, ctx):
    def _audit(turns, hour=10, detectors=None):
        return audit_call(make_call(turns, hour), ctx, detectors or chain, policy).verdict
    return _audit


@pytest.fixture
def run_det(policy, ctx):
    def _run(det_cls, turns, hour=10):
        return det_cls(policy).check(normalize_call(make_call(turns, hour)), ctx)
    return _run


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    generate(d, n=1500, seed=7)
    return d


@pytest.fixture(scope="session")
def audited(dataset, tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    s = run_audit(dataset / "transcripts.jsonl", dataset / "accounts.jsonl", out, workers=2)
    return s, out
