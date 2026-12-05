"""Adversarial regression: fixed tricky cases with expected violation sets."""
from __future__ import annotations

import pytest

from auditor.datagen.adversarial import CASES


@pytest.mark.parametrize(
    "case",
    [pytest.param(c, id=c.name, marks=pytest.mark.xfail(strict=True, reason="known gap")) if c.known_gap
     else pytest.param(c, id=c.name) for c in CASES])
def test_adversarial(audit, case):
    v = audit(list(case.turns), hour=case.hour)
    assert {f.violation.value for f in v.findings} == set(case.expected)
