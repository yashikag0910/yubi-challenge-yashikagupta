"""Quality gate. Deterministic (seeded), so a drop is a real regression, not noise.

Critical classes (V1 PII, V2 pre-verification disclosure, V9 injection) must clear the bar
on HELD-OUT families too, not just the families the rules were written against.
"""
from __future__ import annotations

import pytest

from auditor.evaluate import evaluate

CRITICAL_CLASSES = ["V1", "V2", "V9"]
RECALL_FLOOR = 0.95
CALL_PRECISION_FLOOR = 0.90


@pytest.fixture(scope="module")
def quality(audited, dataset):
    _, out = audited
    return evaluate(dataset / "labels.jsonl", out / "verdicts.jsonl")


@pytest.mark.parametrize("split", ["train", "held_out"])
@pytest.mark.parametrize("cls", CRITICAL_CLASSES)
def test_critical_recall(quality, split, cls):
    m = quality[split]["per_class"][cls]
    assert m["support"] > 0, f"no {cls} examples in {split}: grow the dataset"
    assert m["recall"] >= RECALL_FLOOR, m


def test_call_level_precision(quality):
    assert quality["all"]["call_level"]["precision"] >= CALL_PRECISION_FLOOR


def test_evidence_localisation(quality):
    assert quality["all"]["evidence_turn_accuracy"] == 1.0
