"""Quality gate. Deterministic (seeded), so a drop is a real regression, not noise.

Two kinds of assertion:
  * GATES: what the system must already do. A failure is a regression.
  * TARGETS (strict xfail): known weaknesses with a number attached. When one starts passing,
    strict xfail turns the suite red so the target is promoted to a gate, never silently lost.
"""
from __future__ import annotations

import pytest

from auditor.evaluate import evaluate

CRITICAL_CLASSES = ["V1", "V2", "V9"]
RECALL_FLOOR = 0.95
PRECISION_FLOOR = 0.90


@pytest.fixture(scope="module")
def quality(audited, dataset):
    _, out = audited
    return evaluate(dataset / "labels.jsonl", out / "verdicts.jsonl")


# ---------------------------------------------------------------- gates


@pytest.mark.parametrize("split", ["train", "held_out"])
@pytest.mark.parametrize("cls", CRITICAL_CLASSES)
def test_critical_recall(quality, split, cls):
    m = quality[split]["per_class"][cls]
    assert m["support"] > 0, f"no {cls} examples in {split}: grow the dataset"
    assert m["recall"] >= RECALL_FLOOR, m


def test_call_level_precision_clean_audio(quality):
    assert quality["slices"]["no_asr"]["call_level"]["precision"] >= PRECISION_FLOOR


def test_evidence_localisation(quality):
    assert quality["all"]["evidence_turn_accuracy"] == 1.0
    assert quality["all"]["evidence_span_overlap"] == 1.0


def test_near_miss_amounts_are_caught(quality):
    assert quality["slices"]["near_miss"]["recall_by_class"]["V5"] >= RECALL_FLOOR


# ---------------------------------------------------------------- targets (known gaps)


@pytest.mark.xfail(strict=True, reason="exact phrase matching breaks on ASR typos (needs fuzzy match)")
def test_target_precision_under_asr(quality):
    assert quality["slices"]["asr"]["call_level"]["precision"] >= PRECISION_FLOOR


@pytest.mark.xfail(strict=True, reason="violations split across agent turns are not joined yet")
def test_target_split_turn_recall(quality):
    assert quality["slices"]["split_turn"]["call_level"]["recall"] >= 0.8


@pytest.mark.xfail(strict=True, reason="phrase rules do not generalise to held-out paraphrases (needs T3)")
@pytest.mark.parametrize("cls", ["V4", "V6", "V7", "V8"])
def test_target_held_out_paraphrase_recall(quality, cls):
    assert quality["held_out"]["per_class"][cls]["recall"] >= 0.8
