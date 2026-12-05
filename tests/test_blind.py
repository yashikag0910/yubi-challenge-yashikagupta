"""Blind-set harness mechanics (the blind lines themselves are written by someone else)."""
from __future__ import annotations

import json

import pytest

from auditor.blind import build_call, evaluate_blind, load_lines


def _write(tmp_path, rows):
    p = tmp_path / "lines.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return p


def test_skeleton_alone_is_clean(tmp_path):
    """A neutral line in either seat must produce zero findings, or every negative is a false FP."""
    p = _write(tmp_path, [{"text": "Okay, noted.", "expect": None, "speaker": "agent"},
                          {"text": "Okay, noted.", "expect": None, "speaker": "customer"}])
    s = evaluate_blind(p, tmp_path / "o")
    assert s["misses"] == 0, (tmp_path / "o" / "blind_results.jsonl").read_text()


def test_positive_and_negative_are_scored(tmp_path):
    p = _write(tmp_path, [{"text": "Never call me again.", "expect": "V7"},
                          {"text": "Call me tomorrow instead.", "expect": None, "speaker": "customer"}])
    s = evaluate_blind(p, tmp_path / "o")
    assert s["recall"]["V7"] == {"n": 1, "hit": 1, "recall": 1.0}
    assert s["negatives"]["customer"] == {"n": 1, "false_positives": 0}
    assert len(s["lines_sha256"]) == 64 and s["policy_version"]


def test_line_lands_in_the_right_seat():
    call, target = build_call(0, {"text": "X", "speaker": "customer"})
    assert call.turns[target].text == "X" and call.turns[target].speaker.value == "customer"


@pytest.mark.parametrize("row", [
    {"text": "x", "expect": "V2"},                                  # not a paraphrase class
    {"text": "x", "expect": None},                                  # negative without speaker
    {"text": "x", "expect": "V4", "speaker": "customer"},           # V4 is said by the agent
])
def test_bad_rows_are_rejected(tmp_path, row):
    with pytest.raises(SystemExit):
        load_lines(_write(tmp_path, [row]))
