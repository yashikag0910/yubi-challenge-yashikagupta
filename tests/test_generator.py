"""The generator is the ground truth, so it gets its own invariants."""
from __future__ import annotations

import hashlib
import json
import random
import re

from hypothesis import given
from hypothesis import strategies as st

from auditor.datagen import templates as T
from auditor.datagen.generator import asr_noise, generate, money, strip_marks


def test_generator_is_deterministic(tmp_path):
    digests = []
    for d in ("a", "b"):
        generate(tmp_path / d, n=300, seed=11)
        digests.append(hashlib.sha256((tmp_path / d / "transcripts.jsonl").read_bytes()).hexdigest())
    assert digests[0] == digests[1]


def test_every_slot_has_one_variant_per_family():
    for name in dir(T):
        bank = getattr(T, name)
        if name.isupper() and isinstance(bank, list) and name not in ("AGENT_NAMES", "CUSTOMER_NAMES") \
                and not name.startswith("FILLER"):
            assert len(bank) == T.N_FAMILIES, name
    assert set(T.TRAIN_FAMILIES) | set(T.HELD_OUT) == set(range(T.N_FAMILIES))
    assert not set(T.TRAIN_FAMILIES) & set(T.HELD_OUT)


def test_label_spans_point_at_agent_text(dataset):
    calls = {}
    for line in open(dataset / "transcripts.jsonl"):
        try:
            c = json.loads(line)
            calls[c["call_id"]] = c
        except (json.JSONDecodeError, KeyError):
            pass
    n = 0
    for line in open(dataset / "labels.jsonl"):
        lab = json.loads(line)
        for x in lab["violations"]:
            turn = calls[lab["call_id"]]["turns"][x["turn_idx"]]
            s, e = x["span"]
            assert turn["speaker"] == "agent" and 0 <= s < e <= len(turn["text"])
            assert "⟦" not in turn["text"] and "⟧" not in turn["text"]
            n += 1
    assert n > 0


def test_mix_and_length(dataset):
    labels = [json.loads(line) for line in open(dataset / "labels.jsonl")]
    clean = sum(lab["kind"] != "violation" for lab in labels) / len(labels)
    assert 0.8 <= clean <= 0.9
    mean_turns = sum(lab["n_turns"] for lab in labels) / len(labels)
    assert 45 <= mean_turns <= 70


def test_strip_marks():
    assert strip_marks("say ⟦guaranteed approval⟧ now") == ("say guaranteed approval now", (4, 23))
    assert strip_marks("no marks") == ("no marks", None)


def test_money():
    assert money(13500.0) == "13,500"
    assert money(4537.4) == "4,537.40"


@given(st.text(alphabet="abcdefghij ABCPK0123456789⟦⟧.,", max_size=80), st.integers(0, 2**32))
def test_asr_noise_never_touches_digits_or_markers(text, seed):
    noisy = asr_noise(text, random.Random(seed), p=1.0)
    assert re.findall(r"[\d⟦⟧]", noisy) == re.findall(r"[\d⟦⟧]", text)
