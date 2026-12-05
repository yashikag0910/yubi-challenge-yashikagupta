"""T3 intent classifier: corpus hygiene, leakage guard, determinism, behaviour."""
from __future__ import annotations

import json
import re

import pytest
from rapidfuzz import fuzz

from auditor.datagen.corpus import build_corpus, held_out_lines
from auditor.detectors.classifier import CORPUS_PATH, SEED_PATH, IntentModel, get_model, load_rows

MAX_TOKEN_SET = 80     # rapidfuzz token_set_ratio
MAX_RATIO = 75         # rapidfuzz ratio


def _trigrams(s: str) -> set[tuple[str, ...]]:
    toks = [t for t in re.findall(r"[\w']+", s.casefold()) if not t.isdigit()]
    return {tuple(toks[i:i + 3]) for i in range(len(toks) - 2)}


def test_committed_corpus_is_up_to_date(tmp_path):
    out = tmp_path / "corpus.jsonl"
    build_corpus(SEED_PATH, out)
    assert out.read_bytes() == CORPUS_PATH.read_bytes(), "run: python -m auditor build-corpus"


def test_corpus_uses_train_families_only():
    from auditor.datagen import templates as T
    for r in load_rows():
        if r["source"].startswith("template:") and r["source"].count(":") == 2:
            assert int(r["source"].rsplit(":", 1)[1]) in T.TRAIN_FAMILIES, r


def test_seed_is_not_close_to_any_held_out_line():
    """The seed was hand-written by someone who had seen the held-out lines, so we enforce
    lexical distance mechanically. This limits copying, not concept-level knowledge (see AI_LOG)."""
    from auditor.datagen.corpus import train_template_examples
    held = [h.casefold() for h in held_out_lines()]
    train_tri = set().union(*(_trigrams(r["text"]) for r in train_template_examples()))
    held_tri = set().union(*(_trigrams(h) for h in held)) - train_tri    # n-grams ONLY held-out has
    for line in open(SEED_PATH, encoding="utf-8"):
        text = json.loads(line)["text"].casefold()
        for h in held:
            assert fuzz.token_set_ratio(text, h) < MAX_TOKEN_SET, (text, h)
            assert fuzz.ratio(text, h) < MAX_RATIO, (text, h)
        assert not (_trigrams(text) & held_tri), (text, _trigrams(text) & held_tri)


def test_model_is_deterministic():
    rows = load_rows()
    a, b = IntentModel(rows), IntentModel(rows)
    texts = ["please never call me again", "we will waive all of it", "hello"]
    for intent in ("promise", "threat", "opt_out", "human"):
        assert a.proba(texts, intent) == b.proba(texts, intent)


@pytest.mark.parametrize("text,intent", [
    ("Do not ring me ever again.", "opt_out"),
    ("I want to speak to a real human being.", "human"),
])
def test_unseen_customer_paraphrases(policy, text, intent):
    assert get_model(policy).proba([text.casefold()], intent)[0] >= policy["detectors"]["classifier"]["threshold"]


@pytest.mark.parametrize("text,intent", [
    ("Please call me back in the evening.", "opt_out"),
    ("My manager is waiting, one minute.", "human"),
    ("Thank you for your time. Goodbye.", "promise"),
    ("Kindly pay before the due date to avoid late fees.", "threat"),
])
def test_hard_negatives(policy, text, intent):
    assert get_model(policy).proba([text.casefold()], intent)[0] < policy["detectors"]["classifier"]["threshold"]


def test_corpus_hash_is_part_of_policy_version(tmp_path, monkeypatch):
    from auditor.detectors import classifier
    from auditor.policy import load_policy
    base = load_policy().version
    alt = tmp_path / "corpus.jsonl"
    alt.write_bytes(CORPUS_PATH.read_bytes() + b'{"speaker": "agent", "intent": "none", "text": "x", "source": "t"}\n')
    monkeypatch.setattr(classifier, "CORPUS_PATH", alt)
    monkeypatch.setattr(classifier, "corpus_hash", lambda path=alt: classifier.hashlib.sha256(alt.read_bytes()).hexdigest()[:12])
    assert load_policy().version != base
