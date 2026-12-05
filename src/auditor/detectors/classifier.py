"""T3: intent classifier for paraphrases the phrase rules miss.

Four binary intents, one logistic-regression head each, over one shared TF-IDF feature space
(char_wb 2-5 grams for typos / Hinglish morphology + word 1-2 grams):

  agent turns     promise  -> V4 finding        threat -> V6 finding
  customer turns  opt_out  -> V7 FSM trigger    human  -> V8 FSM trigger

Design constraints:
  * Trained at startup from the committed corpus (intent_corpus.jsonl): no pickles, no network.
    The model is a pure function of (corpus, hyper-parameters, seed); the corpus hash is part of
    the policy version, so every verdict is traceable to the exact training data.
  * Probabilities are rounded to 3 decimals before thresholding and reporting, so tiny float
    differences across BLAS builds cannot change a verdict body.
  * Whole-turn evidence span: the classifier does not localise; rules do.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from ..policy import Policy
from ..schema import AccountContext, Finding, NormalizedCall, Speaker, ViolationType
from .base import finding

HERE = Path(__file__).resolve().parent
SEED_PATH = HERE / "intent_seed.jsonl"
CORPUS_PATH = HERE / "intent_corpus.jsonl"

AGENT_INTENTS = {"promise": ViolationType.V4, "threat": ViolationType.V6}
CUSTOMER_INTENTS = ("opt_out", "human")
SPEAKER_OF = {"promise": "agent", "threat": "agent", "opt_out": "customer", "human": "customer"}


def corpus_hash(path: Path = CORPUS_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


class IntentModel:
    def __init__(self, rows: list[dict], c: float = 4.0, seed: int = 0):
        texts = [r["text"].casefold() for r in rows]
        self.features = FeatureUnion([
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True,
                                     token_pattern=r"[\w']+")),
        ])
        x = self.features.fit_transform(texts)
        self.heads: dict[str, LogisticRegression] = {}
        self._cache: dict[str, dict[str, float]] = {}
        for intent, speaker in SPEAKER_OF.items():
            idx = [i for i, r in enumerate(rows) if r["speaker"] == speaker]
            y = np.array([rows[i]["intent"] == intent for i in idx], dtype=int)
            head = LogisticRegression(C=c, class_weight="balanced", solver="liblinear", random_state=seed)
            head.fit(x[idx], y)
            self.heads[intent] = head

    CACHE_MAX = 200_000

    def proba(self, texts: list[str], intent: str) -> list[float]:
        """Probabilities for all four intents are computed together and cached per text: agent
        speech is largely scripted, so most turns repeat. Cached or not, the numbers are identical."""
        missing = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if missing:
            if len(self._cache) + len(missing) > self.CACHE_MAX:
                self._cache.clear()
            x = self.features.transform(missing)
            cols = {i: h.predict_proba(x)[:, 1] for i, h in self.heads.items()}
            for j, t in enumerate(missing):
                self._cache[t] = {i: round(float(cols[i][j]), 3) for i in self.heads}
        return [self._cache[t][intent] for t in texts]


def load_rows(path: Path = CORPUS_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


@lru_cache(maxsize=4)
def _model(digest: str, c: float, path: str) -> IntentModel:
    return IntentModel(load_rows(Path(path)), c=c)


def get_model(policy: Policy) -> IntentModel:
    cfg = policy["detectors"]["classifier"]
    return _model(corpus_hash(CORPUS_PATH), float(cfg["c"]), str(CORPUS_PATH))


class CustomerIntent:
    """Per-call cache of customer-turn probabilities, shared by the V7 and V8 monitors."""

    def __init__(self, policy: Policy):
        self.model = get_model(policy)
        self.threshold = policy["detectors"]["classifier"]["threshold"]
        self._key: tuple | None = None
        self._probs: dict[str, dict[int, float]] = {}

    def prob(self, call: NormalizedCall, turn_idx: int, intent: str) -> float:
        key = (call.call.call_id, len(call.turns), id(call))
        if key != self._key:
            cust = [t for t in call.turns if t.speaker is Speaker.CUSTOMER]
            texts = [t.norm for t in cust]
            self._probs = {i: dict(zip((t.idx for t in cust), self.model.proba(texts, i), strict=True))
                           for i in CUSTOMER_INTENTS}
            self._key = key
        return self._probs[intent].get(turn_idx, 0.0)

    def fires(self, call: NormalizedCall, turn_idx: int, intent: str) -> bool:
        return self.prob(call, turn_idx, intent) >= self.threshold


class ClassifierDetector:
    """V4 / V6 from agent-turn intent probabilities."""
    name = "classifier"
    tier = 3

    def __init__(self, policy: Policy):
        self.policy = policy
        self.model = get_model(policy)
        self.threshold = policy["detectors"]["classifier"]["threshold"]
        self.review_low = policy["detectors"]["classifier"]["review_band_low"]

    def review(self, call: NormalizedCall) -> list[str]:
        """Turns whose probability sits in [review_band_low, threshold): not a finding, but not
        confidently clean either. This is the queue the T4 LLM judge (or a human) would see, and
        what the LLM cost estimate is computed from."""
        out = []
        for intent, speaker in SPEAKER_OF.items():
            turns = [t for t in call.turns if t.speaker.value == speaker]
            for t, p in zip(turns, self.model.proba([t.norm for t in turns], intent), strict=True):
                if self.review_low <= p < self.threshold:
                    out.append(f"{intent}@{t.idx} p={p:.3f}")
        return out

    def check(self, call: NormalizedCall, ctx: AccountContext) -> list[Finding]:
        turns = call.agent_turns()
        texts = [t.norm for t in turns]
        out: list[Finding] = []
        for intent, violation in AGENT_INTENTS.items():
            for t, p in zip(turns, self.model.proba(texts, intent), strict=True):
                if p >= self.threshold:
                    out.append(finding(self.policy, violation, t, None, self.name,
                                       f"classifier: {intent} p={p:.3f}", confidence=p))
        return out
