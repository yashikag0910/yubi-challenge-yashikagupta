"""Policy loading + versioning."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .schema import Severity, ViolationType

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[2] / "policy.yaml"


@dataclass(frozen=True)
class Policy:
    raw: dict[str, Any]
    version: str

    def severity(self, v: ViolationType) -> Severity:
        return Severity[self.raw["severity"][v.value]]

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]


def load_policy(path: str | Path | None = None) -> Policy:
    raw = yaml.safe_load(Path(path or DEFAULT_POLICY_PATH).read_text(encoding="utf-8"))
    versioned = dict(raw)
    if raw["detectors"]["classifier"]["enabled"]:
        from .detectors.classifier import corpus_hash     # lazy: classifier imports this module
        versioned["_classifier_corpus_sha256"] = corpus_hash()   # retraining data is part of the policy
    canon = json.dumps(versioned, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    version = hashlib.sha256(canon.encode("utf-8")).hexdigest()[:12]
    # fail fast if any violation lacks a severity
    for v in ViolationType:
        Severity[raw["severity"][v.value]]
    return Policy(raw=raw, version=version)
