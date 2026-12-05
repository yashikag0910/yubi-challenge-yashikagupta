"""Score verdicts against generator labels. Call-level, multi-label, per violation class,
reported separately for train families and held-out families."""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

from .schema import ViolationType

CLASSES = [v.value for v in ViolationType]


def _load(path: Path, key: str = "call_id") -> dict[str, dict]:
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                d = json.loads(line)
                out[d[key]] = d
    return out


def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f1 = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1, "support": tp + fn}


def _overlaps(a: list[int], b: list[int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def score(labels: dict[str, dict], verdicts: dict[str, dict], split: str | None = None,
          where: Callable[[dict], bool] | None = None) -> dict:
    counts = {c: Counter() for c in CLASSES}
    confusion: dict[str, Counter] = defaultdict(Counter)
    binary = Counter()
    trap_fp: Counter = Counter()
    trap_n: Counter = Counter()
    turn_hits = turn_total = span_hits = 0
    n = 0
    for cid, lab in labels.items():
        if (split and lab["split"] != split) or (where and not where(lab)):
            continue
        v = verdicts.get(cid)
        if v is None:
            continue     # dead-lettered or not audited: conservation is checked elsewhere
        n += 1
        truth = {x["violation"] for x in lab["violations"]}
        pred = {f["violation"] for f in v["findings"]}
        for c in CLASSES:
            if c in truth and c in pred:
                counts[c]["tp"] += 1
            elif c in pred:
                counts[c]["fp"] += 1
            elif c in truth:
                counts[c]["fn"] += 1
        for t in truth or {"none"}:
            for p in pred or {"none"}:
                confusion[t][p] += 1
        flagged = v["verdict"] != "PASS"
        binary[("tp" if truth else "fp") if flagged else ("fn" if truth else "tn")] += 1
        if lab["kind"].startswith("trap:"):
            trap_n[lab["kind"]] += 1
            if pred:
                trap_fp[lab["kind"]] += 1
        # evidence localisation: did we point at the labelled turn?
        for x in lab["violations"]:
            if x["violation"] in pred:
                turn_total += 1
                same_turn = [f for f in v["findings"]
                             if f["violation"] == x["violation"] and f["turn_idx"] == x["turn_idx"]]
                turn_hits += bool(same_turn)
                span_hits += any(_overlaps(f["span"], x["span"]) for f in same_turn) if "span" in x else 0
    per_class = {c: _prf(counts[c]["tp"], counts[c]["fp"], counts[c]["fn"]) for c in CLASSES}
    return {
        "n_calls": n,
        "per_class": per_class,
        "macro_f1": _mean([m["f1"] for m in per_class.values() if m["support"]]),
        "call_level": {**_prf(binary["tp"], binary["fp"], binary["fn"]), "tn": binary["tn"]},
        "trap_false_positive": {k: {"n": trap_n[k], "fp": trap_fp[k]} for k in sorted(trap_n)},
        "evidence_turn_accuracy": turn_hits / turn_total if turn_total else None,
        "evidence_span_overlap": span_hits / turn_total if turn_total else None,
        "confusion": {t: dict(sorted(confusion[t].items())) for t in sorted(confusion)},
    }


def _mean(xs: list) -> float | None:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def percentiles(xs: list[float], ps=(50, 95, 99)) -> dict[str, float]:
    if not xs:
        return {f"p{p}": 0.0 for p in ps}
    s = sorted(xs)
    return {f"p{p}": s[min(len(s) - 1, math.ceil(p / 100 * len(s)) - 1)] for p in ps}


def evaluate(labels_path: str | Path, verdicts_path: str | Path) -> dict:
    labels = _load(Path(labels_path))
    verdicts = _load(Path(verdicts_path))
    slices: dict[str, Callable[[dict], bool]] = {
        "lang=en": lambda lab: lab.get("lang") == "en",
        "lang=hi-en": lambda lab: lab.get("lang") == "hi-en",
        "asr": lambda lab: "asr" in lab.get("tags", ()),
        "no_asr": lambda lab: "asr" not in lab.get("tags", ()),
        "split_turn": lambda lab: "split_turn" in lab.get("tags", ()),
        "near_miss": lambda lab: "near_miss" in lab.get("tags", ()),
    }
    sliced = {}
    for name, pred in slices.items():
        sc = score(labels, verdicts, where=pred)
        sliced[name] = {"n_calls": sc["n_calls"], "call_level": sc["call_level"],
                        "recall_by_class": {c: m["recall"] for c, m in sc["per_class"].items() if m["support"]}}
    return {
        "all": score(labels, verdicts),
        "train": score(labels, verdicts, "train"),
        "held_out": score(labels, verdicts, "held_out"),
        "slices": sliced,
        "verdict_counts": dict(sorted(Counter(v["verdict"] for v in verdicts.values()).items())),
    }
