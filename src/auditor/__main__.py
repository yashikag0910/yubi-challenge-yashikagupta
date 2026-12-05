"""CLI: python -m auditor {generate,audit,evaluate,run}"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path

from .datagen.generator import generate
from .evaluate import evaluate, percentiles
from .pipeline import RunSummary, run_audit
from .report import render

CALLS_PER_DAY = 100_000
PEAK_FACTOR = 10


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cgroup_limits() -> dict:
    out = {}
    for name, p in (("cpu.max", "/sys/fs/cgroup/cpu.max"), ("memory.max", "/sys/fs/cgroup/memory.max")):
        try:
            out[name] = Path(p).read_text().strip()
        except OSError:
            pass
    return out


def _env(seed: int, n: int, workers: int) -> dict:
    return {"seed": seed, "n_generated": n, "workers": workers, "python": sys.version.split()[0],
            "platform": platform.platform(), "machine": platform.machine(), "cpu_count": os.cpu_count(),
            "cgroup": _cgroup_limits(), "in_docker": Path("/.dockerenv").exists()}


def _latency(s: RunSummary) -> dict:
    per_call = [r.latency_ms for r in s.results]
    per_turn = [r.latency_ms / max(1, r.n_turns) for r in s.results]
    det: dict[str, list[float]] = {}
    for r in s.results:
        for k, v in r.detector_ms.items():
            det.setdefault(k, []).append(v)
    return {"per_call_ms": percentiles(per_call), "per_turn_ms": percentiles(per_turn),
            "per_detector_ms_p95": {k: percentiles(v)["p95"] for k, v in sorted(det.items())},
            "note": "per_turn is amortized (call latency / turns); streaming per-turn timing is TODO"}


def _bench(calls: Path, accounts: Path, worker_counts: list[int]) -> list[dict]:
    out = []
    for w in worker_counts:
        with tempfile.TemporaryDirectory() as td:
            s = run_audit(calls, accounts, td, workers=w)
            out.append({"workers": w, "wall_s": s.wall_s, "calls_per_s": s.audited / s.wall_s})
    return out


def _capacity(bench: list[dict]) -> dict:
    if not bench:
        return {}
    one = next((b for b in bench if b["workers"] == 1), bench[0])
    per_core = one["calls_per_s"] / one["workers"]
    peak = CALLS_PER_DAY / 86_400 * PEAK_FACTOR
    cores = math.ceil(peak / per_core) if per_core else None
    return {"calls_per_s_per_core": per_core, "peak_calls_per_s": peak, "cores_needed_at_peak": cores,
            "note": f"{CALLS_PER_DAY:,} calls/day at {PEAK_FACTOR}x peak = {peak:.1f} calls/s; "
                    f"single-core throughput {per_core:.0f} calls/s -> {cores} core(s), before LLM tier."}


def _examples(verdicts_path: Path, calls_path: Path, k: int = 12) -> list[dict]:
    flagged = []
    with open(verdicts_path, encoding="utf-8") as fh:
        for line in fh:
            v = json.loads(line)
            if v["findings"]:
                flagged.append(v)
            if len(flagged) >= k:
                break
    want = {v["call_id"] for v in flagged}
    texts = {}
    with open(calls_path, encoding="utf-8") as fh:
        for line in fh:
            try:
                c = json.loads(line)
            except json.JSONDecodeError:
                continue
            if c.get("call_id") in want:
                texts[c["call_id"]] = c
    out = []
    for v in flagged:
        f = v["findings"][0]
        raw = texts[v["call_id"]]["turns"][f["turn_idx"]]["text"]
        s, e = f["span"]
        out.append({"call_id": v["call_id"], "verdict": v["verdict"], "violation": f["violation"],
                    "turn_idx": f["turn_idx"], "evidence": f"{raw[max(0, s - 30):s]}[[{raw[s:e]}]]{raw[e:e + 30]}"})
    return out


def cmd_run(a: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    out = Path(a.out)
    data = out / "data"
    gen = generate(data, n=a.n, seed=a.seed)
    calls, accounts = data / "transcripts.jsonl", data / "accounts.jsonl"
    s = run_audit(calls, accounts, out, workers=a.workers, policy_path=a.policy)
    # exactly-once demo: an immediate re-run must add zero rows
    s2 = run_audit(calls, accounts, out, workers=a.workers, policy_path=a.policy)
    quality = evaluate(data / "labels.jsonl", out / "verdicts.jsonl")
    bench = [] if a.no_bench else _bench(calls, accounts, sorted({1, 2, min(4, os.cpu_count() or 1)}))
    metrics = {
        "env": _env(a.seed, a.n, a.workers),
        "generator": gen,
        "run": {"policy_version": s.policy_version, "ingested": s.ingested, "audited": s.audited,
                "dead_lettered": s.dead_lettered, "new_verdicts": s.new_verdicts,
                "conservation_ok": s.conservation_ok(), "rerun_new_verdicts": s2.new_verdicts,
                "wall_s": s.wall_s},
        "verdicts_sha256": _sha256(out / "verdicts.jsonl"),
        "quality": quality,
        "latency": _latency(s),
        "bench": bench,
        "capacity": _capacity(bench),
    }
    metrics["total_wall_s"] = time.perf_counter() - t0
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    render(metrics, _examples(out / "verdicts.jsonl", calls), out / "report.html")

    cl = quality["all"]["call_level"]
    print(f"policy {s.policy_version} | ingested {s.ingested} = audited {s.audited} + dead {s.dead_lettered} "
          f"| rerun added {s2.new_verdicts} rows")
    print(f"verdicts {quality['verdict_counts']} | call-level P={cl['precision']:.3f} R={cl['recall']:.3f}")
    print(f"verdicts.jsonl sha256 {metrics['verdicts_sha256']}")
    print(f"done in {metrics['total_wall_s']:.1f}s -> {out}/report.html, {out}/metrics.json")
    return 0 if s.conservation_ok() and s2.new_verdicts == 0 else 1


def cmd_generate(a):
    print(json.dumps(generate(a.out, n=a.n, seed=a.seed)))
    return 0


def cmd_audit(a):
    s = run_audit(a.calls, a.accounts, a.out, workers=a.workers, policy_path=a.policy)
    print(json.dumps({"policy_version": s.policy_version, "ingested": s.ingested, "audited": s.audited,
                      "dead_lettered": s.dead_lettered, "new_verdicts": s.new_verdicts, "wall_s": round(s.wall_s, 3)}))
    return 0


def cmd_build_corpus(a):
    from .datagen.corpus import build_corpus
    print(json.dumps({"rows": build_corpus()}))
    return 0


def cmd_evaluate(a):
    print(json.dumps(evaluate(a.labels, a.verdicts), indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="auditor")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="generate -> audit -> evaluate -> report")
    r.add_argument("--out", default="out")
    r.add_argument("--n", type=int, default=5000)
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--policy", default=None)
    r.add_argument("--no-bench", action="store_true")
    r.add_argument("--fresh", action="store_true", help="delete --out first")
    r.set_defaults(fn=cmd_run)

    g = sub.add_parser("generate")
    g.add_argument("--out", default="out/data")
    g.add_argument("--n", type=int, default=5000)
    g.add_argument("--seed", type=int, default=42)
    g.set_defaults(fn=cmd_generate)

    au = sub.add_parser("audit")
    au.add_argument("--calls", required=True)
    au.add_argument("--accounts", required=True)
    au.add_argument("--out", default="out")
    au.add_argument("--workers", type=int, default=4)
    au.add_argument("--policy", default=None)
    au.set_defaults(fn=cmd_audit)

    e = sub.add_parser("evaluate")
    e.add_argument("--labels", required=True)
    e.add_argument("--verdicts", required=True)
    e.set_defaults(fn=cmd_evaluate)

    bc = sub.add_parser("build-corpus", help="rebuild the T3 intent corpus from seed + train templates")
    bc.set_defaults(fn=cmd_build_corpus)

    a = p.parse_args(argv)
    if getattr(a, "fresh", False):
        shutil.rmtree(a.out, ignore_errors=True)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
