"""CLI: python -m auditor {run,generate,audit,evaluate,diff,invariants,blind,build-corpus}"""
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
            "note": "post-call batch mode; per_turn is amortized (call latency / turns). "
                    "True per-turn latency is under `streaming`."}


def _streaming(calls_path: Path, accounts_path: Path, policy_path: str | None, k: int = 1000) -> dict:
    """Replay the first k calls turn by turn through the in-call guard (single core) and time
    every on_turn(); also checks the guard raises the same violation classes as the batch audit."""
    from .detectors import build_chain
    from .guard import GuardFactory, stream_call
    from .pipeline import audit_call, identifier_index, ingest, load_accounts
    from .policy import load_policy
    from .schema import AccountContext
    policy = load_policy(policy_path)
    accounts = load_accounts(accounts_path)
    index = identifier_index(accounts)
    with open(calls_path, encoding="utf-8") as fh:
        calls, _, _ = ingest(fh, accounts)
    calls = calls[:k]
    gf, chain = GuardFactory(policy), build_chain(policy)
    turn_ms: list[float] = []
    agree = 0
    t0 = time.perf_counter()
    for c in calls:
        ctx = AccountContext(accounts[c.account_id], index)
        found, ms = stream_call(gf, c, ctx)
        turn_ms += ms
        agree += {f.violation for f in found} == {f.violation for f in audit_call(c, ctx, chain, policy).verdict.findings}
    busy_s = sum(turn_ms) / 1000
    turns_per_call = len(turn_ms) / max(1, len(calls))
    peak_turns = CALLS_PER_DAY / 86_400 * PEAK_FACTOR * turns_per_call
    tps = len(turn_ms) / busy_s if busy_s else 0.0
    return {"calls": len(calls), "turns": len(turn_ms), "per_turn_ms": percentiles(turn_ms),
            "turns_per_s_per_core": tps, "turns_per_call": turns_per_call,
            "peak_turns_per_s": peak_turns, "cores_needed_at_peak": math.ceil(peak_turns / tps) if tps else None,
            "guard_matches_batch": f"{agree}/{len(calls)}", "wall_s": time.perf_counter() - t0,
            "note": "in-call guard, one core, timed per on_turn(). Budget context: a voice turn has "
                    "~300 ms before the user notices; ASR/TTS are not included."}


def _llm_cost(verdicts_path: Path, calls_path: Path, policy_path: str | None) -> dict:
    """What T4 would cost if switched on. Driven by the T3 uncertain band (needs_review), compared
    with the naive 'send every transcript to an LLM'. Prices are policy ASSUMPTIONS, not quotes."""
    from .policy import load_policy
    cfg = load_policy(policy_path)["detectors"]["llm_judge"]["cost"]
    cpt = cfg["chars_per_token"]
    chars: dict[str, list[int]] = {}
    with open(calls_path, encoding="utf-8") as fh:
        for line in fh:
            try:
                c = json.loads(line)
                chars[c["call_id"]] = [len(t["text"]) for t in c["turns"]]
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    n = hints = calls_in_queue = 0
    in_tok_review = in_tok_all = 0.0
    with open(verdicts_path, encoding="utf-8") as fh:
        for line in fh:
            v = json.loads(line)
            n += 1
            lens = chars.get(v["call_id"], [])
            in_tok_all += cfg["prompt_overhead_tokens"] + sum(lens) / cpt
            if v.get("needs_review"):
                calls_in_queue += 1
                for h in v["needs_review"]:
                    hints += 1
                    i = int(h.split("@")[1].split()[0])
                    ctx = lens[max(0, i - cfg["context_turns"]):i + 1]
                    in_tok_review += cfg["prompt_overhead_tokens"] + sum(ctx) / cpt

    def usd(tok_in: float, k_req: int) -> float:
        return (tok_in * cfg["usd_per_mtok_input"] + k_req * cfg["output_tokens"] * cfg["usd_per_mtok_output"]) / 1e6

    per_call_review = usd(in_tok_review, hints) / n if n else 0.0
    per_call_all = usd(in_tok_all, n) / n if n else 0.0
    return {"assumptions": cfg, "calls": n, "calls_in_review_queue": calls_in_queue,
            "review_rate": calls_in_queue / n if n else 0.0, "review_requests": hints,
            "usd_per_call_review_band": per_call_review, "usd_per_call_all_to_llm": per_call_all,
            "usd_per_day_review_band": per_call_review * CALLS_PER_DAY,
            "usd_per_day_all_to_llm": per_call_all * CALLS_PER_DAY,
            "note": f"at {CALLS_PER_DAY:,} calls/day; only turns in the T3 uncertain band go to the judge, "
                    "with a small context window, instead of whole transcripts."}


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
    streaming = _streaming(calls, accounts, a.policy)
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
        "streaming": streaming,
        "llm_cost": _llm_cost(out / "verdicts.jsonl", calls, a.policy),
    }
    metrics["total_wall_s"] = time.perf_counter() - t0
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    render(metrics, _examples(out / "verdicts.jsonl", calls), out / "report.html")

    cl = quality["all"]["call_level"]
    print(f"policy {s.policy_version} | ingested {s.ingested} = audited {s.audited} + dead {s.dead_lettered} "
          f"| rerun added {s2.new_verdicts} rows")
    print(f"verdicts {quality['verdict_counts']} | call-level P={cl['precision']:.3f} R={cl['recall']:.3f}")
    print(f"verdicts.jsonl sha256 {metrics['verdicts_sha256']}")
    st, lc = metrics["streaming"], metrics["llm_cost"]
    print(f"in-call guard: per-turn p95 {st['per_turn_ms']['p95']:.2f}ms, {st['turns_per_s_per_core']:.0f} turns/s/core, "
          f"agrees with batch on {st['guard_matches_batch']} | T4 queue {lc['review_rate']:.1%} of calls, "
          f"~${lc['usd_per_day_review_band']:.0f}/day vs ${lc['usd_per_day_all_to_llm']:.0f}/day all-to-LLM")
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


def cmd_diff(a):
    from .demos import diff, print_diff
    print_diff(diff(Path(a.calls), Path(a.accounts), Path(a.out), a.set, policy=a.policy, workers=a.workers))
    return 0


def cmd_invariants(a):
    from .demos import invariants, print_invariants
    return 0 if print_invariants(invariants(Path(a.out), n=a.n, seed=a.seed)) else 1


def cmd_blind(a):
    from .blind import evaluate_blind, print_blind
    print_blind(evaluate_blind(Path(a.lines), Path(a.out), policy_path=a.policy))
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

    df = sub.add_parser("diff", help="change policy keys, replay the same calls, list verdicts that move")
    df.add_argument("--calls", default="out/data/transcripts.jsonl")
    df.add_argument("--accounts", default="out/data/accounts.jsonl")
    df.add_argument("--out", default="out/diff")
    df.add_argument("--policy", default=None, help="policy A (default: policy.yaml)")
    df.add_argument("--set", action="append", required=True, metavar="KEY=VALUE",
                    help="dotted policy key, YAML value; repeatable. e.g. call_hours.end_hour=21")
    df.add_argument("--workers", type=int, default=4)
    df.set_defaults(fn=cmd_diff)

    iv = sub.add_parser("invariants", help="check the 7 invariants live on a fresh dataset")
    iv.add_argument("--out", default="out/invariants")
    iv.add_argument("--n", type=int, default=600)
    iv.add_argument("--seed", type=int, default=11)
    iv.set_defaults(fn=cmd_invariants)

    bl = sub.add_parser("blind", help="score a person-written blind held-out line set (see blind/README.md)")
    bl.add_argument("--lines", default="blind/lines.jsonl")
    bl.add_argument("--out", default="out/blind")
    bl.add_argument("--policy", default=None)
    bl.set_defaults(fn=cmd_blind)

    bc = sub.add_parser("build-corpus", help="rebuild the T3 intent corpus from seed + train templates")
    bc.set_defaults(fn=cmd_build_corpus)

    a = p.parse_args(argv)
    if getattr(a, "fresh", False):
        shutil.rmtree(a.out, ignore_errors=True)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
