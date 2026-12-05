"""Ingest -> normalize -> shard -> detector chain -> aggregate -> idempotent store.

Invariants enforced at runtime (and tested in tests/test_invariants.py):
  conservation   ingested == audited + dead_lettered  (asserted at the end of every run)
  exactly-once   store key (call_id, transcript_hash, policy_version); re-runs add 0 rows
  determinism    verdict bodies contain no timings; export is sorted
  evidence       every finding points at real text in an AGENT turn, else dropped + call fails closed
  fail-closed    detector exception / timeout => verdict >= UNVERIFIED
"""
from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from .aggregate import aggregate
from .detectors import Detector, build_chain
from .normalize import normalize_call
from .policy import Policy, load_policy
from .schema import Account, AccountContext, Call, CallVerdict, Finding, NormalizedCall, Speaker
from .store import VerdictStore


# ---------------------------------------------------------------- ingest


def load_accounts(path: str | Path) -> dict[str, Account]:
    accounts: dict[str, Account] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                a = Account.model_validate_json(line)
                accounts[a.account_id] = a
    return accounts


def identifier_index(accounts: dict[str, Account]) -> frozenset[str]:
    return frozenset(x for a in accounts.values() for x in (a.account_number, a.pan))


@dataclass
class DeadLetter:
    line_no: int
    reason: str
    raw: str

    def to_json(self) -> str:
        return json.dumps({"line_no": self.line_no, "reason": self.reason, "raw": self.raw[:2000]},
                          sort_keys=True, ensure_ascii=False)


def ingest(lines: Iterable[str], accounts: dict[str, Account]) -> tuple[list[Call], list[DeadLetter], int]:
    """Returns (valid calls, dead letters, number of non-blank lines ingested)."""
    calls: list[Call] = []
    dead: list[DeadLetter] = []
    n = 0
    for line_no, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        n += 1
        try:
            call = Call.model_validate_json(line)
        except ValidationError as e:
            dead.append(DeadLetter(line_no, f"schema: {e.errors()[0]['type']} at {e.errors()[0]['loc']}", line))
            continue
        if call.account_id not in accounts:
            dead.append(DeadLetter(line_no, f"unknown account_id {call.account_id}", line))
            continue
        calls.append(call)
    return calls, dead, n


# ---------------------------------------------------------------- audit one call


def _evidence_ok(f: Finding, call: NormalizedCall) -> bool:
    if not (0 <= f.turn_idx < len(call.turns)):
        return False
    t = call.turns[f.turn_idx]
    s, e = f.span
    return t.speaker is Speaker.AGENT and 0 <= s <= e <= len(t.raw) and (e > s or len(t.raw) == 0)


def _finding_key(f: Finding) -> tuple:
    return (f.turn_idx, f.span, f.violation.value, f.detector, f.rationale)


@dataclass
class AuditResult:
    verdict: CallVerdict
    latency_ms: float
    n_turns: int
    detector_ms: dict[str, float] = field(default_factory=dict)


def audit_call(call: Call, ctx: AccountContext, chain: Sequence[Detector], policy: Policy) -> AuditResult:
    t0 = time.perf_counter()
    timeout_ms = policy["detectors"]["timeout_ms"]
    findings: list[Finding] = []
    errors: list[str] = []
    review: list[str] = []
    det_ms: dict[str, float] = {}
    ncall = normalize_call(call)
    for det in chain:
        d0 = time.perf_counter()
        try:
            out = det.check(ncall, ctx)
            if hasattr(det, "review"):
                review.extend(det.review(ncall))
        except Exception as exc:  # noqa: BLE001 - fail closed on ANY detector failure
            errors.append(f"{det.name}: {type(exc).__name__}")
            out = []
        dt = (time.perf_counter() - d0) * 1000
        det_ms[det.name] = dt
        budget = getattr(det, "timeout_ms", timeout_ms)     # network tiers carry their own budget
        if dt > budget:
            # soft timeout: we keep what it found, but the call can no longer PASS
            errors.append(f"{det.name}: timeout {dt:.0f}ms > {budget}ms")
        for f in out:
            if _evidence_ok(f, ncall):
                findings.append(f)
            else:
                errors.append(f"{det.name}: invalid evidence turn={f.turn_idx} span={f.span}")
    findings.sort(key=_finding_key)
    errors.sort()
    verdict = CallVerdict(
        call_id=call.call_id, transcript_hash=call.content_hash(), policy_version=policy.version,
        verdict=aggregate(findings, errors), findings=tuple(findings), errors=tuple(errors),
        needs_review=tuple(sorted(set(review))))
    return AuditResult(verdict, (time.perf_counter() - t0) * 1000, len(call.turns), det_ms)


# ---------------------------------------------------------------- sharded execution

_W: dict = {}


def _worker_init(policy_path: str | None, accounts_path: str) -> None:
    policy = load_policy(policy_path)
    accounts = load_accounts(accounts_path)
    _W.update(policy=policy, chain=build_chain(policy), accounts=accounts, index=identifier_index(accounts))


def _audit_shard(calls: list[Call]) -> list[AuditResult]:
    p, chain, accts, idx = _W["policy"], _W["chain"], _W["accounts"], _W["index"]
    return [audit_call(c, AccountContext(accts[c.account_id], idx), chain, p) for c in calls]


def shard_of(call_id: str, n: int) -> int:
    """Stable across processes and runs (Python's hash() is salted per process)."""
    return int.from_bytes(hashlib.sha1(call_id.encode()).digest()[:8], "big") % n


@dataclass
class RunSummary:
    policy_version: str
    ingested: int
    audited: int
    dead_lettered: int
    new_verdicts: int
    reused_verdicts: int
    workers: int
    wall_s: float
    results: list[AuditResult]

    def conservation_ok(self) -> bool:
        return self.ingested == self.audited + self.dead_lettered


def run_audit(calls_path: str | Path, accounts_path: str | Path, out_dir: str | Path,
              workers: int = 1, policy_path: str | Path | None = None) -> RunSummary:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    policy = load_policy(policy_path)
    accounts = load_accounts(accounts_path)
    t0 = time.perf_counter()

    with open(calls_path, encoding="utf-8") as fh:
        calls, dead, n_ingested = ingest(fh, accounts)
    with open(out / "dead_letter.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for d in dead:
            fh.write(d.to_json() + "\n")

    store = VerdictStore(out / "auditor.db")
    try:
        done = store.seen(policy.version)
        keys = {(c.call_id, c.content_hash()) for c in calls}
        # dedupe within the batch and skip what's already stored for this policy version
        todo: dict[tuple[str, str], Call] = {}
        for c in calls:
            k = (c.call_id, c.content_hash())
            if k not in done:
                todo.setdefault(k, c)

        shards: list[list[Call]] = [[] for _ in range(max(1, workers))]
        for c in todo.values():
            shards[shard_of(c.call_id, len(shards))].append(c)

        pp = str(policy_path) if policy_path else None
        if workers <= 1:
            _worker_init(pp, str(accounts_path))
            results = _audit_shard(shards[0])
        else:
            with ProcessPoolExecutor(workers, initializer=_worker_init, initargs=(pp, str(accounts_path))) as ex:
                results = [r for shard_res in ex.map(_audit_shard, shards) for r in shard_res]

        new_rows = store.put_many(r.verdict for r in results)   # single writer
        present = store.seen(policy.version)
        missing = keys - present
        if missing:
            raise AssertionError(f"exactly-once violated: {len(missing)} audited calls have no stored verdict")
        store.export_jsonl(out / "verdicts.jsonl", policy.version, keys)
    finally:
        store.close()

    summary = RunSummary(policy.version, n_ingested, len(calls), len(dead), new_rows,
                         len(keys) - new_rows, workers, time.perf_counter() - t0, results)
    if not summary.conservation_ok():
        raise AssertionError(f"conservation violated: {summary.ingested} != {summary.audited} + {summary.dead_lettered}")
    return summary
