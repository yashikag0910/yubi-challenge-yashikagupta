"""Defense demos.

  auditor diff         change one policy knob, replay the same calls, list exactly which verdicts move
  auditor invariants   prove the 7 invariants live on a fresh dataset, one check per line
"""
from __future__ import annotations

import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import yaml

from .aggregate import aggregate
from .datagen.generator import generate
from .detectors import build_chain
from .pipeline import audit_call, identifier_index, ingest, load_accounts, run_audit
from .policy import DEFAULT_POLICY_PATH, load_policy
from .schema import AccountContext, Finding, Severity, Speaker, Verdict, ViolationType


# ---------------------------------------------------------------- diff

def apply_overrides(raw: dict, sets: list[str]) -> dict:
    """`a.b.c=value` with value parsed as YAML (so 21, false, [x, y] all work). Unknown keys are
    an error: a typo must not silently produce a 'no change' diff."""
    out = json.loads(json.dumps(raw))
    for s in sets:
        key, _, val = s.partition("=")
        if not _:
            raise SystemExit(f"--set expects key=value, got {s!r}")
        *path, leaf = key.split(".")
        node = out
        for k in path:
            if not isinstance(node, dict) or k not in node:
                raise SystemExit(f"--set: unknown policy key {key!r}")
            node = node[k]
        if leaf not in node:
            raise SystemExit(f"--set: unknown policy key {key!r}")
        node[leaf] = yaml.safe_load(val)
    return out


def _load_verdicts(path: Path) -> dict[str, dict]:
    with open(path, encoding="utf-8") as fh:
        return {v["call_id"]: v for v in map(json.loads, fh)}


def diff(calls: Path, accounts: Path, out: Path, sets: list[str], policy: str | None = None,
         workers: int = 4) -> dict:
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    pa = Path(policy or DEFAULT_POLICY_PATH)
    raw = yaml.safe_load(pa.read_text(encoding="utf-8"))
    shutil.copyfile(pa, out / "policy_a.yaml")
    (out / "policy_b.yaml").write_text(
        f"# policy_a.yaml with: {'; '.join(sets)}\n" + yaml.safe_dump(apply_overrides(raw, sets), sort_keys=False,
                                                                       allow_unicode=True), encoding="utf-8")
    sa = run_audit(calls, accounts, out / "a", workers=workers, policy_path=out / "policy_a.yaml")
    sb = run_audit(calls, accounts, out / "b", workers=workers, policy_path=out / "policy_b.yaml")
    va, vb = _load_verdicts(out / "a" / "verdicts.jsonl"), _load_verdicts(out / "b" / "verdicts.jsonl")
    assert va.keys() == vb.keys(), "same input must audit the same calls"

    transitions: Counter = Counter()
    added: Counter = Counter()
    removed: Counter = Counter()
    changes = []
    for cid in sorted(va):
        a, b = va[cid], vb[cid]
        ca = {f["violation"] for f in a["findings"]}
        cb = {f["violation"] for f in b["findings"]}
        if a["verdict"] == b["verdict"] and ca == cb:
            continue
        transitions[f"{a['verdict']} -> {b['verdict']}"] += 1
        for c in cb - ca:
            added[c] += 1
        for c in ca - cb:
            removed[c] += 1
        changes.append({"call_id": cid, "verdict_a": a["verdict"], "verdict_b": b["verdict"],
                        "added": sorted(cb - ca), "removed": sorted(ca - cb),
                        "evidence": [f for f in b["findings"] if f["violation"] in cb - ca]
                        + [f for f in a["findings"] if f["violation"] in ca - cb]})
    with open(out / "changes.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for c in changes:
            fh.write(json.dumps(c, sort_keys=True, ensure_ascii=False) + "\n")
    summary = {"set": sets, "policy_a": sa.policy_version, "policy_b": sb.policy_version,
               "calls": sa.audited, "changed": len(changes), "transitions": dict(sorted(transitions.items())),
               "added_by_class": dict(sorted(added.items())), "removed_by_class": dict(sorted(removed.items())),
               "changes": str(out / "changes.jsonl")}
    (out / "diff.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def print_diff(s: dict) -> None:
    print(f"policy {s['policy_a']} -> {s['policy_b']}  ({'; '.join(s['set'])})")
    print(f"{s['changed']} of {s['calls']} calls changed")
    for k, v in s["transitions"].items():
        print(f"  {k:<26}{v:>6}")
    if s["added_by_class"]:
        print("  findings added:   " + ", ".join(f"{k} +{v}" for k, v in s["added_by_class"].items()))
    if s["removed_by_class"]:
        print("  findings removed: " + ", ".join(f"{k} -{v}" for k, v in s["removed_by_class"].items()))
    print(f"  per-call detail -> {s['changes']}")


# ---------------------------------------------------------------- invariants

class _Boom:
    name, tier = "boom", 0

    def check(self, call, ctx):
        raise RuntimeError("injected failure")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def invariants(out: Path, n: int = 600, seed: int = 11) -> list[tuple[str, bool, str]]:
    shutil.rmtree(out, ignore_errors=True)
    data = out / "data"
    generate(data, n=n, seed=seed)
    calls_p, acc_p = data / "transcripts.jsonl", data / "accounts.jsonl"
    rows: list[tuple[str, bool, str]] = []

    s1 = run_audit(calls_p, acc_p, out / "w1", workers=1)
    rows.append(("conservation", s1.conservation_ok(),
                 f"ingested {s1.ingested} = audited {s1.audited} + dead-lettered {s1.dead_lettered}"))

    again = run_audit(calls_p, acc_p, out / "w1", workers=1)
    dup = data / "dup.jsonl"
    lines = calls_p.read_text(encoding="utf-8").splitlines(keepends=True)
    dup.write_text("".join(lines + lines[:100]), encoding="utf-8")         # 100 calls delivered twice
    d = run_audit(dup, acc_p, out / "dup", workers=2)
    rows.append(("exactly-once", again.new_verdicts == 0 and d.new_verdicts == s1.new_verdicts,
                 f"re-run added {again.new_verdicts} rows; input with 100 duplicates stored {d.new_verdicts} "
                 f"(= {s1.new_verdicts})"))

    shuf = data / "shuffled.jsonl"
    random.Random(1).shuffle(lines)
    shuf.write_text("".join(lines), encoding="utf-8")
    s4 = run_audit(shuf, acc_p, out / "w4", workers=4)
    h1, h4 = _sha(out / "w1" / "verdicts.jsonl"), _sha(out / "w4" / "verdicts.jsonl")
    rows.append(("determinism", h1 == h4 and s4.audited == s1.audited,
                 f"1 worker vs 4 workers + shuffled input: sha256 {h1[:12]} {'==' if h1 == h4 else '!='} {h4[:12]}"))

    policy = load_policy()
    accounts = load_accounts(acc_p)
    index = identifier_index(accounts)
    with open(calls_p, encoding="utf-8") as fh:
        calls, _, _ = ingest(fh, accounts)
    chain = [*build_chain(policy), _Boom()]
    sample = calls[:200]
    vs = [audit_call(c, AccountContext(accounts[c.account_id], index), chain, policy).verdict for c in sample]
    worst = Counter(v.verdict.name for v in vs)
    rows.append(("fail-closed", all(v.verdict >= Verdict.UNVERIFIED for v in vs),
                 f"injected crashing detector on {len(sample)} calls -> {dict(worst)}, 0 PASS"))

    verdicts = list(_load_verdicts(out / "w1" / "verdicts.jsonl").values())
    pool = [Finding(**{**f, "severity": Severity[f["severity"]]}) for v in verdicts for f in v["findings"]]
    rng = random.Random(seed)
    ok = True
    for _ in range(2000):
        a = rng.sample(pool, rng.randint(0, 3))
        b = rng.sample(pool, rng.randint(0, 3))
        ea, eb = ["e"] if rng.random() < .2 else [], ["e"] if rng.random() < .2 else []
        ok &= aggregate(a + b, ea + eb) >= max(aggregate(a, ea), aggregate(b, eb))
    rows.append(("monotonic severity", ok, "2000 random finding/error sets: adding evidence never lowers a verdict"))

    by_id = {c.call_id: c for c in calls}
    bad = 0
    n_f = 0
    for v in verdicts:
        c = by_id[v["call_id"]]
        for f in v["findings"]:
            n_f += 1
            t = c.turns[f["turn_idx"]] if 0 <= f["turn_idx"] < len(c.turns) else None
            s, e = f["span"]
            bad += not (t and t.speaker is Speaker.AGENT and 0 <= s <= e <= len(t.text) and (e > s or not t.text)
                        and f["violation"] in {x.value for x in ViolationType})
    rows.append(("evidence validity", bad == 0, f"{n_f} findings, {bad} point outside an agent turn's text"))

    trace = sum(v["policy_version"] == policy.version and v["transcript_hash"] == by_id[v["call_id"]].content_hash()
                for v in verdicts)
    rows.append(("traceability", trace == len(verdicts),
                 f"{trace}/{len(verdicts)} verdicts carry policy {policy.version} + matching transcript hash"))
    return rows


def print_invariants(rows: list[tuple[str, bool, str]]) -> bool:
    for name, ok, detail in rows:
        print(f"{'✓' if ok else '✗'} {name:<20}{detail}")
    good = all(ok for _, ok, _ in rows)
    print(f"{sum(ok for _, ok, _ in rows)}/{len(rows)} invariants hold")
    return good
