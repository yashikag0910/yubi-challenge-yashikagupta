"""Self-contained HTML report (no external assets, opens offline)."""
from __future__ import annotations

import html
import json
from pathlib import Path

CSS = """
:root{--bg:#fff;--fg:#1d1d1f;--mut:#6e6e73;--line:#e5e5ea;--bad:#c62828;--ok:#2e7d32;--warn:#b26a00}
@media (prefers-color-scheme:dark){:root{--bg:#121214;--fg:#f2f2f7;--mut:#a1a1a6;--line:#2c2c2e;--bad:#ef5350;--ok:#66bb6a;--warn:#ffb74d}}
body{background:var(--bg);color:var(--fg);font:14px/1.5 -apple-system,system-ui,Segoe UI,Roboto,sans-serif;max-width:1100px;margin:0 auto;padding:24px 16px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 8px}
.mut{color:var(--mut)}table{border-collapse:collapse;width:100%;margin:6px 0;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid var(--line);padding:5px 8px;text-align:right}th:first-child,td:first-child{text-align:left}
th{font-weight:600;color:var(--mut)}.wrap{overflow-x:auto}
.bad{color:var(--bad)}.ok{color:var(--ok)}.warn{color:var(--warn)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px}
.tile{border:1px solid var(--line);border-radius:8px;padding:10px 12px}.tile b{display:block;font-size:20px}
code{font-size:12px}
"""


def _f(x, pct=False) -> str:
    if x is None:
        return "–"
    return f"{x * 100:.1f}%" if pct else (f"{x:.2f}" if isinstance(x, float) else str(x))


def _cls(r) -> str:
    return "" if r is None else ("ok" if r >= 0.95 else "warn" if r >= 0.8 else "bad")


def _class_table(m: dict) -> str:
    rows = "".join(
        f"<tr><td>{c}</td><td>{v['support']}</td><td>{v['tp']}</td><td>{v['fp']}</td><td>{v['fn']}</td>"
        f"<td class='{_cls(v['precision'])}'>{_f(v['precision'], True)}</td>"
        f"<td class='{_cls(v['recall'])}'>{_f(v['recall'], True)}</td><td>{_f(v['f1'], True)}</td></tr>"
        for c, v in m["per_class"].items())
    return ("<div class='wrap'><table><tr><th>class</th><th>support</th><th>TP</th><th>FP</th><th>FN</th>"
            f"<th>precision</th><th>recall</th><th>F1</th></tr>{rows}</table></div>")


def _confusion(m: dict) -> str:
    """Rows = labelled truth, columns = predicted. Multi-label calls count in every (t, p) pair,
    so rows can sum to more than the call count. Off-diagonal non-zero cells are highlighted."""
    conf = m["confusion"]
    order = lambda k: (k == "none", int(k[1:]) if k != "none" else 0)    # noqa: E731
    labels = sorted(set(conf) | {p for row in conf.values() for p in row}, key=order)
    head = "".join(f"<th>{c}</th>" for c in labels)
    body = ""
    for t in labels:
        row = conf.get(t, {})
        cells = ""
        for p in labels:
            n = row.get(p, 0)
            cls = "" if not n else ("ok" if p == t else "bad")
            cells += f"<td class='{cls}'>{n or '·'}</td>"
        body += f"<tr><td>{t}</td>{cells}</tr>"
    return f"<div class='wrap'><table><tr><th>truth \\ predicted</th>{head}</tr>{body}</table></div>"


def _streaming(st: dict) -> str:
    if not st:
        return ""
    pt = st["per_turn_ms"]
    return (f"<p>In-call guard (streaming, one core, timed per turn): p50/p95/p99 "
            f"<b>{pt['p50']:.3f} / {pt['p95']:.3f} / {pt['p99']:.3f} ms</b> · {st['turns_per_s_per_core']:.0f} turns/s/core "
            f"vs peak {st['peak_turns_per_s']:.0f} turns/s → {st['cores_needed_at_peak']} core(s) · "
            f"guard = batch on {st['guard_matches_batch']} calls</p>")


def _cost(lc: dict) -> str:
    if not lc:
        return ""
    a = lc["assumptions"]
    return (f"<table><tr><th>T4 LLM judge (off by default)</th><th>calls sent</th><th>$/call</th><th>$/day @100k calls</th></tr>"
            f"<tr><td>only T3 uncertain band (needs_review)</td><td>{_f(lc['review_rate'], True)}</td>"
            f"<td>{lc['usd_per_call_review_band']:.5f}</td><td>{lc['usd_per_day_review_band']:.2f}</td></tr>"
            f"<tr><td>every transcript to the LLM</td><td>100%</td><td>{lc['usd_per_call_all_to_llm']:.5f}</td>"
            f"<td>{lc['usd_per_day_all_to_llm']:.2f}</td></tr></table>"
            f"<p class='mut'>Assumptions (policy.yaml, not quotes): ${a['usd_per_mtok_input']}/M input, "
            f"${a['usd_per_mtok_output']}/M output, {a['prompt_overhead_tokens']} prompt tokens, "
            f"{a['output_tokens']} output tokens, {a['chars_per_token']} chars/token, {a['context_turns']} context turns.</p>")


def render(metrics: dict, examples: list[dict], path: str | Path) -> None:
    q, run, lat = metrics["quality"], metrics["run"], metrics["latency"]
    tiles = [
        ("calls ingested", run["ingested"]), ("audited", run["audited"]), ("dead-lettered", run["dead_lettered"]),
        ("conservation", "OK" if run["conservation_ok"] else "BROKEN"),
        ("call-level recall", _f(q["all"]["call_level"]["recall"], True)),
        ("call-level precision", _f(q["all"]["call_level"]["precision"], True)),
        ("p95 ms / call", f"{lat['per_call_ms']['p95']:.2f}"),
        ("p95 ms / turn (live)", f"{metrics['streaming']['per_turn_ms']['p95']:.2f}" if metrics.get("streaming") else "–"),
        ("policy", run["policy_version"]),
    ]
    tiles_html = "".join(f"<div class='tile'><span class='mut'>{k}</span><b>{html.escape(str(v))}</b></div>"
                         for k, v in tiles)
    traps = "".join(f"<tr><td>{html.escape(k)}</td><td>{v['n']}</td><td class='{'bad' if v['fp'] else 'ok'}'>{v['fp']}</td></tr>"
                    for k, v in q["all"]["trap_false_positive"].items())
    slices = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{v['n_calls']}</td>"
        f"<td class='{_cls(v['call_level']['precision'])}'>{_f(v['call_level']['precision'], True)}</td>"
        f"<td class='{_cls(v['call_level']['recall'])}'>{_f(v['call_level']['recall'], True)}</td>"
        f"<td style='text-align:left'>{html.escape(', '.join(f'{c} {r:.0%}' for c, r in sorted(v['recall_by_class'].items(), key=lambda x: x[1])[:3]))}</td></tr>"
        for k, v in q.get("slices", {}).items())
    bench = "".join(f"<tr><td>{b['workers']}</td><td>{b['calls_per_s']:.0f}</td><td>{b['wall_s']:.2f}</td></tr>"
                    for b in metrics.get("bench", []))
    ex = "".join(
        f"<tr><td><code>{html.escape(e['call_id'])}</code></td><td>{e['verdict']}</td><td>{e['violation']}</td>"
        f"<td>{e['turn_idx']}</td><td style='text-align:left'>{html.escape(e['evidence'])}</td></tr>" for e in examples)
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Compliance Audit Report</title>
<style>{CSS}</style></head><body>
<h1>Compliance audit report</h1>
<p class="mut">seed {metrics['env']['seed']} · {run['audited']} calls · policy <code>{run['policy_version']}</code> ·
verdicts sha256 <code>{metrics['verdicts_sha256'][:16]}…</code></p>
<div class="grid">{tiles_html}</div>
<h2>Per-class quality: train families</h2>{_class_table(q['train'])}
<h2>Per-class quality: held-out families (never used for tuning)</h2>{_class_table(q['held_out'])}
<h2>Confusion matrix: all calls (rows truth, columns predicted)</h2>{_confusion(q['all'])}
<h2>Slices (call level)</h2>
<div class="wrap"><table><tr><th>slice</th><th>calls</th><th>precision</th><th>recall</th><th style="text-align:left">weakest classes (recall)</th></tr>{slices}</table></div>
<h2>Adversarial traps (should be 0 false positives)</h2>
<table><tr><th>trap</th><th>calls</th><th>false positives</th></tr>{traps}</table>
<h2>Latency and throughput</h2>
<p class="mut">per call p50/p95/p99: {lat['per_call_ms']['p50']:.2f} / {lat['per_call_ms']['p95']:.2f} / {lat['per_call_ms']['p99']:.2f} ms ·
amortized per turn p95: {lat['per_turn_ms']['p95']:.3f} ms</p>
<table><tr><th>workers</th><th>calls/s</th><th>wall s</th></tr>{bench}</table>
<p class="mut">{html.escape(metrics.get('capacity', {}).get('note', ''))}</p>
{_streaming(metrics.get('streaming', {}))}
<h2>LLM-judge cost estimate</h2>{_cost(metrics.get('llm_cost', {}))}
<h2>Sample findings</h2>
<div class="wrap"><table><tr><th>call</th><th>verdict</th><th>class</th><th>turn</th><th style="text-align:left">evidence</th></tr>{ex}</table></div>
<h2>Environment</h2><pre class="mut">{html.escape(json.dumps(metrics['env'], indent=2))}</pre>
</body></html>"""
    Path(path).write_text(doc, encoding="utf-8")
