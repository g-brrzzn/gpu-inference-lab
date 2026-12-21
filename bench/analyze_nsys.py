"""Break decode tokens into kernel time, intra-token gaps and inter-token idle time.

Input: an Nsight Systems capture exported to SQLite, taken with
  nsys profile --trace=cuda --cuda-graph-trace=node ...
of a runtime that launches CUDA graphs for decode (llama.cpp does).

A token may span several graph launches: llama.cpp b13554 splits the Qwen2.5-0.5B
decode graph in two (see docs/FINDINGS.md, F7). Launches are grouped into tokens by
their graphId cycle: the graph that follows the longest idle period starts a token.
Kernels share the correlationId of the cudaGraphLaunch that ran them.

Per token:
  span     first kernel start -> last kernel end
  busy     sum of kernel durations
  gaps     span - busy: GPU idle *inside* the token (between dependent kernels and
           between the token's graphs); what fusion / a persistent kernel removes
  period   first kernel of this token -> first kernel of the next token
  idle     period - span: GPU idle *between* tokens (logits copy to host, CPU
           sampling, graph update, next launch)

Usage:
  python bench/analyze_nsys.py <capture.sqlite> [--name tag] [--weights-bytes N] [--last K]
Writes results/nsys_<tag>.json.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FAMILIES = [
    ("mul_mat_vec", "matvec (weights x activation)"),
    ("mul_mat_q", "matmul quantized (mmq)"),
    ("flash_attn", "attention (flash)"),
    ("soft_max", "softmax"),
    ("rms_norm", "rms_norm"),
    ("rope", "rope"),
    ("quantize", "quantize activations"),
    ("set_rows", "kv cache write"),
    ("cpy", "copy"),
    ("get_rows", "get_rows"),
    ("bin_bcast", "elementwise (add/mul)"),
    ("silu", "silu / swiglu"),
    ("glu", "silu / swiglu"),
    ("argmax", "argmax"),
]


def kernel_family(name: str) -> str:
    n = name.lower()
    return next((fam for key, fam in FAMILIES if key in n), name[:40])


def load(db: str):
    c = sqlite3.connect(db)
    names = dict(c.execute("select id, value from StringIds"))
    launches = c.execute(
        "select r.correlationId from CUPTI_ACTIVITY_KIND_RUNTIME r "
        "join StringIds s on s.id = r.nameId where s.value like 'cudaGraphLaunch%' "
        "order by r.start").fetchall()
    order = [cid for (cid,) in launches]
    by_corr = defaultdict(list)
    for cid, start, end, short, gid, gx in c.execute(
            "select correlationId, start, end, shortName, graphId, gridX "
            "from CUPTI_ACTIVITY_KIND_KERNEL where graphId is not null"):
        by_corr[cid].append((start, end, names[short], gid, gx))
    graphs = [sorted(by_corr[cid]) for cid in order if by_corr.get(cid)]
    memcpy = c.execute("select start, end, bytes, copyKind from CUPTI_ACTIVITY_KIND_MEMCPY").fetchall()
    return graphs, memcpy


def group_tokens(graphs):
    """Group consecutive graph launches into tokens using the graphId cycle."""
    idle_by_gid = defaultdict(list)
    for prev, cur in zip(graphs, graphs[1:]):
        idle_by_gid[cur[0][3]].append(cur[0][0] - prev[-1][1])
    start_gid = max(idle_by_gid, key=lambda g: st.median(idle_by_gid[g]))
    tokens, cur = [], []
    for g in graphs:
        if g[0][3] == start_gid and cur:
            tokens.append(cur)
            cur = []
        cur.extend(g)
    if cur:
        tokens.append(cur)
    graphs_per_token = len({g[0][3] for g in graphs[-20:]})
    return tokens, graphs_per_token


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("--name", default="capture")
    ap.add_argument("--weights-bytes", type=int, default=0,
                    help="bytes of weights read per token, to report effective bandwidth")
    ap.add_argument("--last", type=int, default=48, help="analyse the last K tokens")
    args = ap.parse_args()

    graphs, memcpy = load(args.db)
    tokens, gpt = group_tokens(graphs)
    tokens = tokens[-(args.last + 1):]

    per_tok = []
    fam_time, fam_count = defaultdict(float), defaultdict(int)
    mv_shape = defaultdict(list)
    for i, ks in enumerate(tokens[:-1]):
        ks.sort()
        t0, t1 = ks[0][0], max(k[1] for k in ks)
        nxt = tokens[i + 1][0][0]
        busy = sum(e - s for s, e, *_ in ks)
        cp = [m for m in memcpy if t1 <= m[0] < nxt]
        per_tok.append({"kernels": len(ks), "span": t1 - t0, "busy": busy, "gaps": t1 - t0 - busy,
                        "period": nxt - t0, "idle": nxt - t1,
                        "memcpy_in_idle": sum(m[1] - m[0] for m in cp),
                        "memcpy_bytes": sum(m[2] for m in cp)})
        for s, e, n, _, gx in ks:
            f = kernel_family(n)
            fam_time[f] += e - s
            fam_count[f] += 1
            if f.startswith("matvec"):
                mv_shape[gx].append(e - s)

    n = len(per_tok)
    med = {k: st.median(p[k] for p in per_tok) for k in per_tok[0]}
    us = {k: med[k] / 1e3 for k in ("period", "span", "busy", "gaps", "idle", "memcpy_in_idle")}
    P = us["period"]
    print(f"{n} tokens, {gpt} graph launches per token (medians per token)")
    print(f"  kernels/token  {med['kernels']:.0f}")
    for k in ("period", "span", "busy", "gaps", "idle"):
        print(f"  {k:<7} {us[k]:8.1f} us  ({100 * us[k] / P:5.1f}% of period)")
    print(f"  memcpy during idle: {us['memcpy_in_idle']:.1f} us, {med['memcpy_bytes'] / 1024:.0f} KiB")
    print(f"  => {1e6 / P:.0f} tok/s at the median period")

    total_busy = sum(fam_time.values())
    rows = []
    print(f"\n{'kernel family':<32} {'/token':>7} {'us/token':>9} {'mean us':>8} {'% busy':>7}")
    for f in sorted(fam_time, key=fam_time.get, reverse=True):
        per, t = fam_count[f] / n, fam_time[f] / n / 1e3
        rows.append({"family": f, "kernels_per_token": round(per, 1), "us_per_token": round(t, 1),
                     "mean_us": round(t / per, 2), "pct_of_busy": round(100 * fam_time[f] / total_busy, 1)})
        print(f"{f:<32} {per:7.1f} {t:9.1f} {t / per:8.2f} {100 * fam_time[f] / total_busy:7.1f}")

    shapes = []
    print(f"\n{'matvec gridX':>12} {'/token':>7} {'mean us':>8} {'us/token':>9}")
    for gx in sorted(mv_shape, key=lambda g: -sum(mv_shape[g])):
        v = mv_shape[gx]
        shapes.append({"gridX": gx, "per_token": round(len(v) / n, 1),
                       "mean_us": round(st.mean(v) / 1e3, 2), "us_per_token": round(sum(v) / n / 1e3, 1)})
        print(f"{gx:>12} {len(v) / n:7.1f} {st.mean(v) / 1e3:8.2f} {sum(v) / n / 1e3:9.1f}")

    result = {"capture": Path(args.db).name, "tokens": n, "graphs_per_token": gpt,
              "kernels_per_token": med["kernels"],
              "median_us": {k: round(v, 1) for k, v in us.items()},
              "memcpy_bytes_per_token": med["memcpy_bytes"],
              "tok_s_at_median_period": round(1e6 / P, 1),
              "families": rows, "matvec_by_grid": shapes}
    if args.weights_bytes:
        mv_us = sum(s["us_per_token"] for s in shapes)
        gbps = args.weights_bytes / (mv_us * 1e-6) / 1e9
        result["matvec_effective_gbps"] = round(gbps, 1)
        print(f"\nall matvec: {mv_us:.0f} us/token for {args.weights_bytes / 2**20:.0f} MiB => {gbps:.0f} GB/s")
    out = ROOT / "results" / f"nsys_{args.name}.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
