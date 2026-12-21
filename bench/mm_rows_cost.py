"""Time of every INT8 matmul of one decode step against the number of activation rows.

mm_int8 pads to 16 rows; wider passes (parallel answers x drafted tokens) need 32 or 64.
Runs all matmuls of the model (real shapes, random weights) in one CUDA graph for each
row padding, with the launch configs tuned at 16 rows. Attention, norms and sampling are
not included, so the ratios are a lower bound on the cost of a wider pass.

Usage: python bench/mm_rows_cost.py. Writes results/mm_rows_cost_qwen2.5-1.5b.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import speculative as sp  # noqa: E402
from engine.models import ROOT, gemv_problems, model_dir  # noqa: E402

MODEL = "Qwen2.5-1.5B-Instruct"


def main():
    layers = json.loads((model_dir(MODEL) / "config.json").read_text())["num_hidden_layers"]
    probs, _ = gemv_problems(MODEL)
    shapes = []
    for name in ("qkv", "o_proj", "gate_up", "down"):
        n, k, _, glu, *_ = probs[name]
        shapes.append((2 * n if glu else n, k))
    shapes = shapes * layers + [probs["lm_head"][:2]]
    ws = [(torch.randint(-127, 128, s, dtype=torch.int8, device="cuda"),
           torch.full((s[0], s[1] // 128), 1e-3, dtype=torch.float16, device="cuda")) for s in shapes]
    graphs, keep = {}, []
    for bm in (16, 32, 64):
        xs = {k: torch.randn(bm, k, device="cuda", dtype=torch.float16) for k in {s[1] for s in shapes}}
        outs = {s: torch.zeros(bm, s[0], device="cuda", dtype=torch.float32 if sp.MM_CONFIGS[s][1] > 1
                               else torch.float16) for s in set(shapes)}

        def step(bm=bm, xs=xs, outs=outs):
            for (n, k), (q, s) in zip(shapes, ws):
                bn, split, warps, stages = sp.MM_CONFIGS[(n, k)]
                o = outs[(n, k)]
                sp._mm_int8_kernel[(triton.cdiv(n, bn), split)](
                    xs[k], q, s, o, o, bm, n, k, k // split, BLOCK_N=bn, GROUP=128, SPLIT_K=split,
                    BM=bm, HAS_RES=False, num_warps=warps, num_stages=stages)
        step()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            step()
        graphs[bm] = g
        keep.append((xs, outs))
    res = {bm: [] for bm in graphs}
    t_end = time.perf_counter() + 2
    while time.perf_counter() < t_end:
        graphs[16].replay()
    for _ in range(5):  # interleaved, so clock drift hits every size
        for bm, g in graphs.items():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(60):
                g.replay()
            torch.cuda.synchronize()
            res[bm].append(round((time.perf_counter() - t0) / 60 * 1e3, 3))
    for bm, v in res.items():
        print(bm, "rows:", v, "ms")
    (ROOT / "results" / "mm_rows_cost_qwen2.5-1.5b.json").write_text(json.dumps(
        {"model": MODEL, "ms_per_step_by_rows": res}, indent=1))


if __name__ == "__main__":
    main()
