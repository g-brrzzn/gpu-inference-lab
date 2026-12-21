"""How much does it cost to push k tokens through the weights instead of 1?

At batch 1 decode reads every weight once per token and the arithmetic units idle. If k
tokens share one weight read (speculative decoding verifies k drafted tokens this way),
the time per step should stay near the one-token time until the work becomes compute
bound. This measures that curve with cuBLAS FP16 matmuls on the model's real weight
shapes (all layers + LM head, weights larger than L2, inside a CUDA graph), as the
headroom any multi-token scheme has on this GPU.

Usage: python bench/multi_token_cost.py [--model NAME]
Writes results/multi_token_cost{suffix}.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.models import DEFAULT_MODEL, ROOT, gemv_problems, model_dir, result_suffix  # noqa: E402

KS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()
    cfg = json.loads((model_dir(args.model) / "config.json").read_text())
    layers = cfg["num_hidden_layers"]
    probs, _ = gemv_problems(args.model)
    shapes = []  # (rows, K) of each weight matrix read per token
    for name in ["qkv", "o_proj", "gate_up", "down"]:
        n, k, _, glu, *_ = probs[name]
        shapes += [((2 * n if glu else n), k)] * layers
    n, k, *_ = probs["lm_head"]
    shapes.append((n, k))
    dev, dt = "cuda", torch.float16
    ws = [torch.randn(r, c, device=dev, dtype=dt) * 0.02 for r, c in shapes]
    wbytes = sum(w.numel() * 2 for w in ws)
    print(f"{args.model}: {len(ws)} matrices, {wbytes / 1e6:.0f} MB")

    rows = []
    for kk in KS:
        xs = {c: torch.randn(kk, c, device=dev, dtype=dt) for _, c in shapes}
        outs = [torch.empty(kk, r, device=dev, dtype=dt) for r, _ in shapes]

        def step():
            for w, o in zip(ws, outs):
                torch.matmul(xs[w.shape[1]], w.t(), out=o)

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                step()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            step()
        t_end = time.perf_counter() + 1.5  # clock ramp-up (F17)
        while time.perf_counter() < t_end:
            g.replay()
        torch.cuda.synchronize()
        times = []
        for _ in range(7):
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record()
            for _ in range(20):
                g.replay()
            e1.record()
            torch.cuda.synchronize()
            times.append(e0.elapsed_time(e1) / 20 * 1e3)
        us = sorted(times)[len(times) // 2]
        rows.append({"k": kk, "us_per_step": round(us, 1), "gbps": round(wbytes / us / 1e3, 1)})
        print(f"k={kk:3d}  {us:8.1f} us/step  {wbytes / us / 1e3:6.1f} GB/s  x{us / rows[0]['us_per_step']:.2f}")
        del g, outs, xs
    for r in rows:
        r["time_vs_k1"] = round(r["us_per_step"] / rows[0]["us_per_step"], 3)
        r["tokens_per_weight_time"] = round(r["k"] / r["time_vs_k1"], 2)
    out = ROOT / "results" / f"multi_token_cost{result_suffix(args.model)}.json"
    out.write_text(json.dumps({"model": args.model, "dtype": "fp16", "kernel": "cuBLAS via torch.matmul, CUDA graph",
                               "weight_mb": round(wbytes / 1e6, 1), "rows": rows}, indent=2))
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
