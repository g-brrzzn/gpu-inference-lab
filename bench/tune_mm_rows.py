"""Launch-config sweep of the INT8 multi-row matmul at a wider row padding (32 or 64).

engine/mm_int8_configs.json was tuned with 16 rows; this sweeps a reduced grid at
--rows on the model's shapes, over >= 64 MB of distinct weights inside a CUDA graph.
The 16-row config is included, so the table shows what retuning buys.

Usage: python bench/tune_mm_rows.py --rows 32 [--model NAME]
Writes engine/mm_int8_configs_r{rows}.json (merged) and results/tune_mm_rows{rows}{suffix}.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import torch
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import speculative as sp  # noqa: E402
from engine.models import ROOT, gemv_problems, model_dir, result_suffix  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=32)
    ap.add_argument("--shapes", default="gate_up,down,lm_head,qkv,o_proj")
    ap.add_argument("--model", default="Qwen2.5-1.5B-Instruct")
    args = ap.parse_args()
    R = args.rows
    layers = json.loads((model_dir(args.model) / "config.json").read_text())["num_hidden_layers"]
    probs, _ = gemv_problems(args.model)
    f = ROOT / "engine" / f"mm_int8_configs_r{R}.json"
    configs = json.loads(f.read_text()) if f.exists() else {}
    rep, total = {}, {"old": 0.0, "best": 0.0}
    gpu_s = 0.0
    out = ROOT / "results" / f"tune_mm_rows{R}{result_suffix(args.model)}.json"
    if out.exists():
        rep = json.loads(out.read_text())["shapes"]
    for name in args.shapes.split(","):
        n, k, _, glu, *_ = probs[name]
        N = 2 * n if glu else n
        copies = int(64e6 // (N * k)) + 1
        qs = [torch.randint(-127, 128, (N, k), dtype=torch.int8, device="cuda") for _ in range(copies)]
        s = torch.full((N, k // 128), 1e-3, dtype=torch.float16, device="cuda")
        x = torch.randn(R, k, device="cuda", dtype=torch.float16)
        old = sp.MM_CONFIGS[(N, k)]
        grid = [c for c in itertools.product((16, 32, 64, 128), (1, 2, 4) if N < 4096 else (1,), (4, 8), (2, 3))
                if (k // 128) % c[1] == 0 and not (N > 4096 and c[0] == 16)]
        res = []
        for cfg in [old, *[c for c in grid if c != old]]:
            bn, split, warps, stages = cfg
            o = torch.zeros(R, N, device="cuda", dtype=torch.float32 if split > 1 else torch.float16)

            def fn(o=o, bn=bn, split=split, warps=warps, stages=stages):
                for q in qs:
                    if split > 1:  # what a split costs in _lin: fp32 buffer set up, then cast
                        o.zero_()
                    sp._mm_int8_kernel[(triton.cdiv(N, bn), split)](
                        x, q, s, o, o, R, N, k, k // split, BLOCK_N=bn, GROUP=128, SPLIT_K=split, BM=R,
                        HAS_RES=False, num_warps=warps, num_stages=stages)
                    if split > 1:
                        o.to(torch.float16)
            try:
                fn()
            except Exception as e:  # noqa: BLE001 (register limits)
                print("  failed", name, cfg, str(e)[:60])
                continue
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < 0.25:  # clocks fall while the CPU compiles (F17)
                g.replay()
            torch.cuda.synchronize()
            ts = []
            for _ in range(5):
                t1 = time.perf_counter()
                for _ in range(20):
                    g.replay()
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t1) / 20 / copies * 1e6)
            gpu_s += time.perf_counter() - t0
            res.append((round(sorted(ts)[2], 2), cfg))
        old_us = res[0][0]
        res.sort()
        configs[f"{N},{k}"] = res[0][1]
        rep[name] = {"N": N, "K": k, "us_with_16_row_config": old_us, "top3": res[:3]}
        print(name, "16-row config", old_us, "us; best", res[:2], flush=True)
        f.write_text(json.dumps(configs, indent=1))
    for name, r in rep.items():
        reps = 1 if name == "lm_head" else layers
        total["old"] += reps * r["us_with_16_row_config"] / 1e3
        total["best"] += reps * r["top3"][0][0] / 1e3
    total = {a: round(b, 3) for a, b in total.items()}
    print("all matmuls of a step, ms:", total, "GPU seconds:", round(gpu_s))
    out.write_text(
        json.dumps({"model": args.model, "rows": R, "ms_per_step": total, "shapes": rep}, indent=1))


if __name__ == "__main__":
    main()
