"""Correctness and launch-config sweep for engine.speculative.mm_int8 (INT8 weights x a
few activation rows), on a model's matmul shapes.

Each shape is timed over enough distinct weight copies (>= 64 MB) that every call reads
from DRAM, inside a CUDA graph, after a clock warm-up. Reports GB/s of weight bytes and
the best config per shape; merges them into engine/mm_int8_configs.json.

Usage: python bench/tune_mm_int8.py [--model NAME] [--m 8]
Writes results/tune_mm_int8{suffix}.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.models import DEFAULT_MODEL, ROOT, gemv_problems, result_suffix  # noqa: E402
from engine.speculative import mm_int8  # noqa: E402
from engine.triton_kernels import dequantize_int8, quantize_int8  # noqa: E402

CFG_FILE = ROOT / "engine" / "mm_int8_configs.json"


def time_graph(fn, reps=20):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    t_end = time.perf_counter() + 0.3
    while time.perf_counter() < t_end:
        g.replay()
    ts = []
    for _ in range(5):
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        for _ in range(reps):
            g.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) / reps * 1e3)
    return sorted(ts)[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--m", type=int, default=8)
    args = ap.parse_args()
    probs, _ = gemv_problems(args.model)
    shapes = {}
    for name in ["qkv", "o_proj", "gate_up", "down", "lm_head"]:
        n, k, _, glu, *_ = probs[name]
        shapes[name] = ((2 * n if glu else n), k)
    t_end = time.perf_counter() + 1.5
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    while time.perf_counter() < t_end:
        a @ a
    del a
    configs = json.loads(CFG_FILE.read_text()) if CFG_FILE.exists() else {}
    report = {"model": args.model, "m": args.m, "shapes": {}}
    for name, (N, K) in shapes.items():
        w = torch.randn(N, K, device="cuda", dtype=torch.float16) * 0.02
        q, s = quantize_int8(w)
        copies = max(1, int(64e6 // (N * K)) + 1)
        qs = [(q.clone(), s.clone()) for _ in range(copies)]
        x = torch.randn(args.m, K, device="cuda", dtype=torch.float16)
        ref = x.float() @ dequantize_int8(q, s).t()
        mb = (N * K + s.numel() * 2) / 1e6
        results = []
        for bn, split, warps, stages in itertools.product([16, 32, 64], [1, 2, 4, 8], [4, 8], [2, 3, 4]):
            if K % (128 * split):
                continue
            cfg = (bn, split, warps, stages)
            outs = [torch.zeros(args.m, N, device="cuda", dtype=torch.float32 if split > 1 else torch.float16)
                    for _ in qs]
            try:
                y = mm_int8(x, q, s, torch.zeros(args.m, N, device="cuda") if split > 1 else None, cfg)
                err = ((y.float() - ref).abs().max() / ref.abs().max()).item()
                assert err < 2e-3, err

                def fn():
                    for (qq, ss), o in zip(qs, outs):
                        if split > 1:
                            o.zero_()
                        mm_int8(x, qq, ss, o if split > 1 else None, cfg)
                us = time_graph(fn) / len(qs)
            except Exception as e:  # noqa: BLE001 (resource limits on some configs)
                print(f"  {name} {cfg} failed: {str(e)[:80]}")
                continue
            results.append({"us": round(us, 2), "gbps": round(mb / us * 1e3), "config": cfg, "max_rel_err": err})
        results.sort(key=lambda r: r["us"])
        best = results[0]
        configs[f"{N},{K}"] = best["config"]
        report["shapes"][name] = {"N": N, "K": K, "mb": round(mb, 2), "top5": results[:5]}
        print(f"{name:8s} N={N:6d} K={K:5d}  best {best['us']:8.2f} us  {best['gbps']} GB/s  {best['config']}", flush=True)
        del qs, w, q, s
        torch.cuda.empty_cache()
    CFG_FILE.write_text(json.dumps(configs, indent=1))
    out = ROOT / "results" / f"tune_mm_int8{result_suffix(args.model)}.json"
    out.write_text(json.dumps(report, indent=2))
    print("wrote", out.relative_to(ROOT), "and", CFG_FILE.relative_to(ROOT))


if __name__ == "__main__":
    main()
