"""Batch-1 GEMV per Qwen2.5-0.5B weight shape: Triton FP16, Triton INT8 (group-128
scales) and cuBLAS FP16.

Each variant is replayed inside a CUDA graph (like the engine) and timed with CUDA
events. Weights are allocated fresh per shape and the L2 is flushed between calls by
cycling through several weight copies whose total is far larger than L2 (4 MiB), so
every call streams from DRAM.

Writes results/gemv_shapes.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import triton_kernels as tk  # noqa: E402

from roofline import achievable_gbps  # noqa: E402

# name: (rows N, cols K, glu, norm)
SHAPES = {
    "qkv 1152x896 (+norm)": (1152, 896, False, True),
    "o_proj 896x896": (896, 896, False, False),
    "gate_up 2x4864x896 (+norm, glu)": (4864, 896, True, True),
    "down 896x4864": (896, 4864, False, False),
    "lm_head 151936x896 (+norm)": (151936, 896, False, True),
}


def time_graph(fn, iters: int) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    # Best of several short batches: other processes share this GPU (desktop, browser)
    # and only ever make a batch slower, so the minimum is the least-disturbed estimate.
    best = float("inf")
    for _ in range(10):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            g.replay()
        e.record()
        e.synchronize()
        best = min(best, s.elapsed_time(e) * 1e3 / iters)
    return best


def main() -> None:
    gbps_peak = achievable_gbps()
    torch.manual_seed(0)
    res = {}
    print(f"{'shape':<34} {'MB':>7} {'triton us':>10} {'GB/s':>6} {'cuBLAS us':>10} {'GB/s':>6}"
          f" {'int8 MB':>8} {'int8 us':>8} {'GB/s':>6} {'vs fp16':>8}")
    for name, (N, K, glu, norm) in SHAPES.items():
        rows = 2 * N if glu else N
        nbytes = rows * K * 2
        copies = max(1, (64 * 2**20) // nbytes + 1)  # > 64 MiB of weights in rotation
        ws = [(torch.randn(rows, K, device="cuda") * 0.02).half() for _ in range(copies)]
        x = torch.randn(K, device="cuda").half()
        nw = torch.rand(K, device="cuda").half()
        y = torch.empty(N, device="cuda", dtype=torch.float16)
        yb = torch.empty(1, rows, device="cuda", dtype=torch.float16)

        def run_triton():
            for w in ws:
                tk.gemv(w, x, y, norm_w=nw if norm else None, glu=glu)

        def run_cublas():
            for w in ws:
                torch.matmul(x.view(1, K), w.t(), out=yb)

        t_us = time_graph(run_triton, 5) / copies
        c_us = time_graph(run_cublas, 5) / copies
        cfg16 = tk._configs.get(tk.gemv_key(N, K, norm, glu, False), tk._DEFAULT_CONFIG)

        qs = [tk.quantize_int8(w) for w in ws]
        qbytes = qs[0][0].numel() + qs[0][1].numel() * 2

        def run_int8():
            for q, s in qs:
                tk.gemv(q, x, y, norm_w=nw if norm else None, glu=glu, scales=s)

        i_us = time_graph(run_int8, 5) / copies
        i_g = qbytes / i_us / 1e3
        t_g, c_g = nbytes / t_us / 1e3, nbytes / c_us / 1e3
        res[name] = {"MB": round(nbytes / 1e6, 2), "triton_us": round(t_us, 2), "triton_gbps": round(t_g),
                     "cublas_us": round(c_us, 2), "cublas_gbps": round(c_g),
                     "triton_config": cfg16,
                     "int8_MB": round(qbytes / 1e6, 2), "int8_us": round(i_us, 2), "int8_gbps": round(i_g),
                     "int8_speedup_vs_triton_fp16": round(t_us / i_us, 2),
                     "int8_config": tk._configs.get(tk.gemv_key(N, K, norm, glu, True), tk._DEFAULT_CONFIG)}
        print(f"{name:<34} {nbytes / 1e6:7.2f} {t_us:10.2f} {t_g:6.0f} {c_us:10.2f} {c_g:6.0f}"
              f" {qbytes / 1e6:8.2f} {i_us:8.2f} {i_g:6.0f} {t_us / i_us:7.2f}x")
        del ws, qs
        torch.cuda.empty_cache()
    print(f"(achievable bandwidth: {gbps_peak} GB/s; cuBLAS column has no norm/GLU work)")
    out = ROOT / "results" / "gemv_shapes.json"
    out.write_text(json.dumps({"achievable_gbps": gbps_peak, "shapes": res}, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
