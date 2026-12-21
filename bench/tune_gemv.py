"""Offline launch-config sweep for the Triton GEMV, per engine problem.

Replaces triton.autotune (FINDINGS F17): every candidate config is timed on the exact
problem the engine runs (shape, RMSNorm prologue, GLU, FP16 or INT8 weights), with
weights streamed from DRAM (rotating copies totalling > 64 MiB, so L2 never holds
them) inside a CUDA graph. All configs of a problem are compiled and captured first,
then timed back to back (a compile between timings lets the GPU drop its clocks), in
two passes in opposite order, keeping each config's best of 5 short batches (other
processes share this GPU and only ever slow a batch down); the 8 best then get 4
more interleaved passes.

Writes engine/gemv_configs.json (best config per problem, read by
engine/triton_kernels.py) and results/tune_gemv.json (top 5 per problem, timings).
Usage: python bench/tune_gemv.py [--quick] [--model Qwen2.5-1.5B-Instruct]
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import triton_kernels as tk  # noqa: E402
from engine.models import DEFAULT_MODEL, gemv_problems, result_suffix  # noqa: E402

# Engine problems (engine/models.py): name -> (N output rows, K, norm, glu, add_residual,
# bias, rope). "qkv_rope" is what the triton backend runs (RoPE/KV write fused, F19);
# "qkv" (plain) is kept for gemv_shapes.py and the unfused path.
MAX_CTX = 512


def candidates(K: int, quick: bool, even_n: bool = False):
    bns = (2, 4, 8, 16) if quick else (1, 2, 4, 8, 16, 32)
    bks = (128, 256, 512, 1024)
    warps = (4,) if quick else (4, 8)
    stages = (3,) if quick else (2, 3)
    for bn, bk, w, s in itertools.product(bns, bks, warps, stages):
        if bn * bk > 16384 or bk > 2 * K or (even_n and bn % 2):
            continue
        yield {"BLOCK_N": bn, "BLOCK_K": bk, "num_warps": w, "num_stages": s}


def capture(fn) -> torch.cuda.CUDAGraph:
    fn()  # compiles this config (CPU only)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g


def time_graph(g: torch.cuda.CUDAGraph, iters: int = 5, batches: int = 5) -> float:
    best = float("inf")
    for _ in range(batches):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            g.replay()
        e.record()
        e.synchronize()
        best = min(best, s.elapsed_time(e) * 1e3 / iters)
    return best


def keep_busy(g: torch.cuda.CUDAGraph, seconds: float) -> None:
    """Replay for `seconds` so the GPU (and its memory clock, which drops to P5 at idle)
    is at full clocks when timing starts."""
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        for _ in range(20):
            g.replay()
        torch.cuda.synchronize()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small sweep (for a smoke test)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="folder under models/")
    args = ap.parse_args()
    PROBLEMS, (H, KVH, HD) = gemv_problems(args.model)
    torch.manual_seed(0)
    best_cfg, report = {}, {}
    t_start = time.perf_counter()
    for (name, (N, K, norm, glu, res, bias, rope)), quant in itertools.product(PROBLEMS.items(), (False, True)):
        rows = 2 * N if glu else N
        nbytes = rows * K * (1 if quant else 2) + (rows * K // 128 * 2 if quant else 0)
        copies = max(1, (64 * 2**20) // nbytes + 1)
        ws = []
        for _ in range(copies):
            w = (torch.randn(rows, K, device="cuda") * 0.02).half()
            ws.append(tk.quantize_int8(w) if quant else (w, None))
        x = torch.randn(K, device="cuda").half()
        nw = torch.rand(K, device="cuda").half()
        b = torch.randn(N, device="cuda").half()
        y = torch.zeros(N, device="cuda", dtype=torch.float16)
        rope_args = None
        if rope:
            emb = torch.randn(MAX_CTX, HD, device="cuda").half()
            rope_args = dict(q_rot=torch.empty(H * HD, device="cuda", dtype=torch.float16),
                             k_cache=torch.zeros(KVH, MAX_CTX, HD, device="cuda", dtype=torch.float16),
                             v_cache=torch.zeros(KVH, MAX_CTX, HD, device="cuda", dtype=torch.float16),
                             cos=emb, sin=emb, pos=torch.tensor([100], device="cuda"),
                             heads=H, kv_heads=KVH, head_dim=HD, max_ctx=MAX_CTX)
        # Compile and capture every config first, then time them back to back with no
        # CPU gaps (compiling between timings lets the clocks drop), in two passes
        # (forward and reverse order), keeping each config's best.
        graphs = []
        for cfg in candidates(K, args.quick, even_n=rope):
            def run(cfg=cfg):
                for w, s in ws:
                    tk.gemv(w, x, y, norm_w=nw if norm else None, bias=b if bias else None,
                            glu=glu, add_residual=res, scales=s, config=cfg, rope=rope_args)
            try:
                graphs.append((cfg, capture(run)))
            except Exception as ex:  # e.g. out of shared memory / registers
                print(f"  skip {cfg}: {str(ex)[:80]}")
        keep_busy(graphs[0][1], 0.5)
        best = {}
        for order in (graphs, graphs[::-1]):
            for i, (cfg, g) in enumerate(order):
                us = time_graph(g) / copies
                best[id(g)] = min(best.get(id(g), float("inf")), us)
        # Refine: the 8 best re-timed in 4 more interleaved passes, so one disturbed
        # batch (desktop activity) cannot decide the winner.
        top = sorted(graphs, key=lambda cg: best[id(cg[1])])[:8]
        keep_busy(top[0][1], 0.2)
        for p in range(4):
            for cfg, g in (top if p % 2 == 0 else top[::-1]):
                best[id(g)] = min(best[id(g)], time_graph(g, iters=10) / copies)
        timings = [(best[id(g)], cfg) for cfg, g in graphs]
        del graphs, top
        timings.sort(key=lambda t: t[0])
        key = tk.gemv_key(N, K, norm, glu, quant, rope)
        best_cfg[key] = timings[0][1]
        report[f"{name}_{'int8' if quant else 'fp16'}"] = {
            "key": key, "MB": round(nbytes / 1e6, 2), "configs_tried": len(timings),
            "top5": [{"us": round(us, 2), "gbps": round(nbytes / us / 1e3), **cfg} for us, cfg in timings[:5]],
            "worst_us": round(timings[-1][0], 2)}
        us = timings[0][0]
        print(f"{name:<8} {'int8' if quant else 'fp16':<5} {us:8.2f} us {nbytes / us / 1e3:5.0f} GB/s"
              f"  (worst {timings[-1][0]:.1f} us, {len(timings)} configs)  {timings[0][1]}"
              f"   [{time.perf_counter() - t_start:.0f}s]", flush=True)
        del ws
        torch.cuda.empty_cache()

    # Keys are per shape, so models with different shapes share one file: merge.
    cfg_path = ROOT / "engine" / "gemv_configs.json"
    merged = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    merged.update(best_cfg)
    cfg_path.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    out = ROOT / "results" / f"tune_gemv{result_suffix(args.model)}.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote engine/gemv_configs.json (merged), {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
