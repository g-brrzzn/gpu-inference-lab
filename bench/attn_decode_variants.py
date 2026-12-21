"""Batch-1 decode attention (1 query token, GQA 14/2 heads, head_dim 64) over a
static max_ctx KV cache with a mask: time per call of each available formulation.

Context for docs/FINDINGS.md F11: PyTorch's SDPA picks the memory-efficient kernel
for this shape, which launches one block per head and is far from the bandwidth
limit. Output: table on stdout and results/attn_decode_variants.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[1]
H, KVH, D = 14, 2, 64


def bench(fn, iters=200) -> float:
    for _ in range(10):
        fn()
    g = torch.cuda.CUDAGraph()  # graph-replayed, like the engine
    with torch.cuda.graph(g):
        for _ in range(10):
            fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters // 10):
        g.replay()
    e.record()
    e.synchronize()
    return s.elapsed_time(e) * 1e3 / iters


def main() -> None:
    torch.manual_seed(0)
    res = {}
    for ctx in (512, 2048):
        q = torch.randn(1, H, 1, D, device="cuda", dtype=torch.float16)
        k = torch.randn(1, KVH, ctx, D, device="cuda", dtype=torch.float16)
        v = torch.randn_like(k)
        pos = ctx // 4  # cache 1/4 full
        mask = (torch.arange(ctx, device="cuda") <= pos).view(1, 1, 1, ctx)
        neg = torch.zeros(1, 1, 1, ctx, device="cuda", dtype=torch.float16).masked_fill(~mask, float("-inf"))
        scale = D ** -0.5

        def sdpa(backend):
            def f():
                with sdpa_kernel(backend):
                    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
            return f

        def manual():
            # [KVH, 7, D] x [KVH, D, ctx] -> scores; additive mask; softmax fp32
            qg = q.view(KVH, H // KVH, D)
            s = torch.baddbmm(neg.view(1, 1, ctx).expand(KVH, H // KVH, ctx), qg, k[0].transpose(1, 2), alpha=scale)
            p = torch.softmax(s.float(), -1).to(torch.float16)
            return torch.bmm(p, v[0])

        ref = manual().view(1, H, 1, D)
        variants = {"sdpa_mem_efficient": sdpa(SDPBackend.EFFICIENT_ATTENTION),
                    "sdpa_math": sdpa(SDPBackend.MATH),
                    "sdpa_cudnn": sdpa(SDPBackend.CUDNN_ATTENTION),
                    "manual_bmm": manual}
        kv_bytes = 2 * k.numel() * 2
        print(f"ctx={ctx}  (K+V {kv_bytes / 1024:.0f} KiB, ideal {kv_bytes / 562e9 * 1e6:.2f} us at 562 GB/s)")
        res[ctx] = {}
        for name, fn in variants.items():
            try:
                out = fn().reshape(1, H, 1, D)
                err = (out - ref).abs().max().item()
                us = bench(fn)
                res[ctx][name] = {"us": round(us, 2), "max_abs_diff_vs_manual": round(err, 5)}
                print(f"  {name:<20} {us:7.2f} us   max|diff| {err:.5f}")
            except Exception as ex:  # backend not available for this shape
                res[ctx][name] = {"error": str(ex)[:120]}
                print(f"  {name:<20} unavailable: {str(ex)[:80]}")
    out = ROOT / "results" / "attn_decode_variants.json"
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
