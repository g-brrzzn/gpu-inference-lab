"""Cost of a grid-wide barrier in one persistent kernel vs a kernel boundary in a CUDA graph.

Question (ROADMAP phase 4): a persistent megakernel replaces the kernel boundaries of
a decode step with grid-wide barriers. It only pays if a barrier is much cheaper than
a boundary. Both are measured here with no work in between, on all SMs:

- graph: a CUDA graph of N empty Triton kernels, each with G blocks;
- barrier: one Triton kernel with G blocks (<= resident, one per SM) that crosses N
  grid barriers (atomic counter, acquire/release; the same mechanism a Triton
  megakernel would use, as Triton has no cooperative grid.sync), captured in a CUDA
  graph after a counter reset.

Per-step cost = (time - time with N=0) / N. Writes results/grid_sync.json.
Usage: python bench/grid_sync.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parents[1]


@triton.jit
def _empty(X):
    pass


@triton.jit
def _barriers(CNT, N_STEPS, G: tl.constexpr):
    for step in range(N_STEPS):
        tl.atomic_add(CNT, 1, sem="release")
        target = (step + 1) * G
        seen = tl.atomic_add(CNT, 0, sem="acquire")
        while seen < target:
            seen = tl.atomic_add(CNT, 0, sem="acquire")


def capture(fn) -> torch.cuda.CUDAGraph:
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g


def time_us(g: torch.cuda.CUDAGraph, iters: int = 200, batches: int = 7) -> float:
    for _ in range(300):  # warm-up: clocks up (F17)
        g.replay()
    torch.cuda.synchronize()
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


def main() -> None:
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    x = torch.zeros(1, device="cuda")
    cnt = torch.zeros(1, device="cuda", dtype=torch.int32)
    steps = (0, 64, 128, 256)
    out = {"gpu": torch.cuda.get_device_name(0), "sms": sms, "triton": triton.__version__, "runs": {}}
    for G in (sms, 2 * sms):
        for kind in ("graph", "barrier"):
            ts = {}
            for n in steps:
                if kind == "graph":
                    def fn(n=n, G=G):
                        _empty[(G,)](x)  # one kernel even at n=0: the baseline replay cost
                        for _ in range(n):
                            _empty[(G,)](x)
                else:
                    def fn(n=n, G=G):
                        cnt.zero_()
                        _barriers[(G,)](cnt, n, G=G, num_warps=4)
                ts[n] = time_us(capture(fn))
            per = [(ts[n] - ts[0]) / n for n in steps if n]
            key = f"{kind}_G{G}"
            out["runs"][key] = {"us_total": {n: round(t, 2) for n, t in ts.items()},
                                "us_per_step": [round(p, 3) for p in per]}
            print(f"{key:<14} " + "  ".join(f"N={n}: {ts[n]:7.1f} us" for n in steps) +
                  "   per step: " + ", ".join(f"{p:.3f}" for p in per), flush=True)
    path = ROOT / "results" / "grid_sync.json"
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
