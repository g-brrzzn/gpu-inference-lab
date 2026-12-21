"""Does a persistent kernel gain on Ampere by loading the next weights before the barrier?

F22: a grid barrier is only ~0.11 us cheaper than a CUDA-graph kernel boundary, so a
megakernel can only pay through overlap. Weights do not depend on activations, so a
persistent kernel can issue the loads of step i+1's weight tile into registers before
it waits on the barrier of step i: the DRAM latency of the weights then overlaps the
wait, and after the barrier only the activation load and the math remain. This is what
Hopper's programmatic dependent launch gives separate kernels; sm_86 has no PDL.

Chain of S dependent square GEMVs x_{s+1} = W_s x_s (o_proj-sized by default, distinct
W_s so weights stream from DRAM), FP16, batch 1, three ways, same tiling:
- graph:     S launches of a one-step kernel in a CUDA graph;
- persist:   one kernel, grid barrier between steps, weights loaded after the barrier;
- prefetch:  as persist, next step's weight tile loaded before the barrier.
The tuned engine GEMV (tk.gemv, no prologue/epilogue) is timed as a reference.

Writes results/persistent_chain.json.
Usage: python bench/persistent_chain.py [--n 896] [--steps 96]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import triton_kernels as tk  # noqa: E402


@triton.jit
def _step(W, XIN, XOUT, N: tl.constexpr, KP: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, KP)
    rmask, kmask = rows < N, ks < N
    w = tl.load(W + rows[:, None] * N + ks[None, :], mask=rmask[:, None] & kmask[None, :], other=0.0)
    x = tl.load(XIN + ks, mask=kmask, other=0.0)
    y = tl.sum(w.to(tl.float32) * x.to(tl.float32)[None, :], axis=1)
    tl.store(XOUT + rows, y.to(tl.float16), mask=rmask)


@triton.jit
def _chain(W, X, CNT, S, N: tl.constexpr, KP: tl.constexpr, BLOCK_N: tl.constexpr,
           G: tl.constexpr, PREFETCH: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, KP)
    rmask, kmask = rows < N, ks < N
    wmask = rmask[:, None] & kmask[None, :]
    woff = rows[:, None] * N + ks[None, :]
    w = tl.load(W + woff, mask=wmask, other=0.0)
    for s in range(S):
        if not PREFETCH:
            w = tl.load(W + s * N * N + woff, mask=wmask, other=0.0)
        # Activations come from other SMs: bypass L1 (.cg) so the barrier's acquire
        # is not defeated by a stale L1 line.
        x = tl.load(X + (s % 2) * N + ks, mask=kmask, other=0.0, cache_modifier=".cg")
        y = tl.sum(w.to(tl.float32) * x.to(tl.float32)[None, :], axis=1)
        if PREFETCH:  # issue next weights now; they arrive while this block waits
            w = tl.load(W + ((s + 1) % S) * N * N + woff, mask=wmask, other=0.0)
        tl.store(X + ((s + 1) % 2) * N + rows, y.to(tl.float16), mask=rmask)
        tl.atomic_add(CNT, 1, sem="release")
        target = (s + 1) * G
        seen = tl.atomic_add(CNT, 0, sem="acquire")
        while seen < target:
            seen = tl.atomic_add(CNT, 0, sem="acquire")


def capture(fn) -> torch.cuda.CUDAGraph:
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        fn()
    torch.cuda.current_stream().wait_stream(st)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g


def time_graphs(graphs: dict, rounds: int = 6, iters: int = 20) -> dict:
    """Best per-replay time of each graph, interleaved rounds (clock drift, F13)."""
    for g in graphs.values():  # warm-up >= ~1 s in total (F17)
        for _ in range(100):
            g.replay()
    torch.cuda.synchronize()
    best = {k: float("inf") for k in graphs}
    for r in range(rounds):
        for k, g in (graphs.items() if r % 2 == 0 else reversed(list(graphs.items()))):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(iters):
                g.replay()
            e.record()
            e.synchronize()
            best[k] = min(best[k], s.elapsed_time(e) * 1e3 / iters)
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=896)
    ap.add_argument("--steps", type=int, default=96)
    ap.add_argument("--block-n", type=int, default=16)
    args = ap.parse_args()
    n, S, bn = args.n, args.steps, args.block_n
    kp = triton.next_power_of_2(n)
    G = triton.cdiv(n, bn)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    torch.manual_seed(0)
    # Orthogonal-ish scaling keeps activations finite over many steps.
    W = (torch.randn(S, n, n, device="cuda") / n ** 0.5).half()
    x0 = torch.randn(n, device="cuda").half()
    X = torch.zeros(2, n, device="cuda", dtype=torch.float16)
    cnt = torch.zeros(1, device="cuda", dtype=torch.int32)
    bufs = torch.zeros(S + 1, n, device="cuda", dtype=torch.float16)

    # A grid barrier deadlocks unless every block is resident at once: check the
    # compiled kernels' register and shared-memory use first (sm_86: 64K registers,
    # 100 KB shared memory, 1536 threads, 16 blocks per SM).
    for p in (False, True):
        k = _chain.warmup(W, X, cnt, S, N=n, KP=kp, BLOCK_N=bn, G=G, PREFETCH=p, num_warps=4, grid=(G,))
        k._init_handles()  # fills n_regs (lazy in Triton 3.x)
        threads = 4 * 32
        per_sm = min(65536 // max(1, k.n_regs * threads), 1536 // threads, 16,
                     (100 * 1024) // max(1, k.metadata.shared) if k.metadata.shared else 16)
        if G > per_sm * sms:
            sys.exit(f"{G} blocks > {per_sm} per SM x {sms} SMs resident ({k.n_regs} regs/thread, "
                     f"prefetch={p}): would deadlock; use a larger --block-n")

    def run_graph():
        bufs[0].copy_(x0)
        for s in range(S):
            _step[(G,)](W[s], bufs[s], bufs[s + 1], N=n, KP=kp, BLOCK_N=bn, num_warps=4)

    def run_chain(prefetch):
        def fn():
            X[0].copy_(x0)
            cnt.zero_()
            _chain[(G,)](W, X, cnt, S, N=n, KP=kp, BLOCK_N=bn, G=G, PREFETCH=prefetch, num_warps=4)
        return fn

    y_tk = torch.zeros(S + 1, n, device="cuda", dtype=torch.float16)

    def run_tk():
        y_tk[0].copy_(x0)
        for s in range(S):
            tk.gemv(W[s], y_tk[s], y_tk[s + 1])

    # Correctness: all three give the same final vector as a float32 reference chain.
    ref = x0.float()
    for s in range(S):
        ref = (W[s].float() @ ref).half().float()
    run_graph()
    out = {"graph": bufs[S].float()}
    for p in (False, True):
        run_chain(p)()
        out["prefetch" if p else "persist"] = X[S % 2].float()
    torch.cuda.synchronize()
    errs = {k: (v - ref).abs().max().item() / ref.abs().max().item() for k, v in out.items()}
    print("max rel error vs reference:", {k: f"{e:.1e}" for k, e in errs.items()})
    assert all(e < 2e-2 for e in errs.values()), errs

    graphs = {"graph": capture(run_graph), "persist": capture(run_chain(False)),
              "prefetch": capture(run_chain(True)), "engine_gemv": capture(run_tk)}
    t = time_graphs(graphs)
    mb = n * n * 2 / 1e6
    res = {"n": n, "steps": S, "block_n": bn, "blocks": G, "sms": sms, "MB_per_step": round(mb, 3),
           "max_rel_error": {k: float(f"{e:.2e}") for k, e in errs.items()}, "us_per_step": {}}
    for k, us in t.items():
        per = us / S
        res["us_per_step"][k] = round(per, 3)
        print(f"{k:<12} {per:6.2f} us/step  {mb / per * 1e3:6.0f} GB/s")
    path = ROOT / "results" / f"persistent_chain_n{n}.json"
    path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
