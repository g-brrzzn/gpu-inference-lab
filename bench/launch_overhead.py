"""Per-kernel launch cost: eager launches vs. CUDA graph replay.

Hypothesis under test (docs/FINDINGS.md, F2): batch-1 decode of a 0.5B model is
dominated by a fixed per-token cost, and a large part of it is kernel launch
overhead, which is higher under the Windows WDDM driver model than on Linux.

Method: N tiny kernels (in-place add on a 1-element tensor), so the work itself is
~0 and the measured time is launch + scheduling.
  eager      - N launches from Python (PyTorch dispatcher + driver launch)
  graph      - the same N kernels captured once in a CUDA graph and replayed

Writes results/launch_overhead.json.
"""

from __future__ import annotations

import json
import platform
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def per_kernel_us(fn, n_kernels: int, iters: int = 20) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1e3 / (iters * n_kernels)


def main() -> None:
    x = torch.zeros(1, device="cuda")
    result = {"gpu": torch.cuda.get_device_name(0), "os": platform.platform(),
              "torch": torch.__version__, "runs": []}
    for n in (100, 400, 1000):
        def eager(n=n):
            for _ in range(n):
                x.add_(1.0)

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            eager()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            eager()

        e_us = per_kernel_us(eager, n)
        g_us = per_kernel_us(g.replay, n)
        result["runs"].append({"kernels": n, "eager_us_per_kernel": round(e_us, 2),
                               "graph_us_per_kernel": round(g_us, 2)})
        print(f"{n:5d} kernels   eager {e_us:6.2f} us/kernel   graph {g_us:6.2f} us/kernel"
              f"   ({n * e_us / 1e3:.2f} ms vs {n * g_us / 1e3:.2f} ms per pass)")

    out = ROOT / "results" / "launch_overhead.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
