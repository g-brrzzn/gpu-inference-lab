"""Inputs for the question "can a model larger than VRAM run well by streaming weights?"

  h2d      pinned host -> GPU copy bandwidth, alone and while the GPU multiplies
  rows     time of an FP16 matmul over fresh weights as the number of rows (tokens per
           pass) grows: how many rows fit in the time one weight byte takes over PCIe
A few seconds of GPU. Usage: python bench/offload_probe.py. Writes results/offload_probe.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def timed(fn, reps):
    fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) / reps)
    return sorted(ts)[1]


def main():
    dev = "cuda"
    w = [torch.randn(4096, 8192, dtype=torch.float16, device=dev) * 0.01 for _ in range(12)]  # 67 MB each
    nbytes = w[0].numel() * 2
    x = torch.randn(1024, 8192, dtype=torch.float16, device=dev)
    t_end = time.perf_counter() + 1.5
    while time.perf_counter() < t_end:
        x[:64] @ w[0].t()
    out = {"h2d_gbps": {}, "matmul": []}
    host = torch.empty(1 << 30, dtype=torch.uint8).pin_memory()
    gpu = torch.empty(1 << 30, dtype=torch.uint8, device=dev)
    out["h2d_gbps"]["alone"] = round((1 << 30) / timed(lambda: gpu.copy_(host, non_blocking=True), 4) / 1e9, 1)
    s = torch.cuda.Stream()

    def busy():
        with torch.cuda.stream(s):
            gpu.copy_(host, non_blocking=True)
        for _ in range(3):
            for m in w:
                x[:64] @ m.t()
        s.synchronize()
    out["h2d_gbps"]["with_matmuls_running"] = round((1 << 30) / timed(busy, 3) / 1e9, 1)
    for rows in (1, 16, 64, 128, 256, 512, 1024):
        t = timed(lambda rows=rows: [x[:rows] @ m.t() for m in w], 4) / len(w)
        out["matmul"].append({"rows": rows, "weight_gbps": round(nbytes / t / 1e9, 1),
                              "tflops": round(2 * rows * nbytes / 2 / t / 1e12, 2)})
    print(json.dumps(out, indent=1))
    (ROOT / "results" / "offload_probe.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
