"""Measure the achievable DRAM bandwidth of the GPU.

Batch-1 decode is bound by how fast weights stream from VRAM, so the roofline for
tokens/s is (achievable bandwidth) / (bytes read per token). The datasheet number
(608 GB/s on an RTX 3070 Ti) is never reached in practice; this script measures the
number to use instead.

Three patterns, each on a buffer far larger than L2 (4 MiB) so caches do not help:
  read   - sum-reduce a buffer (closest to what a GEMV does with weights)
  copy   - dst.copy_(src), counted as read + write
  write  - fill a buffer

Output: a table on stdout and results/membw.json.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def timed(fn, iters: int) -> float:
    """Median milliseconds per call of fn, measured with CUDA events."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return times[len(times) // 2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mib", type=int, default=1024, help="buffer size in MiB")
    parser.add_argument("--iters", type=int, default=30)
    args = parser.parse_args()

    n_bytes = args.mib * 2**20
    src = torch.empty(n_bytes // 2, dtype=torch.float16, device="cuda").uniform_()
    dst = torch.empty_like(src)
    patterns = {
        "read": (lambda: torch.sum(src, dtype=torch.float32), n_bytes),
        "copy": (lambda: dst.copy_(src), 2 * n_bytes),
        "write": (lambda: dst.fill_(1.0), n_bytes),
    }

    props = torch.cuda.get_device_properties(0)
    result = {
        "gpu": props.name,
        "sm_count": props.multi_processor_count,
        "vram_mib": props.total_memory // 2**20,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "os": platform.platform(),
        "buffer_mib": args.mib,
        "gbps": {},
    }
    print(f"{props.name}  buffer={args.mib} MiB  iters={args.iters}")
    for name, (fn, moved) in patterns.items():
        ms = timed(fn, args.iters)
        gbps = moved / (ms / 1e3) / 1e9
        result["gbps"][name] = round(gbps, 1)
        print(f"  {name:<6} {ms:8.3f} ms   {gbps:7.1f} GB/s")

    out = ROOT / "results" / "membw.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
