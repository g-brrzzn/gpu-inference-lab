"""Which loads does the driver take for an idle GPU (F51)? A map made with artificial loads, no language model.

Each point repeats: run a kernel that reads memory for about `work` ms, wait for it, pause until the work fills `duty` of the
time (100%: kernels are queued without waiting). Every point starts with a new CUDA context, which gives full clocks,
and lasts --seconds. Recorded: seconds until the memory clock falls below 6000 MHz (none: it did not fall).

Usage: python bench/idle_map.py [--seconds 16] [--work 0.2,2,10] [--duty 100,90,75,50]
Writes results/idle_map.json.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.clock_states import Log  # noqa: E402
from engine.models import ROOT  # noqa: E402


def renew():
    cu, ctx = ctypes.WinDLL("nvcuda.dll"), ctypes.c_void_p()
    assert cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, 0) == 0 and cu.cuCtxDestroy_v2(ctx) == 0


def point(x, work, duty, seconds, log):
    """Runs one point; x is a buffer, of which the kernel reads as much as takes `work` ms at full clocks."""
    part = x[: int(work * 1e-3 * 550e9 / 4)]
    renew()
    t0, n = time.perf_counter(), 0
    while (now := time.perf_counter()) - t0 < seconds:
        if duty == 100:
            for _ in range(max(1, int(20 / work))):
                torch.sum(part, dtype=torch.int32)
                n += 1
            torch.cuda.synchronize()
            continue
        torch.sum(part, dtype=torch.int32)
        torch.cuda.synchronize()
        n += 1
        busy = time.perf_counter() - now
        end = now + busy * 100 / duty
        while time.perf_counter() < end:
            pass
    rows = [r for r in list(log.rows) if t0 + 0.5 <= r[0] <= t0 + seconds]
    low = [r[0] - t0 for r in rows if r[2] < 6000]
    tail = rows[-10:]
    return {"work_ms": work, "duty": duty, "fell_after_s": round(low[0], 1) if low else None, "kernels_per_s": round(n / seconds),
            "end": {k: statistics.median(r[j] for r in tail) for k, j in (("mem", 2), ("core", 3), ("power", 4), ("use", 5), ("use_mem", 6))},
            "reasons": sorted({r[8] for r in tail})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=16)
    ap.add_argument("--work", default="0.2,2,10")
    ap.add_argument("--duty", default="100,90,75,50")
    args = ap.parse_args()
    x = torch.randint(-2**31, 2**31 - 1, (1500 << 18,), dtype=torch.int32, device="cuda")
    log, out = Log(), []
    try:
        for w in map(float, args.work.split(",")):
            for d in map(int, args.duty.split(",")):
                out.append(point(x, w, d, args.seconds, log))
                print(out[-1], flush=True)
    finally:
        log.proc.terminate()
    (ROOT / "results" / "idle_map.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
