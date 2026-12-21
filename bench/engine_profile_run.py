"""Minimal driver for profiling the custom engine under Nsight Systems.

Prefill, capture the decode graph, replay it n_gen times. Run through
scripts/profile_engine.ps1, which captures with nsys and calls analyze_nsys.py.
"""

from __future__ import annotations

import argparse
import time
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.qwen2 import Qwen2Engine  # noqa: E402
from engine.models import DEFAULT_MODEL, model_dir  # noqa: E402



def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-gen", type=int, default=64)
    ap.add_argument("--max-ctx", type=int, default=512)
    ap.add_argument("--sync", action="store_true", help="read the token back every step")
    ap.add_argument("--print-bytes", action="store_true")
    ap.add_argument("--backend", default="torch")
    ap.add_argument("--weights", default="fp16")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="folder under models/")
    args = ap.parse_args()

    eng = Qwen2Engine(model_dir(args.model), max_ctx=args.max_ctx, backend=args.backend, weights=args.weights)
    if args.print_bytes:
        print(eng.weight_bytes_per_token())
        return
    ids = torch.tensor([9707, 11, 1246, 525, 498, 30], device="cuda")  # short fixed prompt
    with torch.inference_mode():
        eng.prefill(ids)
        eng.capture()
        # Warm-up >= 1.5 s before the profiled tokens: the GPU reaches full clocks only
        # after ~1 s of load (F17); without it the profile shows ~2x longer kernels.
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 1.5:
            eng.prefill(ids)
            for _ in range(args.n_gen):
                eng.graph.replay()
            torch.cuda.synchronize()
        eng.prefill(ids)
        for _ in range(args.n_gen):
            eng.graph.replay()
            if args.sync:
                int(eng.tok)
        torch.cuda.synchronize()


if __name__ == "__main__":
    main()
