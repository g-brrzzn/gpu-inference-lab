"""Top kernels of an Nsight Systems SQLite export, by full name and launch shape.

Complements analyze_nsys.py, whose families are tuned to llama.cpp kernel names:
this lists PyTorch / cuBLAS / cuDNN kernels as they are, with grid and block sizes,
which is how weight shapes are told apart (e.g. gridX 76 x 128 rows = 9728 = gate+up).

Usage: python bench/kernels_by_name.py <capture.sqlite> <graph replays> [--top N]
(graph replays: decode steps captured, including the capture's warm-up replays.)
"""

from __future__ import annotations

import argparse
import sqlite3
from collections import defaultdict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("steps", type=int)
    ap.add_argument("--top", type=int, default=25)
    args = ap.parse_args()

    c = sqlite3.connect(args.db)
    names = dict(c.execute("select id, value from StringIds"))
    agg = defaultdict(list)
    for dn, gx, gy, gz, bx, d in c.execute(
            "select demangledName, gridX, gridY, gridZ, blockX, end-start "
            "from CUPTI_ACTIVITY_KIND_KERNEL where graphId is not null"):
        agg[(names[dn][:110], gx, gy, gz, bx)].append(d)
    n = args.steps
    for k, v in sorted(agg.items(), key=lambda kv: -sum(kv[1]))[:args.top]:
        print(f"{sum(v) / n / 1e3:8.1f} us/step  {len(v) / n:6.1f}/step  mean {sum(v) / len(v) / 1e3:7.2f} us"
              f"  grid={k[1]}x{k[2]}x{k[3]} block={k[4]}  {k[0]}")


if __name__ == "__main__":
    main()
