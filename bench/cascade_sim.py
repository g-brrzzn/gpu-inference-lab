"""Offline check of a model cascade on the F30 data: Qwen2.5-1.5B answers N times in
parallel; if at least `thr` answers agree its vote is kept, else Qwen2.5-3B votes over
4 answers. Uses the per-problem samples, lengths and step costs already measured in
results/parallel_votes_qwen2.5-1.5b.json and results/parallel_votes_qwen2.5-3b.json.
Time = 1.5B batch time (longest of N answers x step cost) + 3B batch time when escalated.
The threshold is chosen on the same 300 problems: an optimistic estimate.

Usage: python bench/cascade_sim.py. Writes results/cascade_sim.json.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parallel_votes import vote  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    a = json.loads((ROOT / "results" / "parallel_votes_qwen2.5-1.5b.json").read_text())
    b = json.loads((ROOT / "results" / "parallel_votes_qwen2.5-3b.json").read_text())
    ca, cb = a["step_cost_ms"], b["step_cost_ms"]
    assert [r["i"] for r in a["rows"]] == [r["i"] for r in b["rows"]]
    n = len(a["rows"])
    out = []
    for N in (4, 8):
        for thr in range(N // 2 + 1, N + 1):
            correct, t, esc = 0, 0.0, 0
            for ra, rb in zip(a["rows"], b["rows"]):
                s = ra["samples"][:N]
                top = Counter(x for x in s if x is not None).most_common(1)
                tt = max(ra["sample_lens"][:N]) * ca[f"parallel_n{N}"] / 1e3
                if top and top[0][1] >= thr:
                    ans = vote(s)
                else:
                    esc += 1
                    ans = vote(rb["samples"][:4])
                    tt += max(rb["sample_lens"][:4]) * cb["parallel_n4"] / 1e3
                correct += ans == ra["gold"]
                t += tt
            row = {"small_n": N, "accept_if_agree": thr, "accuracy": round(correct / n, 4),
                   "seconds": round(t / n, 3), "escalated": round(esc / n, 3)}
            out.append(row)
            print(row)
    (ROOT / "results" / "cascade_sim.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
