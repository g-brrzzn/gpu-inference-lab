"""Offline: how early can a vote over N parallel answers stop? Uses the F30 samples.

Answers finish at different lengths. Checked every CHECK steps, on the finished ones:
  decided  stop when the leader's margin over the runner-up exceeds the number of
           unfinished answers: the full vote cannot change (no accuracy to lose)
  first-m  stop when some answer has m votes (can differ from the full vote)
Time = steps run x measured ms per step at that N (prefill and host work excluded).
Accuracy carries a binomial standard error of about 2 points at 300 problems.

Usage: python bench/early_vote_sim.py. Writes results/early_vote_sim.json.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parallel_votes import vote  # noqa: E402

RES = Path(__file__).resolve().parents[1] / "results"
CHECK = 16


def simulate(samples, lens, m=None):
    """Returns (answer, steps) with rule first-m, or `decided` when m is None."""
    end = max(lens)
    step = CHECK
    while step < end:
        done = [a for a, n in zip(samples, lens) if n <= step]
        top = Counter(a for a in done if a is not None).most_common(2)
        lead = top[0][1] if top else 0
        second = top[1][1] if len(top) > 1 else 0
        if (lead >= m) if m else (lead - second > len(samples) - len(done)):
            return top[0][0], step
        step += CHECK
    return vote(samples), step


def main():
    out = {}
    for model in ("qwen2.5-1.5b", "qwen2.5-3b"):
        d = json.loads((RES / f"parallel_votes_{model}.json").read_text())
        rows, cost, n = d["rows"], d["step_cost_ms"], len(d["rows"])
        for N in (4, 8, 16):
            for m in [None, *range(2, N // 2 + 1)]:
                got = [(simulate(r["samples"][:N], r["sample_lens"][:N], m), r) for r in rows]
                full = [vote(r["samples"][:N]) for r in rows]
                row = {"accuracy": round(sum(a == r["gold"] for (a, _), r in got) / n, 4),
                       "full_vote_accuracy": round(sum(f == r["gold"] for f, r in zip(full, rows)) / n, 4),
                       "changed": sum(a != f for ((a, _), _), f in zip(got, full)),
                       "seconds": round(sum(s for (_, s), _ in got) / n * cost[f"parallel_n{N}"] / 1e3, 3),
                       "full_seconds": round(sum(max(r["sample_lens"][:N]) for r in rows) / n
                                             * cost[f"parallel_n{N}"] / 1e3, 3)}
                out[f"{model} n{N} {'decided' if m is None else f'first-{m}'}"] = row
                print(f"{model} N={N:2d} {'decided' if m is None else f'first-{m}':8s} {row}")
    (RES / "early_vote_sim.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
