"""How many problems does a paired accuracy comparison need? CPU only.

Two methods answer the same problems and only the problems where exactly one is right
count (sign test, two-sided, p < 0.05). `discordant` is the share of such problems. Its
measured values come from stored runs; the power for a true accuracy gap is computed by
simulation.

Usage: python bench/power_sign_test.py. Writes results/power_sign_test.json.
"""

from __future__ import annotations

import json
from functools import cache
from math import comb
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[1] / "results"
SIMS = 4000


@cache
def critical(m: int) -> int:
    """Largest count of the rarer side that still gives p < 0.05 with m discordant pairs."""
    tail, c = 0, -1
    for j in range(m // 2 + 1):
        tail += comb(m, j)
        if 2 * tail / 2**m >= 0.05:
            break
        c = j
    return c


def power(n: int, gap: float, disc: float, rng) -> float:
    m = rng.binomial(n, disc, SIMS)
    better = rng.binomial(m, (disc + gap) / (2 * disc))
    return float(np.mean([(b > k - b) and (k - b) <= critical(int(k)) for b, k in zip(better, m)]))


def load(name):
    return {x["i"]: x for x in json.loads((RES / name).read_text())["rows"]}


def main():
    v15, v3 = load("early_vote_qwen2.5-1.5b_draft1.json"), load("early_vote_qwen2.5-3b_draft1.json")
    b7 = load("llama_gsm8k_qwen2.5-7b_q4_k_m.json")
    pairs = {"1.5B vote / 3B one answer": (v15, "early", v3, "greedy"),
             "3B vote / 7B one answer": (v3, "early", b7, "answer")}
    out = {"measured": {}, "power": []}
    for name, (a, ka, b, kb) in pairs.items():
        ids = a.keys() & b.keys()
        d = sum((a[i][ka] == a[i]["gold"]) != (b[i][kb] == b[i]["gold"]) for i in ids) / len(ids)
        out["measured"][name] = {"problems": len(ids), "discordant": round(d, 3)}
    rng = np.random.default_rng(0)
    for disc in (0.11, 0.15):
        for gap in (0.03, 0.05, 0.07):
            row = {"discordant": disc, "gap": gap,
                   "power_by_n": {n: round(power(n, gap, disc, rng), 2) for n in (100, 250, 269, 500, 1000, 1172, 1500)}}
            out["power"].append(row)
            print(row)
    print(out["measured"])
    (RES / "power_sign_test.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
