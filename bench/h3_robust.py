"""How much does the result of docs/PROTOCOL4.md depend on speed? Exploratory, after the verdict.

Repeats the comparison at 5 s with the times of one arm multiplied by a factor. The 3B's steps took
8.8 ms in the test and 12.0 ms in the pilot, so its times could be about 1.35x longer on a busy desktop.

Usage: python bench/h3_robust.py. CPU only. Writes results/h3_robust.json.
"""

from __future__ import annotations

import json
from collections import Counter
from math import comb
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results"
T = 5.0


def right(r, factor):
    """Same cut as h3_pilot.at, with the times scaled (written out here to avoid loading PyTorch)."""
    if r["s"] * factor <= T:
        return r["answer"] == r["gold"]
    votes = Counter(a for e, a in r.get("finishes", []) if e * factor <= T and a is not None)
    return bool(votes) and votes.most_common(1)[0][0] == r["gold"]


def main():
    a = {r["i"]: r for r in json.loads((RES / "h3_test_3b_V.json").read_text())["rows"]}
    b = {r["i"]: r for r in json.loads((RES / "protocol3_test.json").read_text())["S"] if r["i"] in a}
    out = []
    for fa, fb in ((1, 1), (1.1, 1), (1.2, 1), (1.35, 1), (1, 0.9), (1, 0.8)):
        ra, rb = ({i: right(r, f) for i, r in x.items()} for x, f in ((a, fa), (b, fb)))
        only_a, only_b = sum(ra[i] > rb[i] for i in a), sum(rb[i] > ra[i] for i in a)
        n = only_a + only_b
        p = min(1.0, 2 * sum(comb(n, j) for j in range(min(only_a, only_b) + 1)) / 2**n)
        out.append({"time_factor_A": fa, "time_factor_B": fb, "right_A": round(100 * sum(ra.values()) / len(a), 1),
                    "right_B": round(100 * sum(rb.values()) / len(a), 1), "sign_test_p": round(p, 4)})
        print(out[-1])
    (RES / "h3_robust.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
