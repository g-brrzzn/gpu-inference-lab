"""Applies the rules of docs/PROTOCOL4.md, once, after all 300 questions are done. CPU only.

Usage: python bench/h3_judge.py
Writes results/h3_verdict.json.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.h3_pilot import at  # noqa: E402
from bench.h3_run import SETS  # noqa: E402
from bench.protocol3 import clock_state  # noqa: E402
from bench.protocol3_judge import sign_p  # noqa: E402
from engine.models import ROOT  # noqa: E402

RES = ROOT / "results"
T, OTHER = 5.0, (3, 4, 6, 7, 8, 10, 12)


def compare(a, b, ids, t):
    """Arm A minus arm B on these questions, both cut at t seconds."""
    ra, rb = (np.array([at(x[i], t) == x[i]["gold"] for i in ids], int) for x in (a, b))
    ix = np.random.default_rng(0).integers(0, len(ids), (20000, len(ids)))
    only_a, only_b = int((ra > rb).sum()), int((rb > ra).sum())
    return {"right_A": round(100 * ra.mean(), 1), "right_B": round(100 * rb.mean(), 1),
            "gap_points": round(100 * (ra - rb).mean(), 1),
            "gap_95": [round(x, 1) for x in np.percentile(100 * (ra - rb)[ix].mean(1), [2.5, 97.5])],
            "only_A_right": only_a, "only_B_right": only_b, "sign_test_p": round(sign_p(only_a, only_b), 5)}


def verdict(r):
    if r["sign_test_p"] >= 0.05:
        return "undecided"
    return "rule M fails at this limit" if r["only_A_right"] > r["only_B_right"] else "rule M holds at this limit"


def main():
    f = RES / "h3_test_3b_V.json"
    rows = json.loads(f.read_text())["rows"] if f.exists() else []
    ids = list(SETS["test"])
    a = {r["i"]: r for r in rows}
    if len(rows) != len(ids) or set(a) != set(ids):
        sys.exit(f"not finished: {len(a)} of {len(ids)}")
    b = {r["i"]: r for r in json.loads((RES / "protocol3_test.json").read_text())["S"]}
    main_result = compare(a, b, ids, T)
    out = {"questions": len(ids), "limit_s": T, **main_result, "verdict": verdict(main_result),
           "other_limits": {t: compare(a, b, ids, t) for t in OTHER},
           "mean_s": {k: round(float(np.mean([x[i]["s"] for i in ids])), 2) for k, x in (("A", a), ("B", b))},
           "clock_states": {k: dict(Counter(clock_state(x[i]["mem_mhz"]) or "mixed" for i in ids)) for k, x in (("A", a), ("B", b))}}
    print(json.dumps(out, indent=1))
    (RES / "h3_verdict.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
