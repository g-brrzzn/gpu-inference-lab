"""Reads the ARC-Challenge runs once and applies the decision rules of docs/PROTOCOL2.md.

Refuses to report on the test split until every planned question is done.
Usage: python bench/arc_judge.py [--split test]. Writes results/arc_verdict_{split}.json.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from math import comb
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results"
PLANNED = {"A": 1172, "B": 1172, "C": 500}


def compare(x: list[dict], y: list[dict]) -> dict:
    """x against y on the same questions: accuracy gap, sign test, time ratio."""
    n = len(x)
    assert [r["i"] for r in x] == [r["i"] for r in y]
    cx, cy = ([r["answer"] == r["gold"] for r in z] for z in (x, y))
    only_x, only_y = sum(a and not b for a, b in zip(cx, cy)), sum(b and not a for a, b in zip(cx, cy))
    m = only_x + only_y
    p = min(1.0, 2 * sum(comb(m, j) for j in range(min(only_x, only_y) + 1)) / 2**m) if m else 1.0
    rng, gaps, ratios = random.Random(0), [], []
    for _ in range(4000):
        idx = rng.choices(range(n), k=n)
        gaps.append(sum(cx[j] - cy[j] for j in idx) / n)
        ratios.append(sum(x[j]["s"] for j in idx) / sum(y[j]["s"] for j in idx))
    gaps.sort()
    ratios.sort()
    return {"questions": n, "accuracy": [round(sum(cx) / n, 4), round(sum(cy) / n, 4)],
            "gap": round((sum(cx) - sum(cy)) / n, 4), "gap_ci95": [round(gaps[100], 4), round(gaps[3899], 4)],
            "only_first_right": only_x, "only_second_right": only_y, "sign_test_p": round(p, 5),
            "mean_s": [round(sum(r["s"] for r in z) / n, 4) for z in (x, y)],
            "time_ratio": round(sum(r["s"] for r in x) / sum(r["s"] for r in y), 3),
            "time_ratio_ci95": [round(ratios[100], 3), round(ratios[3899], 3)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("validation", "test"), default="test")
    args = ap.parse_args()
    arms = {}
    for a, n in PLANNED.items():
        f = RES / f"arc_{args.split}_{a}.json"
        rows = json.loads(f.read_text())["rows"] if f.exists() else []
        if args.split == "test" and len(rows) < n:
            sys.exit(f"arm {a}: {len(rows)} of {n} questions done; no verdict before the end")
        arms[a] = rows
    out = {}
    for name, x, y in (("A_vs_B", "A", "B"), ("A_vs_C", "A", "C")):
        n = min(len(arms[x]), len(arms[y]))
        if n:
            out[name] = compare(arms[x][:n], arms[y][:n])
    if "A_vs_B" in out:
        r = out["A_vs_B"]
        out["verdict"] = {
            "one arm more accurate (p < 0.05)": ("A" if r["gap"] > 0 else "B") if r["sign_test_p"] < 0.05 else "no",
            "A not worse by 3 points or more": r["gap_ci95"][0] > -0.03,
            "A faster": r["time_ratio_ci95"][1] < 1}
    if "A_vs_C" in out:
        out.setdefault("verdict", {})["voting helps the 1.5B on this task"] = (
            out["A_vs_C"]["gap"] > 0 and out["A_vs_C"]["sign_test_p"] < 0.05)
    print(json.dumps(out, indent=1))
    (RES / f"arc_verdict_{args.split}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
