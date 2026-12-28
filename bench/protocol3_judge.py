"""Applies the rules of docs/PROTOCOL3.md, once, after every planned question is done.

Usage: python bench/protocol3_judge.py [--set rehearsal]
Writes results/protocol3_verdict_{set}.json.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.protocol3 import CAP, SETS, clock_state  # noqa: E402
from engine.models import ROOT  # noqa: E402


def sign_p(a, b):
    n = a + b
    return min(1.0, 2 * sum(comb(n, j) for j in range(min(a, b) + 1)) / 2**n)


def verdict(p, lo, hi, gap):
    """docs/PROTOCOL3.md, 'Decision rules'. Gaps in points, V minus S."""
    if p < 0.05 and gap < 0:
        return "voting is worse"
    if hi < 3:
        return "H2 rejected: the gain is below 3 points"
    if p < 0.05 and lo > 3:
        return "H2 supported, and the gain is above 3 points"
    if p < 0.05 and lo > 0:
        return "H2 supported: voting helps; a gain below 3 points is not excluded"
    return "undecided"


MIN_SAME = 100  # questions needed to report the time ratio at equal clocks


def times(s, v, ids):
    """Mean seconds of both arms on these questions, and V / S with its 95% bootstrap interval."""
    ts, tv = (np.array([x[i]["s"] for i in ids]) for x in (s, v))
    it = np.random.default_rng(1).integers(0, len(ids), (20000, len(ids)))
    ratio = np.percentile(tv[it].mean(1) / ts[it].mean(1), [2.5, 97.5])
    return {"questions": len(ids), "seconds_S": round(ts.mean(), 2), "seconds_V": round(tv.mean(), 2),
            "ratio": round(tv.mean() / ts.mean(), 2), "ratio_95": [round(x, 2) for x in ratio]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=tuple(SETS), default="test")
    args = ap.parse_args()
    f = ROOT / "results" / f"protocol3_{args.set}.json"
    d = json.loads(f.read_text()) if f.exists() else {"S": [], "V": []}
    s, v = ({r["i"]: r for r in d[k]} for k in "SV")
    ids = list(SETS[args.set])
    if any(len(d[k]) != len(ids) for k in "SV") or set(s) != set(ids) or set(v) != set(ids):
        sys.exit(f"not finished: S {len(s)}, V {len(v)} of {len(ids)}")
    rs, rv = (np.array([x[i]["answer"] == x[i]["gold"] for i in ids], int) for x in (s, v))
    states = {i: (clock_state(s[i]["mem_mhz"]), clock_state(v[i]["mem_mhz"])) for i in ids}
    same = [i for i, (a, b) in states.items() if a and a == b]
    ix = np.random.default_rng(0).integers(0, len(ids), (20000, len(ids)))
    lo, hi = np.percentile((rv - rs)[ix].mean(1) * 100, [2.5, 97.5])
    only_v, only_s = int((rv > rs).sum()), int((rs > rv).sum())
    p, gap = sign_p(only_v, only_s), float((rv - rs).mean() * 100)
    letter = np.array([s[i]["answer"] is not None and v[i]["answer"] is not None for i in ids])
    out = {"questions": len(ids), "accuracy_S": round(rs.mean() * 100, 1), "accuracy_V": round(rv.mean() * 100, 1),
           "gap_points": round(gap, 1), "gap_95": [round(lo, 1), round(hi, 1)], "only_V_right": only_v, "only_S_right": only_s,
           "sign_test_p": round(p, 5), "verdict": verdict(p, lo, hi, gap),
           "time_same_clock": times(s, v, same) if len(same) >= MIN_SAME else f"not reported: {len(same)} questions, {MIN_SAME} needed",
           "time_all": times(s, v, ids),
           "clock_states": {k: dict(Counter(st[j] or "mixed" for st in states.values())) for j, k in enumerate("SV")},
           "side": {"no_letter_S": sum(x["answer"] is None for x in s.values()), "no_letter_V": sum(x["answer"] is None for x in v.values()),
                    "gap_where_both_gave_a_letter": round(float((rv - rs)[letter].mean() * 100), 1),
                    "S_cut_at_cap": sum(x["tokens"][0] >= CAP for x in s.values()), "votes_stopped_at_3": sum(x["fired"] for x in v.values()),
                    "median_ms_per_token": {k: statistics.median(x["ms_per_token"] for x in y.values()) for k, y in (("S", s), ("V", v))},
                    "median_core_mhz": {k: statistics.median([x["core_mhz"] for x in y.values() if x.get("core_mhz")] or [None])
                                        for k, y in (("S", s), ("V", v))},
                    "max_drain_s": max(x["drain_s"] for x in v.values())}}
    print(json.dumps(out, indent=1))
    (ROOT / "results" / f"protocol3_verdict_{args.set}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
