"""Reads the pilot of docs/PROTOCOL4.md: share right by each time limit, and what the rules of F45
would pick. CPU only.

1.5B and 3B: used questions 0-39 (bench/h3_run.py). 7B: its answers of protocol 3 on the blocks
where the drafted answer was not slowed by other programs (block mean under 5.8 s, full clocks).
Rule M takes the largest model whose drafted answer fits the limit on average; rule R the largest
that fits on 90% of questions, with a vote if that fits on 90% too.

Usage: python bench/h3_pilot.py. Writes results/h3_pilot.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.pilot_vote_7b import majority  # noqa: E402
from bench.power_sign_test import power  # noqa: E402
from engine.models import ROOT  # noqa: E402

RES = ROOT / "results"
LIMITS = [2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20]
CLEAN = [*range(138, 288), *range(413, 563)]
SINGLES = ["1.5b S", "3b S", "7b S"]


def at(r, t):
    """Answer available t seconds after the question."""
    return r["answer"] if r["s"] <= t else majority([a for e, a in r.get("finishes", []) if e <= t])


def main():
    arms = {f"{m} {a}": json.loads((RES / f"h3_pilot_{m}_{a}.json").read_text())["rows"] for m in ("1.5b", "3b") for a in "SV"}
    p3 = json.loads((RES / "protocol3_test.json").read_text())
    for a in "SV":
        arms[f"7b {a}"] = [r for r in p3[a] if r["i"] in set(CLEAN)]
    out = {"limits_s": LIMITS, "arms": {}, "rules": {}}
    for k, rows in arms.items():
        s = [r["s"] for r in rows]
        out["arms"][k] = {"questions": len(rows), "mean_s": round(float(np.mean(s)), 2), "p90_s": round(float(np.percentile(s, 90)), 2),
                          "accuracy": round(100 * float(np.mean([r["answer"] == r["gold"] for r in rows])), 1),
                          "right_by_limit": [round(100 * float(np.mean([at(r, t) == r["gold"] for r in rows])), 1) for t in LIMITS]}
        print(k, out["arms"][k])
    for name, key in (("M", "mean_s"), ("R", "p90_s")):
        out["rules"][name] = []
        for t in LIMITS:
            pick = ([k for k in SINGLES if out["arms"][k][key] <= t] or SINGLES[:1])[-1]
            vote = pick.replace("S", "V")
            out["rules"][name].append(vote if name == "R" and out["arms"][vote]["p90_s"] <= t else pick)
    out["rules"]["best in pilot"] = [max(arms, key=lambda k: out["arms"][k]["right_by_limit"][j]) for j in range(len(LIMITS))]
    for name, picks in out["rules"].items():
        print(f"{name:14s}", dict(zip(LIMITS, picks)))
    rng = np.random.default_rng(0)
    out["power_300_questions"] = {f"gap {g}, discordant {d}": round(power(300, g, d, rng), 2) for d in (0.35, 0.45) for g in (0.05, 0.08, 0.10, 0.15)}
    print(out["power_300_questions"])
    (RES / "h3_pilot.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
