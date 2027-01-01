"""Which method wins at which time limit if a vote cost more or less time than here? Stored runs only, no GPU.

A card that is faster at everything only moves the time limit. What can change the order of the methods is the cost of a vote against
one answer, which depends on the ratio of arithmetic to memory bandwidth. Two steps:

  range  the time model of F39 (bench/predict_time.py) with its arithmetic term scaled: how far can the cost of a vote move?
  map    all times of the votes are multiplied by a factor; for every limit and factor the share of right answers of each method,
         the best one, and the paired sign test against the second best

ARC-Challenge (500 questions): 1.5B one answer, 1.5B vote, 3B one answer. Unfinished answers are lost.
MMLU-Pro (300 questions): 3B vote, 7B one answer, 7B vote. The 7B's single answer is asked for its letter at 3, 4, ... 8 s (F48); the letter of the last of
these moments before the limit counts if it has not finished. When each answer of the 7B's vote ended is estimated from its length.
Votes count the answers finished in time.

Usage: python bench/vote_cost_map.py. Writes results/vote_cost_map.json.
"""

from __future__ import annotations

import json
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[1] / "results"
FACTORS = [round(0.5 + 0.05 * k, 2) for k in range(31)]  # 0.5 to 2.0
LIMITS = {"arc": [round(0.5 + 0.1 * k, 1) for k in range(36)], "mmlu_pro": [round(3 + 0.25 * k, 2) for k in range(69)]}


def load(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def sign_p(a, b):
    n = a + b
    return min(1.0, 2 * sum(comb(n, j) for j in range(min(a, b) + 1)) / 2**n)


def cost_range():
    """Time of a vote step (8 answers, 1 guess each) and of a drafting round against today, with the arithmetic `times` as fast."""
    m = load("predict_time.json")
    c, shape = m["constants"], m["weights_GB_layers"]
    draft = shape["Qwen2.5-0.5B-Instruct"]

    def step(model, rows, times):
        w, layers = model
        if rows == 1:
            return 1e3 * w / c["B1_GBps"] + c["c1_us_per_layer"] * layers / 1e3
        return 1e3 * w / c["B2_GBps"] + c["c2_us_per_layer"] * layers / 1e3 + c["e_us_per_row_and_GB"] * rows * w / 1e3 / times
    out = {}
    for name in ("Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct"):
        def ratio(times, s=shape[name]):
            return step(s, 16, times) / (step(draft, 2, times) + 3 * step(draft, 1, times) + step(s, 5, times))
        out[name] = {str(t): round(ratio(t) / ratio(1), 3) for t in (0.25, 0.5, 1, 2, 4, float("inf"))}
    return out


def vote_right(rows, t, factor):
    """Right or not, per question, for votes whose times are multiplied by factor. rows: (gold, final, seconds, [(end, answer)])"""
    out = []
    for gold, final, s, ends in rows:
        if s * factor <= t:
            a = final
        else:
            got = Counter(x for e, x in ends if e * factor <= t and x is not None).most_common(1)
            a = got[0][0] if got else None
        out.append(a == gold)
    return np.array(out)


def methods():
    arc = {k: {r["i"]: r for r in load(f"arc_test_{k}.json")["rows"]} for k in "ABC"}
    ids = sorted(arc["C"])

    def once(rows):
        return lambda t, f: np.array([r["s"] <= t and r["answer"] == r["gold"] for r in rows])

    def vote(rows):
        return lambda t, f: vote_right(rows, t, f)
    yield "arc", {"1.5B, one answer": once([arc["C"][i] for i in ids]),
                  "1.5B, vote": vote([(r["gold"], r["answer"], r["s"], r["finishes"]) for r in (arc["A"][i] for i in ids)]),
                  "3B, one answer": once([arc["B"][i] for i in ids])}
    v3 = {r["i"]: r for r in load("h3_test_3b_V.json")["rows"]}
    ids, p3 = sorted(v3), load("protocol3_test.json")
    s7, v7 = ({r["i"]: r for r in p3[k]} for k in "SV")
    letters = {}
    for r in load("h3_close_test.json")["rows"]:
        letters.setdefault(r["i"], {})[r["limit"]] = r["letter"]

    def asked(t, f):
        out = []
        for i in ids:
            r = s7[i]
            early = [x for x in letters.get(i, {}) if x <= t]
            out.append((r["answer"] if r["s"] <= t else letters[i][max(early)]) == r["gold"])
        return np.array(out)
    yield "mmlu_pro", {"3B, vote": vote([(r["gold"], r["answer"], r["s"], r["finishes"]) for r in (v3[i] for i in ids)]), "7B, one answer": asked,
                       "7B, vote": vote([(r["gold"], r["answer"], r["s"], [(r["s"] * n / max(r["tokens"]), a) for n, a in zip(r["tokens"], r["answers"])])
                                         for r in (v7[i] for i in ids)])}


def main():
    out = {"vote_cost_against_today": cost_range(), "factors": FACTORS}
    print(out["vote_cost_against_today"])
    for task, ways in methods():
        names = list(ways)
        best, clear, share = [], [], {k: [] for k in names}  # one row per factor, one column per limit
        for f in FACTORS:
            right = [[w(t, f) for w in ways.values()] for t in LIMITS[task]]
            order = [sorted(range(len(names)), key=lambda k: -x[k].sum()) for x in right]
            best.append([o[0] for o in order])
            clear.append([sign_p(int((x[a] & ~x[b]).sum()), int((x[b] & ~x[a]).sum())) < 0.05 for x, (a, b, *_) in zip(right, order)])
            for k, name in enumerate(names):
                share[name].append([round(100 * float(x[k].mean()), 1) for x in right])
        out[task] = {"questions": len(right[0][0]), "limits": LIMITS[task], "methods": names, "best": best, "clear": [[int(x) for x in row] for row in clear],
                     "right": share}
        print(task)
        for row, f in enumerate(FACTORS):
            if f in (0.5, 0.8, 1.0, 1.2, 1.5, 2.0):
                line = [names[b] + ("" if c else " (not clear)") for b, c in zip(best[row], clear[row])]
                print(f"  factor {f}: " + " | ".join(f"{t} s: {x}" for t, x, old in zip(LIMITS[task], line, [None, *line]) if x != old))
    (RES / "vote_cost_map.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
