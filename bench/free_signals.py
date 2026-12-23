"""Exploratory, CPU only: do by-products of fast decoding predict wrong answers?

Uses stored runs. Signals, each oriented so that higher should mean "more likely right":
  speed    tokens per second of decode in speculative runs: a stand-in for the share of
           draft tokens the target accepted, which was not stored
  short    minus the number of tokens (a baseline: long answers are wrong more often)
  speed|len  `speed` compared only between answers of similar length (length quintiles)
  dissent  for votes: minus the share of finished answers that disagree with the winner
           when the vote stops
AUC: chance that a right answer scores above a wrong one (0.5 = useless), with a 95%
bootstrap interval.

Also replays a cascade on ARC-Challenge: keep the 1.5B vote if it stopped with no dissent,
else also run the drafted 3B and take its answer.

Usage: python bench/free_signals.py. Writes results/free_signals.json.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[1] / "results"


def auc(score, right, groups=None):
    """Mann-Whitney AUC; with groups, only pairs inside the same group count."""
    groups = np.zeros(len(score)) if groups is None else groups
    win = pairs = 0.0
    for g in np.unique(groups):
        r, w = score[(groups == g) & right], score[(groups == g) & ~right]
        if len(r) and len(w):
            d = r[:, None] - w[None, :]
            win += (d > 0).sum() + 0.5 * (d == 0).sum()
            pairs += d.size
    return win / pairs


def with_ci(score, right, groups=None, n_boot=500):
    rng = np.random.default_rng(0)
    n = len(score)
    b = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        b.append(auc(score[i], right[i], None if groups is None else groups[i]))
    return {"auc": round(auc(score, right, groups), 3), "ci95": [round(float(x), 3) for x in np.percentile(b, [2.5, 97.5])]}


def single(rows):
    rows = [r for r in rows if r["answer"] is not None and r["tokens"] < 512]  # no trivially visible failures
    right = np.array([r["answer"] == r["gold"] for r in rows])
    tok = np.array([r["tokens"] for r in rows], float)
    speed = tok / np.array([r["s"] - r["prefill_s"] for r in rows])
    q = np.digitize(tok, np.quantile(tok, [0.2, 0.4, 0.6, 0.8]))
    order = np.argsort(speed)
    fifth = len(rows) // 5
    return {"answers": len(rows), "accuracy": round(right.mean(), 3), "speed": with_ci(speed, right),
            "short": with_ci(-tok, right), "speed|len": with_ci(speed, right, q),
            "accuracy_slowest_fifth": round(right[order[:fifth]].mean(), 3),
            "accuracy_fastest_fifth": round(right[order[-fifth:]].mean(), 3)}


def dissent(row):
    a = [x[1] for x in row["finishes"]]
    return 1 - Counter(a)[row["answer"]] / len(a) if a and row["answer"] is not None else 1.0


def main():
    def load(f):
        return json.loads((RES / f).read_text())["rows"]
    gs = [{**r["S"], "gold": r["gold"]} for r in load("confirm_vote_qwen2.5-1.5b.json")]
    A, B, C = (load(f"arc_test_{a}.json") for a in "ABC")
    out = {"single": {"3B + draft, ARC (1172)": single(B), "1.5B + draft, ARC (500)": single(C),
                      "1.5B + draft, GSM8K (250)": single(gs)}}
    right = np.array([r["answer"] == r["gold"] for r in A])
    dis = np.array([dissent(r) for r in A])
    out["vote"] = {"1.5B vote, ARC": {"dissent": with_ci(-dis, right), "no_dissent_share": round((dis == 0).mean(), 3),
                                      "accuracy_no_dissent": round(right[dis == 0].mean(), 3),
                                      "accuracy_dissent": round(right[dis > 0].mean(), 3)}}
    ok = [a["answer"] == a["gold"] if d == 0 else b["answer"] == b["gold"] for a, b, d in zip(A, B, dis)]
    sec = [a["s"] + (b["s"] if d else 0) for a, b, d in zip(A, B, dis)]
    out["cascade_ARC"] = {"accuracy": round(np.mean(ok), 4), "seconds": round(np.mean(sec), 3),
                          "3B alone": [round(np.mean([b["answer"] == b["gold"] for b in B]), 4),
                                       round(np.mean([b["s"] for b in B]), 3)]}
    print(json.dumps(out, indent=1))
    (RES / "free_signals.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
