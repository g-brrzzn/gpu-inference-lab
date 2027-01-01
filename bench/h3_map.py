"""Where could a time limit favour a vote? Stored runs only, no GPU (hypothesis H3).

A limit T can mean two things, and both are computed:
  mean      a method may be used if its mean time per question is at most T
  deadline  each question is cut at T: a question not answered by then counts as wrong.
            A vote cut at T gives the most common letter among the answers already finished.

Tasks: ARC-Challenge test (F37: 1.5B vote, 1.5B and 3B drafted) and MMLU-Pro 88-587 (F44: 7B
drafted and vote, only questions at full clocks in both arms). F44 did not store when each answer
of a vote ended. It is estimated as (stop time) x (its tokens / tokens of the last one), since
all answers start together and advance at the same rate.

Three rules that use only times are compared with the best arm at each deadline.

It also gives the seconds per question expected for the 1.5B and the 3B on MMLU-Pro: seconds per
token on ARC times the answer length of the 7B on MMLU-Pro.

Usage: python bench/h3_map.py. Writes results/h3_map.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.pilot_vote_7b import majority  # noqa: E402
from bench.protocol3 import clock_state  # noqa: E402
from engine.models import ROOT  # noqa: E402

RES = ROOT / "results"


def load(name):
    return json.loads((RES / name).read_text())


def by_deadline(rows, limits):
    """Share of questions right by each limit; rows are (gold, final answer, seconds, [(end, answer)])."""
    out = []
    for t in limits:
        right = 0
        for gold, final, s, ends in rows:
            a = final if s <= t else majority([x for e, x in ends if e <= t])
            right += a == gold
        out.append(round(100 * right / len(rows), 1))
    return out


def rules(arms, limits):
    """Points lost to the best arm at each deadline by three rules that look only at times.
    Arms are ordered from the smallest model to the largest, drafted before vote.
      mean      largest model whose drafted answer takes at most T on average
      p90       the same with the 90th percentile of the time
      p90 vote  p90, and that model votes if the 90th percentile of its vote also fits
    With nothing that fits, the smallest model answers once."""
    single = [k for k in arms if "drafted" in k]
    lost = {"mean": [], "p90": [], "p90 vote": []}
    for j, t in enumerate(limits):
        right = {k: a["right_by_deadline"][j] for k, a in arms.items()}
        pick = {r: ([k for k in single if arms[k][f"{r}_s"] <= t] or single[:1])[-1] for r in ("mean", "p90")}
        vote = pick["p90"].replace("drafted", "vote")
        pick["p90 vote"] = vote if vote in arms and arms[vote]["p90_s"] <= t else pick["p90"]
        for r, k in pick.items():
            lost[r].append(round(max(right.values()) - right[k], 1))
    return lost


def main():
    arc = {k: {r["i"]: r for r in load(f"arc_test_{k}.json")["rows"]} for k in "ABC"}
    ids = sorted(arc["C"])  # the 500 questions all three arms answered
    arms = {"1.5B drafted": [(r["gold"], r["answer"], r["s"], []) for r in (arc["C"][i] for i in ids)],
            "1.5B vote": [(r["gold"], r["answer"], r["s"], r["finishes"]) for r in (arc["A"][i] for i in ids)],
            "3B drafted": [(r["gold"], r["answer"], r["s"], []) for r in (arc["B"][i] for i in ids)]}
    p3 = load("protocol3_test.json")
    s, v = ({r["i"]: r for r in p3[k]} for k in "SV")
    full = [i for i in s if clock_state(s[i]["mem_mhz"]) == clock_state(v[i]["mem_mhz"]) == "full"]
    mm = {"7B drafted": [(r["gold"], r["answer"], r["s"], []) for r in (s[i] for i in full)],
          "7B vote": [(r["gold"], r["answer"], r["s"],
                       [(r["s"] * n / max(r["tokens"]), a) for n, a in zip(r["tokens"], r["answers"])])
                      for r in (v[i] for i in full)]}
    out = {}
    for task, group, limits in (("arc", arms, [0.6, 0.8, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0]),
                                ("mmlu_pro", mm, [2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25])):
        out[task] = {"questions": len(next(iter(group.values()))), "deadline_s": limits,
                     "arms": {k: {"accuracy": round(100 * float(np.mean([r[1] == r[0] for r in rows])), 1),
                                  "mean_s": round(float(np.mean([r[2] for r in rows])), 2),
                                  "p90_s": round(float(np.percentile([r[2] for r in rows], 90)), 2),
                                  "right_by_deadline": by_deadline(rows, limits)} for k, rows in group.items()}}
        out[task]["points_lost_by_rule"] = rules(out[task]["arms"], limits)
        print(task, out[task]["points_lost_by_rule"])
        print(task, out[task]["questions"], "questions; deadline", limits)
        for k, a in out[task]["arms"].items():
            print(f"  {k:13s}{a}")
    # expected seconds on MMLU-Pro
    tokens = float(np.mean([r["tokens"][0] for r in s.values()]))
    last = float(np.mean([max(r["tokens"]) for r in v.values()]))
    cost = {}
    for name, rows in (("1.5B drafted", arc["C"]), ("3B drafted", arc["B"])):
        cost[name] = tokens * sum(r["s"] - r["prefill_s"] for r in rows.values()) / sum(r["tokens"] for r in rows.values())
    # vote: seconds per step, and tokens of one answer per step from F32 (1.39)
    a = arc["A"].values()
    step15 = sum(r["s"] - r["prefill_s"] for r in a) / sum(r["steps"] for r in a)
    c3 = load("confirm_vote_qwen2.5-3b.json")["rows"]
    step3 = sum(r["V"]["s"] - r["V"]["prefill_s"] for r in c3) / sum(r["V"]["steps"] for r in c3)
    cost["1.5B vote"], cost["3B vote"] = last / 1.39 * step15, last / 1.39 * step3
    out["expected_mmlu_pro"] = {"tokens_single": round(tokens), "tokens_last_vote_answer": round(last),
                                "decode_s": {k: round(x, 2) for k, x in cost.items()}}
    print(out["expected_mmlu_pro"])
    (RES / "h3_map.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
