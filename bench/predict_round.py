"""Measures the speculative rounds that bench/predict_time.py predicted, on GSM8K problems
0-11 (already used; only time is read). About 2 minutes of GPU per model, one per process.

The first version ran each k once, k = 4 first, after 4 warm-up answers. It gave k = 4 a
longer round than k = 6, which cannot be; results/predict_round_first_try_*.json keeps it.
This version warms up after compiling and repeats every k in rotating order (median).

Usage: python bench/predict_round.py --model Qwen2.5-3B-Instruct
Writes results/predict_round{suffix}.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.confirm_vote import Runner  # noqa: E402
from bench.parallel_votes import DATA  # noqa: E402
from engine.models import ROOT, result_suffix  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    pred = json.loads((ROOT / "results" / "predict_time.json").read_text())["round_ms_predicted"]
    run = Runner(args.model, vote_arm=False)
    prompts = [run.encode(q) for q in pd.read_parquet(DATA).iloc[:12]["question"]]
    ks = (3, 4, 6)
    for k in ks:
        run.single(prompts[0], k)  # graph capture
    t_end = time.perf_counter() + 5  # clock ramp-up, after all compilation
    while time.perf_counter() < t_end:
        run.single(prompts[0], 6)
    got = {k: [] for k in ks}
    for rep in range(3):  # every k in every pass, in rotating order
        for k in ks[rep:] + ks[:rep]:
            got[k].append([run.single(p, k) for p in prompts])
    out = {}
    for k in ks:
        ms = [sum(x["s"] - x["prefill_s"] for x in r) / sum(x["rounds"] for x in r) * 1e3 for r in got[k]]
        flat = [x for r in got[k] for x in r]
        med = sorted(ms)[1]
        out[f"k={k}"] = {"measured_ms": round(med, 3), "passes_ms": [round(x, 2) for x in ms],
                         "tokens_per_round": round(sum(x["tokens"] for x in flat) / sum(x["rounds"] for x in flat), 2),
                         "mean_s": round(sum(x["s"] for x in flat) / len(flat), 3)}
        p = pred.get(f"{args.model} k={k}")
        if p:
            out[f"k={k}"].update(predicted_ms=p, error=round(p / med - 1, 3))
    print(args.model, json.dumps(out))
    (ROOT / "results" / f"predict_round{result_suffix(args.model)}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
