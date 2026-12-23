"""Measures the speculative rounds that bench/predict_time.py predicted, on GSM8K problems
0-11 (already used; only time is read). About 30 s of GPU per model, one model per process.

Usage: python bench/predict_round.py --model Qwen2.5-3B-Instruct
Writes results/predict_round{suffix}.json.
"""

from __future__ import annotations

import argparse
import json
import sys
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
    for k in (4, 6, 4, 6):  # graph capture and clock ramp-up
        run.single(prompts[0], k)
    out = {}
    for k in (4, 6):
        r = [run.single(p, k) for p in prompts]
        rounds = sum(x["rounds"] for x in r)
        ms = sum(x["s"] - x["prefill_s"] for x in r) / rounds * 1e3
        p = pred[f"{args.model} k={k}"]
        out[f"k={k}"] = {"predicted_ms": p, "measured_ms": round(ms, 3), "error": round(p / ms - 1, 3),
                         "tokens_per_round": round(sum(x["tokens"] for x in r) / rounds, 2)}
    print(args.model, json.dumps(out))
    (ROOT / "results" / f"predict_round{result_suffix(args.model)}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
