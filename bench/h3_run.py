"""The 1.5B and the 3B on MMLU-Pro for docs/PROTOCOL4.md: one drafted answer (S) and a vote of 8
stopped when 3 agree (V), in the engine with INT8 weights.

One model and one arm per process: the 3B with its draft and the caches of a vote does not fit in
8 GB next to the desktop, and Windows then moves memory to RAM and slows everything down. Every
arm runs to its end; the time at which each answer of a vote finished is stored, so any time
limit can be applied afterwards. Clocks are stored as in bench/protocol3.py. Results are saved
every 10 questions and a rerun continues where the last one ended. For the test questions the
script prints counts and times, never accuracy.

Usage: python bench/h3_run.py --model 1.5b|3b --arm S|V --set pilot|test [--minutes 5] [--problems 50]
Writes results/h3_{set}_{model}_{arm}.json.
"""

from __future__ import annotations

import argparse
import atexit
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.arc_test import SUFFIX  # noqa: E402
from bench.confirm_vote import Runner  # noqa: E402
from bench.pilot_vote_7b import extract_option, mmlu_pro  # noqa: E402
from bench.protocol3 import CAP, Clock  # noqa: E402
from engine.models import ROOT  # noqa: E402

MODELS = {"1.5b": "Qwen2.5-1.5B-Instruct", "3b": "Qwen2.5-3B-Instruct"}
SETS = {"pilot": range(0, 88), "test": [*range(138, 288), *range(413, 563)]}  # positions in mmlu_pro(), all used by the 7B
K, CTX = 4, 2816  # guesses per round of the 0.5B (results/arc_settings.json); prompt + answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=tuple(MODELS), required=True)
    ap.add_argument("--arm", choices=("S", "V"), required=True)
    ap.add_argument("--set", choices=tuple(SETS), required=True)
    ap.add_argument("--minutes", type=float, default=5.0)
    ap.add_argument("--problems", type=int, default=10**6)
    args = ap.parse_args()
    began = time.perf_counter()
    data = mmlu_pro()
    run = Runner(MODELS[args.model], SUFFIX, extract_option, vote_arm=args.arm == "V", max_ctx=CTX, max_new=CAP,
                 single_arm=args.arm == "S")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    loaded = time.perf_counter()

    def answer(p):
        return run.single(p, K) if args.arm == "S" else run.vote(p)
    clock = Clock()
    atexit.register(clock.proc.terminate)
    f = ROOT / "results" / f"h3_{args.set}_{args.model}_{args.arm}.json"
    rows = json.loads(f.read_text())["rows"] if f.exists() else []
    torch.manual_seed(11 + len(rows))
    warm, t0 = run.encode(data[2][0]), time.perf_counter()
    while time.perf_counter() - t0 < 8:  # graph capture and clock ramp-up
        answer(warm)
    print(f"loaded in {loaded - began:.0f} s, warm after {time.perf_counter() - loaded:.0f} s", flush=True)

    def save():
        f.write_text(json.dumps({"model": MODELS[args.model], "arm": args.arm, "k": K, "cap": CAP, "rows": rows}))
    done, new, t0 = {r["i"] for r in rows}, 0, time.perf_counter()
    for i in list(SETS[args.set])[:args.problems]:
        if i in done:
            continue
        if time.perf_counter() - t0 > 60 * args.minutes:
            break
        prompt = run.encode(data[i][0])
        assert len(prompt) + CAP + 64 <= CTX, f"question {i} is too long"
        start = time.perf_counter()
        r = answer(prompt)
        mem, core = clock.span(start, time.perf_counter())
        rows.append({"i": i, "gold": data[i][1], "prompt": len(prompt), "mem_mhz": mem, "core_mhz": core,
                     **{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}})
        new += 1
        if new % 10 == 0:
            save()
    save()
    print(args.model, args.arm, args.set, f"{len(rows)} done, {new} new in {time.perf_counter() - t0:.0f} s,",
          f"mean {statistics.mean(r['s'] for r in rows):.2f} s," if rows else "",
          f"GPU memory peak {torch.cuda.max_memory_reserved() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
