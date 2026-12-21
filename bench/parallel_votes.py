"""Does voting over N parallel samples buy accuracy at batch-1 speed?

GSM8K test problems (.cache/data/gsm8k_test.parquet, openai/gsm8k "main"), Qwen chat
template, prompt suffix "Please reason step by step, and put your final answer within
\\boxed{}.". Per problem:
  greedy   the engine's plain 1-token decode graph (INT8), until end of turn
  samples  16 answers at once with engine.parallel.ParallelSampler (temperature 0.7),
           one CUDA graph step for all 16
Answer: the last \\boxed{...} (else the last number), compared numerically with the
reference after '####'. Majority vote over the first N samples for N = 1, 2, 4, 8, 16
(ties: the earliest answer). Wall time is measured per problem for greedy and for the
16-sample run; time for N < 16 samples is the measured per-step cost at that N
(results/parallel_step_cost*.json) times the longest of those N answers.

Usage: python bench/parallel_votes.py [--model Qwen2.5-1.5B-Instruct] [--problems 300]
Writes results/parallel_votes{suffix}.json and results/parallel_step_cost{suffix}.json.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.models import ROOT, model_dir, result_suffix  # noqa: E402
from engine.parallel import ParallelSampler  # noqa: E402
from engine.qwen2 import Qwen2Engine  # noqa: E402

DATA = ROOT / ".cache" / "data" / "gsm8k_test.parquet"
SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
NS = [1, 2, 4, 8, 16]
MAX_NEW = 512


def extract(text: str) -> float | None:
    boxed = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    cand = boxed[-1] if boxed else text
    nums = re.findall(r"-?\d[\d,]*\.?\d*", cand.replace("$", ""))
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", "").rstrip("."))
    except ValueError:
        return None


def vote(answers: list[float | None]) -> float | None:
    valid = [a for a in answers if a is not None]
    if not valid:
        return None
    counts = Counter(valid)
    best = max(counts.values())
    return next(a for a in valid if counts[a] == best)


def step_cost(eng, prompt, stop) -> dict:
    """ms per decode step: plain 1-token graph and the parallel sampler at each N."""
    def timed(replay, start):
        start()
        t_end = time.perf_counter() + 1.0
        while time.perf_counter() < t_end:
            replay()
        start()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            replay()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / 100 * 1e3

    out = {"plain_1token_graph": round(timed(eng.graph.replay, lambda: eng.prefill(prompt)), 3)}
    for n in NS:
        sm = ParallelSampler(eng, n)
        sm.start(prompt)  # captures the step graph
        out[f"parallel_n{n}"] = round(timed(sm.graph.replay, lambda s=sm: s.start(prompt)), 3)
    return out


def greedy(eng, prompt, stop_ids, check_every=32):
    eng.prefill(prompt)
    L = prompt.shape[0]
    steps = 0
    while steps < MAX_NEW:
        for _ in range(check_every):
            eng.graph.replay()
        steps += check_every
        row = eng.out_tokens[L:L + steps].tolist()
        cut = next((i for i, t in enumerate(row) if t in stop_ids), None)
        if cut is not None:
            return row[:cut + 1]
    return eng.out_tokens[L:L + MAX_NEW].tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen2.5-1.5B-Instruct")
    ap.add_argument("--problems", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--greedy-only", action="store_true", help="skip the 16-sample runs")
    args = ap.parse_args()
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(model_dir(args.model))
    stop_ids = sorted({tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"),
                       tok.convert_tokens_to_ids("<|eot_id|>")} - {None, tok.unk_token_id})
    eng = Qwen2Engine(model_dir(args.model), max_ctx=1024, backend="triton", weights="int8")
    df = pd.read_parquet(DATA).iloc[:args.problems]

    def encode(q):
        chat = tok.apply_chat_template([{"role": "user", "content": q + SUFFIX}], add_generation_prompt=True,
                                       tokenize=False)
        return torch.tensor(tok(chat, add_special_tokens=False).input_ids, device="cuda")

    with torch.inference_mode():
        p0 = encode(df.iloc[0]["question"])
        eng.generate(p0, 4)  # captures the 1-token graph
        cost = {} if args.greedy_only else step_cost(eng, p0, stop_ids)
        print("ms per step:", cost, flush=True)
        sampler = None if args.greedy_only else ParallelSampler(eng, 16, args.temperature)
        rows = []
        t_all = time.perf_counter()
        for i, r in df.iterrows():
            prompt = encode(r["question"])
            gold = float(r["answer"].split("####")[-1].strip().replace(",", ""))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            g = greedy(eng, prompt, stop_ids)
            t_greedy = time.perf_counter() - t0
            t0 = time.perf_counter()
            seqs = []
            if sampler is not None:
                sampler.start(prompt)
                seqs, _ = sampler.run(MAX_NEW, stop_ids)
            t_par = time.perf_counter() - t0
            answers = [extract(tok.decode(s)) for s in seqs]
            rows.append({"i": int(i), "gold": gold, "greedy": extract(tok.decode(g)), "greedy_len": len(g),
                         "samples": answers, "sample_lens": [len(s) for s in seqs],
                         "t_greedy_s": round(t_greedy, 3), "t_parallel16_s": round(t_par, 3)})
            if len(rows) % 25 == 0:
                acc = sum(x["greedy"] == x["gold"] for x in rows) / len(rows)
                acc16 = sum(vote(x["samples"]) == x["gold"] for x in rows) / len(rows) if sampler else 0.0
                print(f"{len(rows):4d}  greedy {acc:.3f}  vote16 {acc16:.3f}  "
                      f"({time.perf_counter() - t_all:.0f} s)", flush=True)

    n = len(rows)
    summary = {"greedy": {"accuracy": round(sum(x["greedy"] == x["gold"] for x in rows) / n, 4),
                          "mean_wall_s": round(sum(x["t_greedy_s"] for x in rows) / n, 3),
                          "mean_tokens": round(sum(x["greedy_len"] for x in rows) / n, 1)}}
    for k in [] if args.greedy_only else NS:
        acc = sum(vote(x["samples"][:k]) == x["gold"] for x in rows) / n
        single = sum(x["samples"][0] == x["gold"] for x in rows) / n
        longest = [max(x["sample_lens"][:k]) for x in rows]
        est = sum(l_ * cost[f"parallel_n{k}"] / 1e3 for l_ in longest) / n
        summary[f"vote_n{k}"] = {"accuracy": round(acc, 4), "mean_longest_tokens": round(sum(longest) / n, 1),
                                 "est_wall_s": round(est, 3)}
        if k == 1:
            summary[f"vote_n{k}"]["note"] = f"one sample at temperature {args.temperature}: {single:.4f}"
    if not args.greedy_only:
        summary["vote_n16"]["mean_wall_s_measured"] = round(sum(x["t_parallel16_s"] for x in rows) / n, 3)
    out = {"model": args.model, "weights": "int8 g128", "dataset": "gsm8k test (first %d)" % n,
           "temperature": args.temperature, "max_new": MAX_NEW, "step_cost_ms": cost, "summary": summary,
           "rows": rows}
    sfx = result_suffix(args.model)
    name = f"parallel_votes{sfx}" + ("_greedy" if args.greedy_only else "")
    (ROOT / "results" / f"{name}.json").write_text(json.dumps(out, indent=1))
    if cost:
        (ROOT / "results" / f"parallel_step_cost{sfx}.json").write_text(json.dumps(
            {"model": args.model, "ms_per_step": cost}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
