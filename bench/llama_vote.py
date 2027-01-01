"""docs/PROTOCOL9.md: does a vote also help a model of another family? Llama-3.2-1B on GSM8K, in the engine with INT8 weights.

Two arms per problem: S, one greedy answer, and V, 8 sampled answers at temperature 0.7 that all run to their end. The time at which
each answer ended is stored, so the vote that stops when 3 agree is replayed from the same run. Llama's chat template writes the
current date into the prompt; it is fixed here.

Usage: python bench/llama_vote.py --set trial|test [--minutes 5]     (GPU; a rerun continues where the last one ended)
       python bench/llama_vote.py --judge                            (CPU only)
Writes results/llama_vote_{set}.json and results/llama_vote_verdict.json. For the test questions no accuracy is printed before --judge.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from collections import Counter
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RES = ROOT / "results"
MODEL = "Llama-3.2-1B-Instruct"
SETS = {"trial": range(0, 30), "test": range(800, 1319)}  # GSM8K test
N, AGREE, CHECK, DATE = 8, 3, 16, "26 Jul 2024"


def run(which, minutes):
    import pandas as pd
    import torch
    from transformers import AutoTokenizer

    from bench.parallel_votes import DATA, MAX_NEW, SUFFIX, extract
    from engine.models import model_dir
    from engine.parallel import ParallelSampler
    from engine.qwen2 import Qwen2Engine
    tok = AutoTokenizer.from_pretrained(model_dir(MODEL))
    stops = json.loads((model_dir(MODEL) / "generation_config.json").read_text())["eos_token_id"]
    eng = Qwen2Engine(model_dir(MODEL), max_ctx=1024, backend="triton", weights="int8")
    sampler = ParallelSampler(eng, N, 0.7, draft=1, stop_ids=tuple(stops))
    df = pd.read_parquet(DATA)

    def encode(q):
        chat = tok.apply_chat_template([{"role": "user", "content": q + SUFFIX}], add_generation_prompt=True, tokenize=False, date_string=DATE)
        return torch.tensor(tok(chat, add_special_tokens=False).input_ids, device="cuda")

    def greedy(prompt):
        torch.cuda.synchronize()
        t0, n, cut = time.perf_counter(), prompt.shape[0], None
        eng.prefill(prompt)
        if eng.graph is None:
            eng.capture()
        steps = 0
        while cut is None and steps < MAX_NEW:
            for _ in range(CHECK):
                eng.graph.replay()
            row = eng.out_tokens[n:n + steps + CHECK].tolist()
            cut = next((j for j in range(steps, len(row)) if row[j] in stops), None)
            steps += CHECK
        row = row[:MAX_NEW] if cut is None else row[:cut + 1]
        answer = extract(tok.decode(row, skip_special_tokens=True))
        return {"answer": answer, "s": round(time.perf_counter() - t0, 4), "tokens": len(row)}

    def vote(prompt):
        ends, t0 = {}, time.perf_counter()

        def note(finished):
            for b in finished.keys() - ends.keys():
                ends[b] = (round(time.perf_counter() - t0, 4), extract(tok.decode(finished[b], skip_special_tokens=True)))
            return False
        sampler.start(prompt)
        seqs, _ = sampler.run(MAX_NEW, stops, CHECK, stop_when=note)
        s = round(time.perf_counter() - t0, 4)
        rest = [(s, extract(tok.decode(x, skip_special_tokens=True))) for b, x in enumerate(seqs) if b not in ends]  # cut at MAX_NEW
        return {"ends": sorted([*ends.values(), *rest], key=lambda x: x[0]), "cut": len(rest), "s": s, "tokens": [len(x) for x in seqs]}
    f = RES / f"llama_vote_{which}.json"
    rows = json.loads(f.read_text())["rows"] if f.exists() else []
    torch.manual_seed(91 + len(rows))
    sampler.seed.copy_(torch.randint(0, 2**30, (1,), dtype=torch.int32))
    warm, t0 = encode(df.iloc[0]["question"]), time.perf_counter()
    while time.perf_counter() - t0 < 8:  # graph capture and clock ramp-up
        greedy(warm)
        vote(warm)
    done, t0 = {r["i"] for r in rows}, time.perf_counter()
    for i in SETS[which]:
        if i in done:
            continue
        if time.perf_counter() - t0 > 60 * minutes:
            break
        r, arms = df.iloc[i], {}
        prompt = encode(r["question"])
        for a in ("SV" if i % 2 == 0 else "VS"):
            arms[a] = greedy(prompt) if a == "S" else vote(prompt)
        rows.append({"i": i, "gold": float(r["answer"].split("####")[-1].strip().replace(",", "")), **arms})
    f.write_text(json.dumps({"model": MODEL, "date_in_prompt": DATE, "rows": rows}))
    print(f"{len(rows)} of {len(SETS[which])} done in {time.perf_counter() - t0:.0f} s; greedy {statistics.mean(r['S']['s'] for r in rows):.2f} s,",
          f"8 answers {statistics.mean(r['V']['s'] for r in rows):.2f} s, cut answers {sum(r['V']['cut'] for r in rows)} of {N * len(rows)},",
          f"greedy without an answer {sum(r['S']['answer'] is None for r in rows)}, GPU memory peak {torch.cuda.max_memory_reserved() / 1e9:.1f} GB")


def stopped(ends):
    """(answer, seconds) of the vote that stops as soon as AGREE answers are equal; otherwise the most common one at the end."""
    counts = Counter()
    for s, a in ends:
        if a is not None:
            counts[a] += 1
            if counts[a] == AGREE:
                return a, s
    return most_common(ends), ends[-1][0]


def most_common(ends):
    c = Counter(a for _, a in ends if a is not None).most_common(1)
    return c[0][0] if c else None


def judge(which="test"):
    rows = json.loads((RES / f"llama_vote_{which}.json").read_text())["rows"]
    if [r["i"] for r in rows] != list(SETS[which]):
        sys.exit(f"not finished: {len(rows)} of {len(SETS[which])}")
    right = [(r["S"]["answer"] == r["gold"], sum(a == r["gold"] for _, a in r["V"]["ends"]) / N, most_common(r["V"]["ends"]) == r["gold"],
              stopped(r["V"]["ends"])[0] == r["gold"]) for r in rows]
    only_v, only_s = (sum(x[a] and not x[b] for x in right) for a, b in ((3, 0), (0, 3)))
    m = only_v + only_s
    p = min(1.0, 2 * sum(comb(m, j) for j in range(min(only_v, only_s) + 1)) / 2**m)
    rng, n = random.Random(0), len(rows)

    def parts(x):
        g, one, full, early = (100 * sum(c) / len(x) for c in zip(*x))
        return {"vote minus greedy": early - g, "sampling": one - g, "counting": full - one, "stopping": early - full}
    draws = [parts(rng.choices(right, k=n)) for _ in range(4000)]
    res = {"questions": n, "right": {k: round(100 * sum(c) / n, 1) for k, c in zip(("greedy", "one sampled answer", "vote of 8", "stopped vote"), zip(*right))},
           "gaps": {k: [round(v, 1), *(round(sorted(d[k] for d in draws)[j], 1) for j in (100, 3899))] for k, v in parts(right).items()},
           "only_vote_right": only_v, "only_greedy_right": only_s, "sign_test_p": round(p, 5),
           "mean_s": {"greedy": round(statistics.mean(r["S"]["s"] for r in rows), 3), "stopped vote": round(statistics.mean(stopped(r["V"]["ends"])[1] for r in rows), 3)}}
    res["verdict"] = "not told apart" if p >= 0.05 else "the vote helps" if only_v > only_s else "the vote hurts"
    print(json.dumps(res, indent=1))
    if which == "test":
        (RES / "llama_vote_verdict.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=tuple(SETS))
    ap.add_argument("--minutes", type=float, default=5)
    ap.add_argument("--judge", action="store_true")
    args = ap.parse_args()
    if args.judge:
        judge(args.set or "test")
    elif args.set:
        run(args.set, args.minutes)
    else:
        ap.error("--set or --judge is needed")
