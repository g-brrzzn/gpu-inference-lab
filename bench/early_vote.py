"""Early-stopped voting, measured on problems not used to choose the rule.

The rule (stop when 3 of 8 parallel answers agree) was picked with
bench/early_vote_sim.py on GSM8K test problems 0-299; this runs problems 300 onwards.
Per problem: greedy on the plain 1-token graph, then one 8-answer run. The wall time at
which the rule fires is recorded and the run continues to the end, so the early and the
full vote are compared on the same samples. All times include prefill, host checks
(every 16 steps for every method) and answer extraction.

Usage: python bench/early_vote.py [--model NAME] [--first 300] [--problems 500]
Writes results/early_vote{suffix}.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.parallel_votes import DATA, MAX_NEW, SUFFIX, extract, greedy, vote  # noqa: E402
from engine.models import ROOT, model_dir, result_suffix  # noqa: E402
from engine.parallel import ParallelSampler  # noqa: E402
from engine.qwen2 import Qwen2Engine  # noqa: E402

N, AGREE, CHECK = 8, 3, 16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen2.5-1.5B-Instruct")
    ap.add_argument("--first", type=int, default=300)
    ap.add_argument("--problems", type=int, default=500)
    ap.add_argument("--draft", type=int, default=0, help="guessed tokens per answer and step (F32)")
    args = ap.parse_args()
    torch.manual_seed(1)
    tok = AutoTokenizer.from_pretrained(model_dir(args.model))
    stop_ids = [tok.eos_token_id]
    eng = Qwen2Engine(model_dir(args.model), max_ctx=1024, backend="triton", weights="int8")
    df = pd.read_parquet(DATA).iloc[args.first:args.first + args.problems]
    sampler = ParallelSampler(eng, N, 0.7, draft=args.draft, stop_ids=tuple(stop_ids) if args.draft else ())
    rows = []

    def encode(q):
        chat = tok.apply_chat_template([{"role": "user", "content": q + SUFFIX}], add_generation_prompt=True,
                                       tokenize=False)
        return torch.tensor(tok(chat, add_special_tokens=False).input_ids, device="cuda")

    with torch.inference_mode():
        p0 = encode(df.iloc[0]["question"])
        eng.generate(p0, 4)
        for _ in range(3):  # graph capture and clock ramp-up
            greedy(eng, p0, stop_ids, CHECK)
            sampler.start(p0)
            sampler.run(MAX_NEW, stop_ids, CHECK)
        for i, r in df.iterrows():
            prompt = encode(r["question"])
            gold = float(r["answer"].split("####")[-1].strip().replace(",", ""))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            g = extract(tok.decode(greedy(eng, prompt, stop_ids, CHECK)))
            t_greedy = time.perf_counter() - t0

            answers, early = {}, {}
            t0 = time.perf_counter()

            def watch(finished, answers=answers, early=early, t0=t0):
                for b in finished.keys() - answers.keys():
                    answers[b] = extract(tok.decode(finished[b]))
                top = Counter(a for a in answers.values() if a is not None).most_common(1)
                if not early and top and top[0][1] >= AGREE:
                    early.update(answer=top[0][0], s=time.perf_counter() - t0)
                return False

            sampler.start(prompt)
            seqs, _ = sampler.run(MAX_NEW, stop_ids, CHECK, stop_when=watch)
            full = vote([answers[b] if b in answers else extract(tok.decode(s)) for b, s in enumerate(seqs)])
            t_full = time.perf_counter() - t0
            rows.append({"i": int(i), "gold": gold, "greedy": g, "full": full,
                         "early": early.get("answer", full), "fired": bool(early),
                         "s_greedy": round(t_greedy, 4), "s_full": round(t_full, 4),
                         "s_early": round(early.get("s", t_full), 4)})
            if len(rows) % 100 == 0:
                print(len(rows), {m: round(sum(x[m] == x["gold"] for x in rows) / len(rows), 3)
                                  for m in ("greedy", "early", "full")}, flush=True)
    n = len(rows)
    summary = {}
    for m in ("greedy", "early", "full"):
        acc = sum(x[m] == x["gold"] for x in rows) / n
        summary[m] = {"accuracy": round(acc, 4), "std_err": round((acc * (1 - acc) / n) ** 0.5, 4),
                      "mean_s": round(sum(x[f"s_{m}"] for x in rows) / n, 3)}
    summary["early_differs_from_full"] = sum(x["early"] != x["full"] for x in rows)
    summary["rule_fired"] = sum(x["fired"] for x in rows)
    out = {"model": args.model, "weights": "int8 g128", "first": args.first, "n_problems": n, "n_answers": N,
           "agree": AGREE, "check_every": CHECK, "temperature": 0.7, "draft": args.draft, "summary": summary, "rows": rows}
    (ROOT / "results" / f"early_vote{result_suffix(args.model)}{f'_draft{args.draft}' if args.draft else ''}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
