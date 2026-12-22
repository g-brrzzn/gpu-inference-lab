"""Speed of parallel answers with and without sibling drafting (short run).

For the first GSM8K problems, 8 sampled answers per problem with engine.parallel at
each number of guesses in --drafts, alternating, after a warm-up. Reports ms per step (graph
replays), tokens per answer and step, and ms per token of one answer: the last is what
drafting has to lower. Accuracy and time per problem are measured by bench/early_vote.py.

Usage: python bench/sibling_draft.py [--model NAME] [--problems 12] [--drafts 0,1,3]
Writes results/sibling_draft{suffix}.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.parallel_votes import DATA, MAX_NEW, SUFFIX  # noqa: E402
from engine.models import ROOT, model_dir, result_suffix  # noqa: E402
from engine.parallel import ParallelSampler  # noqa: E402
from engine.qwen2 import Qwen2Engine  # noqa: E402

STEPS = 120  # short enough that no answer has ended, so every row does real work


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen2.5-1.5B-Instruct")
    ap.add_argument("--problems", type=int, default=12)
    ap.add_argument("--drafts", default="0,1,3")
    args = ap.parse_args()
    torch.manual_seed(3)
    tok = AutoTokenizer.from_pretrained(model_dir(args.model))
    eng = Qwen2Engine(model_dir(args.model), max_ctx=1024, backend="triton", weights="int8")
    stop = (tok.eos_token_id,)
    sms = {d: ParallelSampler(eng, 8, 0.7, draft=d, stop_ids=stop) for d in map(int, args.drafts.split(","))}
    tot = {d: [0.0, 0, 0] for d in sms}  # seconds, steps, tokens
    prompts = []
    for q in pd.read_parquet(DATA).iloc[:args.problems]["question"]:
        chat = tok.apply_chat_template([{"role": "user", "content": q + SUFFIX}], add_generation_prompt=True,
                                       tokenize=False)
        prompts.append(torch.tensor(tok(chat, add_special_tokens=False).input_ids, device="cuda"))
    for r, p in enumerate(prompts[:3] + prompts):  # 3 warm-up rounds
        for d, sm in sms.items():
            sm.start(p)
            sm.limit.fill_(p.shape[0] + MAX_NEW)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(STEPS):
                sm.graph.replay()
            torch.cuda.synchronize()
            if r >= 3:
                tot[d][0] += time.perf_counter() - t0
                tot[d][1] += STEPS
                tot[d][2] += int((sm.pos - p.shape[0]).sum())
    out = {"model": args.model, "n_answers": 8, "problems": args.problems, "steps": STEPS, "draft": {}}
    for d, (s, n, t) in tot.items():
        out["draft"][d] = {"ms_per_step": round(s / n * 1e3, 3), "tokens_per_answer_step": round(t / n / 8, 3),
                           "ms_per_token_of_one_answer": round(s * 1e3 / (t / 8), 3)}
        print("draft", d, out["draft"][d])
    (ROOT / "results" / f"sibling_draft{result_suffix(args.model)}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
