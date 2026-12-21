"""Offline simulation of greedy multi-token decoding: how many proposed tokens would be
accepted per step, for several ways of proposing them.

Greedy speculative decoding outputs exactly the target model's greedy text. So the
target's greedy continuation is generated once; at each step a proposer guesses the next
k tokens from the text so far, the step accepts the longest matching prefix and adds the
target's own next token (the "bonus" token every verify step yields). Steps = how many
target passes the text needs; tokens/step is the multi-token gain before costs.

Proposers:
  ngram    prompt lookup: the tokens that followed the latest earlier occurrence of the
           last 3, 2 or 1 tokens in prompt + generated text (no model, ~free)
  draft    Qwen2.5-0.5B-Instruct greedy, k tokens (target 1.5B only; same tokenizer)
  hybrid   ngram when it finds a match of >= 2 tokens, else draft

Usage: python bench/spec_sim.py [--model Qwen2.5-1.5B-Instruct] [--n-gen 256]
Writes results/spec_sim{suffix}.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.models import ROOT, model_dir, result_suffix  # noqa: E402
from engine.qwen2 import Qwen2Engine  # noqa: E402

PASSAGE = (
    "The memory hierarchy of a modern GPU has several levels. Registers are private to each "
    "thread and are the fastest storage. Shared memory is visible to all threads of a block "
    "and is managed by the programmer. The L2 cache is shared by all streaming "
    "multiprocessors and holds recently used data from device memory. Device memory, or "
    "VRAM, is the largest and slowest level; its bandwidth limits workloads that read a lot "
    "of data once, such as generating text one token at a time with a large language model.")
CODE = '''def moving_average(values, window):
    result = []
    for i in range(len(values)):
        start = i - window
        chunk = values[start:i]
        result.append(sum(chunk) / window)
    return result'''
PROMPTS = {
    "chat_explain": "Why is the sky blue? Explain it to a curious teenager.",
    "chat_advice": "I have a job interview for a junior data analyst role next week. How should I prepare?",
    "code_write": "Write a Python function that parses a CSV file of transactions (date, description, amount) "
                  "and returns the total spent per month. Include type hints and a docstring.",
    "code_fix": f"This function has bugs. Fix it and return the corrected full function:\n\n{CODE}",
    "summarize": f"Summarize the following text in three sentences:\n\n{PASSAGE}",
    "rewrite": f"Rewrite the following text in a simpler style for a beginner, keeping all the facts:\n\n{PASSAGE}",
    "math": "A train leaves at 9:40 and travels 230 km at 92 km/h. At what time does it arrive? Show the steps.",
    "list": "List ten practical tips for reducing household electricity use, one sentence each.",
}
KS = [2, 4, 6, 8]


def ngram_propose(seq: list[int], k: int, nmax: int = 3) -> tuple[list[int], int]:
    for n in range(nmax, 0, -1):
        if len(seq) <= n:
            continue
        key = seq[-n:]
        for i in range(len(seq) - n - 1, -1, -1):  # latest earlier occurrence
            if seq[i:i + n] == key:
                return seq[i + n:i + n + k], n
    return [], 0


def simulate(ref: list[int], prompt: list[int], k: int, propose) -> dict:
    """ref: target greedy continuation. Returns steps and accepted counts."""
    p, steps, accepted, proposed = 0, 0, 0, 0
    while p < len(ref):
        seq = prompt + ref[:p]
        guess = propose(seq, k)[:k]
        a = 0
        while a < len(guess) and p + a < len(ref) and guess[a] == ref[p + a]:
            a += 1
        steps += 1
        accepted += a
        proposed += len(guess)
        p += a + 1
    return {"steps": steps, "tokens": len(ref), "tokens_per_step": round(len(ref) / steps, 3),
            "accepted": accepted, "proposed": proposed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen2.5-1.5B-Instruct")
    ap.add_argument("--draft", default="Qwen2.5-0.5B-Instruct")
    ap.add_argument("--n-gen", type=int, default=256)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(model_dir(args.model))
    max_ctx = 1024
    tgt = Qwen2Engine(model_dir(args.model), max_ctx=max_ctx, backend="triton", weights="int8")
    use_draft = args.draft and args.draft != args.model
    dft = Qwen2Engine(model_dir(args.draft), max_ctx=max_ctx, backend="triton", weights="int8") if use_draft else None

    out = {"model": args.model, "draft": args.draft if use_draft else None, "n_gen": args.n_gen,
           "weights": "int8 g128 (both)", "prompts": {}}
    for name, text in PROMPTS.items():
        chat = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                       tokenize=False)
        prompt = tok(chat, add_special_tokens=False).input_ids
        ref = tgt.generate(torch.tensor(prompt, device="cuda"), args.n_gen)
        if tok.eos_token_id in ref:  # stop at end of answer
            ref = ref[:ref.index(tok.eos_token_id) + 1]
        cache = {}

        def draft_prop(seq, k):
            key = (len(seq), k)
            if key not in cache:
                cache[key] = dft.generate(torch.tensor(seq, device="cuda"), k)
            return cache[key]

        def ngram_prop(seq, k):
            return ngram_propose(seq, k)[0]

        def hybrid_prop(seq, k):
            g, n = ngram_propose(seq, k)
            return g if n >= 2 and g else draft_prop(seq, k)

        res = {"tokens": len(ref)}
        for k in KS:
            res[f"ngram_k{k}"] = simulate(ref, prompt, k, ngram_prop)
            if dft:
                res[f"draft_k{k}"] = simulate(ref, prompt, k, draft_prop)
                res[f"hybrid_k{k}"] = simulate(ref, prompt, k, hybrid_prop)
        out["prompts"][name] = res
        line = "  ".join(f"{m}:{res[f'{m}_k4']['tokens_per_step']:.2f}" for m in ["ngram", "draft", "hybrid"]
                         if f"{m}_k4" in res)
        print(f"{name:13s} {len(ref):4d} tok  k=4  {line}", flush=True)

    # totals over all prompts
    tot = {}
    for key in next(iter(out["prompts"].values())):
        if key == "tokens":
            continue
        t = sum(r[key]["tokens"] for r in out["prompts"].values())
        s = sum(r[key]["steps"] for r in out["prompts"].values())
        tot[key] = round(t / s, 3)
    out["tokens_per_step_all"] = tot
    print(json.dumps(tot, indent=1))
    p = ROOT / "results" / f"spec_sim{result_suffix(args.model)}.json"
    p.write_text(json.dumps(out, indent=2))
    print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
