"""Offline: can parallel answers to one prompt draft for each other?

Generates 8 sampled answers per GSM8K problem (Qwen2.5-1.5B INT8, temperature 0.7) and
replays them as if all 8 advanced together with multi-token verification. A proposal is
the k tokens that followed the latest occurrence of the sequence's last n tokens
(n = 4..2) in a text source; tokens are accepted while they equal the tokens the
sequence really sampled (exact for sampling when the noise is fixed per position).
Sources: `own` = prompt + the sequence's own past; `siblings` = the other answers' past
too, up to what each had produced at that round. No model proposes anything.

Reports, over whole runs (until the longest answer ends), rounds against plain steps:
the largest speedup possible if verifying k + 1 tokens per sequence cost the same as one.

Usage: python bench/sibling_draft_sim.py [--problems 40]
Writes results/sibling_draft_sim.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.parallel_votes import DATA, MAX_NEW, SUFFIX  # noqa: E402
from engine.models import ROOT, model_dir  # noqa: E402
from engine.parallel import ParallelSampler  # noqa: E402
from engine.qwen2 import Qwen2Engine  # noqa: E402

MODEL, N = "Qwen2.5-1.5B-Instruct", 8


def replay(prompt: list[int], seqs: list[list[int]], k: int, siblings: bool) -> tuple[int, int, int]:
    """Returns (rounds until all answers end, tokens produced, sequence-rounds used)."""
    pos = [1] * len(seqs)  # the first token comes from the prefill
    tables: list[dict] = [{} for _ in seqs]  # per source: n-gram -> index after it
    texts = [prompt + s for s in seqs]
    L = len(prompt)
    done_idx = [0] * len(seqs)
    rounds = used = 0
    while any(p < len(s) for p, s in zip(pos, seqs)):
        for b, t in enumerate(texts):  # index what each sequence has produced so far
            for e in range(done_idx[b] + 1, L + pos[b]):
                for n in (2, 3, 4):
                    if e >= n:
                        tables[b][tuple(t[e - n:e])] = e  # t[e] follows and is already known
            done_idx[b] = L + pos[b] - 1
        avail = [L + p for p in pos]
        for b, s in enumerate(seqs):
            if pos[b] >= len(s):
                continue
            ctx = texts[b][:avail[b]]
            guess = []
            for n in (4, 3, 2):
                key = tuple(ctx[-n:])
                order = [b] + ([o for o in range(len(seqs)) if o != b] if siblings else [])
                hits = [(o, tables[o][key]) for o in order if key in tables[o]]
                if hits:
                    o, e = hits[0]
                    guess = texts[o][e:min(e + k, avail[o])]
                    break
            a = 0
            while a < len(guess) and pos[b] + a < len(s) and guess[a] == s[pos[b] + a]:
                a += 1
            pos[b] = min(len(s), pos[b] + a + 1)
            used += 1
        rounds += 1
    return rounds, sum(len(s) - 1 for s in seqs), used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", type=int, default=40)
    args = ap.parse_args()
    torch.manual_seed(2)
    tok = AutoTokenizer.from_pretrained(model_dir(MODEL))
    eng = Qwen2Engine(model_dir(MODEL), max_ctx=1024, backend="triton", weights="int8")
    sm = ParallelSampler(eng, N, 0.7)
    data = []
    for q in pd.read_parquet(DATA).iloc[:args.problems]["question"]:
        chat = tok.apply_chat_template([{"role": "user", "content": q + SUFFIX}], add_generation_prompt=True,
                                       tokenize=False)
        ids = tok(chat, add_special_tokens=False).input_ids
        sm.start(torch.tensor(ids, device="cuda"))
        data.append((ids, sm.run(MAX_NEW, [tok.eos_token_id])[0]))
    steps = sum(max(len(s) for s in seqs) - 1 for _, seqs in data)
    out = {"model": MODEL, "n_answers": N, "problems": len(data), "plain_steps": steps, "rows": []}
    for siblings in (False, True):
        for k in (1, 3, 7):
            r = [replay(ids, seqs, k, siblings) for ids, seqs in data]
            row = {"source": "siblings" if siblings else "own", "k": k,
                   "tokens_per_round": round(sum(x[1] for x in r) / sum(x[2] for x in r), 3),
                   "steps_over_rounds": round(steps / sum(x[0] for x in r), 3)}
            out["rows"].append(row)
            print(row, flush=True)
    (ROOT / "results" / "sibling_draft_sim.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
