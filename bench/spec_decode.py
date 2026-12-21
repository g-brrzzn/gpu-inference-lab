"""On-GPU speculative decoding (engine/speculative.py) against the engine's plain decode,
on the bench/spec_sim.py prompts: decode speed (prefill excluded for both) and whether
the generated tokens are the same.

Target and draft are INT8 engines. Per prompt and per method: prefill, then a 1.5 s
clock warm-up of that method's decode (F17), prefill again, then the timed decode of
n_gen tokens. A token mismatch is reported with the target's top-2 logit gap at that
point (a near-tie flip is a numerical difference, not a bug).

Usage: python bench/spec_decode.py [--model Qwen2.5-1.5B-Instruct] [--draft Qwen2.5-0.5B-Instruct]
                                   [--ks 3,4,6] [--n-gen 256]
Writes results/spec_decode{suffix}.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.spec_sim import PROMPTS  # noqa: E402
from engine.models import ROOT, model_dir, result_suffix  # noqa: E402
from engine.qwen2 import Qwen2Engine  # noqa: E402
from engine.speculative import SpecDecoder  # noqa: E402


def warm(fn, seconds=1.5):
    t_end = time.perf_counter() + seconds
    while time.perf_counter() < t_end:
        fn()
    torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen2.5-1.5B-Instruct")
    ap.add_argument("--draft", default="Qwen2.5-0.5B-Instruct")
    ap.add_argument("--ks", default="3,4,6")
    ap.add_argument("--n-gen", type=int, default=256)
    args = ap.parse_args()
    ks = [int(k) for k in args.ks.split(",")]
    tok = AutoTokenizer.from_pretrained(model_dir(args.model))
    T = Qwen2Engine(model_dir(args.model), max_ctx=1024, backend="triton", weights="int8")
    D = Qwen2Engine(model_dir(args.draft), max_ctx=1024, backend="triton", weights="int8")
    decs = {k: SpecDecoder(T, D, k) for k in ks}
    n = args.n_gen
    res = {"model": args.model, "draft": args.draft, "n_gen": n, "weights": "int8 g128", "prompts": {}}
    with torch.inference_mode():
        for name, text in PROMPTS.items():
            chat = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                           tokenize=False)
            prompt = torch.tensor(tok(chat, add_special_tokens=False).input_ids, device="cuda")
            r = {}
            # plain decode (the engine's 1-token CUDA graph)
            T.generate(prompt, 8)
            warm(lambda: [T.graph.replay() for _ in range(64)] and T.prefill(prompt))
            T.prefill(prompt)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n):
                T.graph.replay()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            ref = T.out_tokens[len(prompt):len(prompt) + n].tolist()
            r["plain"] = {"tok_s": round(n / dt, 1)}
            for k, sd in decs.items():
                sd.start(prompt)
                warm(lambda: sd.run(64) and sd.start(prompt))
                sd.start(prompt)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = sd.run(n)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                st = sd.stats()
                produced = int(T.pos) - len(prompt)  # rounds overshoot n a little
                mis = next((i for i, (a, b) in enumerate(zip(ref, out)) if a != b), None)
                entry = {"tok_s": round(produced / dt, 1), "tokens_per_round": round(st["tokens_per_round"], 3),
                         "first_mismatch": mis}
                if mis is not None:  # target's top-2 logit gap for the mismatched token
                    ctx = torch.cat([prompt, torch.tensor(ref[:mis], device="cuda")])
                    lg = T.forward(ctx, torch.zeros(1, dtype=torch.long, device="cuda")).float()
                    top = lg.topk(2).values
                    entry["gap_at_mismatch"] = round((top[0] - top[1]).item(), 4)
                r[f"spec_k{k}"] = entry
            res["prompts"][name] = r
            print(f"{name:13s} plain {r['plain']['tok_s']:6.1f}  " + "  ".join(
                f"k{k} {r[f'spec_k{k}']['tok_s']:6.1f} ({r[f'spec_k{k}']['tokens_per_round']:.2f}/r"
                + (f", diff@{r[f'spec_k{k}']['first_mismatch']} gap {r[f'spec_k{k}'].get('gap_at_mismatch')}"
                   if r[f'spec_k{k}']['first_mismatch'] is not None else "") + ")" for k in ks), flush=True)
    # harmonic totals: time-weighted over all prompts
    keys = ["plain"] + [f"spec_k{k}" for k in ks]
    res["tok_s_all"] = {key: round(len(PROMPTS) / sum(1 / p[key]["tok_s"] for p in res["prompts"].values()), 1)
                        for key in keys}
    print(res["tok_s_all"])
    p = ROOT / "results" / f"spec_decode{result_suffix(args.model)}.json"
    p.write_text(json.dumps(res, indent=2))
    print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
