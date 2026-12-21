"""ExLlamaV3 baseline: batch-1 decode speed and WikiText-2 perplexity of EXL3 models.

Runs in the separate venv `.venv-exl3` (torch 2.13 + cu132 and the official exllamav3
Windows wheel; see docs/SETUP.md), because exllamav3's compiled extension is tied to
a torch version the main venv does not use.

Speed: ExLlamaV3's own Generator, greedy (ArgmaxSampler), the same 13-token chat prompt
as bench/engine_decode.py, 128 new tokens (min_new_tokens forces the full length).
Decode tok/s = 127 / (t(128 new) - t(1 new)), so prefill is excluded; median of `reps`
after >= 1.5 s of warm-up (clock ramp-up, FINDINGS F17).

Perplexity: llama-perplexity protocol as bench/perplexity.py (FINDINGS F16): WikiText-2
raw test, 512-token chunks scored independently, logits at positions 256..510.
EXL3 has no separate decode format, so one forward pass per chunk scores the same
weights decode uses.

Usage: .venv-exl3\\Scripts\\python.exe bench\\exl3_bench.py models\\<exl3 dir> [...]
Writes results/exl3_bench.json.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch
from exllamav3 import ArgmaxSampler, Cache, Config, Generator, Model, Tokenizer

ROOT = Path(__file__).resolve().parents[1]
TEXT = ROOT / ".cache" / "data" / "wiki.test.raw"
PROMPT = "Explain why GPUs are fast at matrix multiplication."


def chat_text() -> str:
    # Same chat template text as transformers' apply_chat_template for Qwen2.5
    return ("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful "
            "assistant.<|im_end|>\n<|im_start|>user\n" + PROMPT + "<|im_end|>\n<|im_start|>assistant\n")


def decode_speed(model, cache, tok, reps: int) -> dict:
    gen = Generator(model=model, cache=cache, tokenizer=tok)
    text = chat_text()
    n_prompt = tok.encode(text, encode_special_tokens=True, add_bos=False).shape[-1]
    sampler = ArgmaxSampler()

    def run(n: int) -> float:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen.generate(prompt=text, max_new_tokens=n, min_new_tokens=n, sampler=sampler,
                     stop_conditions=[], completion_only=True, encode_special_tokens=True,
                     add_bos=False)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    t_warm = time.perf_counter()
    while time.perf_counter() - t_warm < 1.5:
        run(128)
    t1 = statistics.median(run(1) for _ in range(reps))
    tps = [127 / (run(128) - t1) for _ in range(reps)]
    return {"prompt_tokens": n_prompt, "decode_tok_s_median": round(statistics.median(tps), 1),
            "decode_tok_s_all": [round(x, 1) for x in tps], "prefill_plus_1_token_s": round(t1, 4)}


@torch.inference_mode()
def perplexity(model, tok, ctx: int, chunks: int) -> dict:
    ids = tok.encode(TEXT.read_text(encoding="utf-8"), add_bos=False)[0]
    n = min(chunks, ids.numel() // ctx)
    first = ctx // 2
    nll = []
    for c in ids[: n * ctx].view(n, ctx):
        logits = model.forward(c[None], {"attn_mode": "flash_attn_nc"})[0].float()
        lp = torch.log_softmax(logits[first:ctx - 1], dim=-1)
        nll.append(-lp.gather(1, c[first + 1:].cuda()[:, None])[:, 0])
    nll = torch.cat(nll)
    ppl = math.exp(nll.mean().item())
    return {"tokens_total": ids.numel(), "chunks": n, "ppl": round(ppl, 4),
            "ppl_pm": round(ppl * nll.std().item() / math.sqrt(nll.numel()), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--chunks", type=int, default=40)
    ap.add_argument("--no-ppl", action="store_true")
    args = ap.parse_args()
    out = ROOT / "results" / "exl3_bench.json"
    results = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    for m in args.models:
        d = Path(m)
        config = Config.from_directory(str(d))
        model = Model.from_config(config)
        cache = Cache(model, max_num_tokens=2048)
        model.load()
        tok = Tokenizer.from_config(config)
        r = {"model_dir": d.name, "torch": torch.__version__, **decode_speed(model, cache, tok, args.reps)}
        if not args.no_ppl:
            r.update(perplexity(model, tok, 512, args.chunks))
        print(d.name, json.dumps(r))
        results[d.name] = {**results.get(d.name, {}), **r}  # keep ppl from an earlier run
        model.unload()
        del model, cache
        torch.cuda.empty_cache()
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
