"""Baseline: Hugging Face transformers, FP16, batch-1 greedy decode.

This is the "naive but standard" reference: eager PyTorch, one kernel launch per op,
Python in the loop. It is the floor the custom engine must beat by a wide margin,
and the reference the custom engine's outputs are checked against.

Measures:
  - decode tok/s over n_gen tokens after a short prompt (CUDA-event timed)
  - fixed per-token overhead estimate = measured ms/token - roofline ms/token

Writes results/hf_decode.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from roofline import achievable_gbps

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "Qwen2.5-0.5B-Instruct"
PROMPT = "Explain in one paragraph why GPUs are fast at matrix multiplication."


def weight_bytes_per_token(model: torch.nn.Module) -> int:
    """All parameters are streamed per token except the input embedding gather.

    Qwen2.5-0.5B ties lm_head to embed_tokens, so the embedding matrix is read in
    full by the LM head and must be counted once.
    """
    seen, total = set(), 0
    for p in model.parameters():
        if p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        total += p.numel() * p.element_size()
    return total


@torch.inference_mode()
def decode(model, input_ids: torch.Tensor, n_gen: int) -> tuple[float, list[int]]:
    out = model(input_ids=input_ids, use_cache=True)
    past = out.past_key_values
    tok = out.logits[:, -1:].argmax(-1)
    tokens = [int(tok)]
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(n_gen - 1):
        out = model(input_ids=tok, past_key_values=past, use_cache=True)
        past = out.past_key_values
        tok = out.logits[:, -1:].argmax(-1)
        tokens.append(int(tok))  # forces a sync per token, as a real sampler does
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return (n_gen - 1) / elapsed, tokens


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-gen", type=int, default=128)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"])
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, dtype=torch.float16, attn_implementation=args.attn
    ).cuda().eval()
    ids = tok(PROMPT, return_tensors="pt").input_ids.cuda()

    decode(model, ids, 16)  # warm-up
    runs = [decode(model, ids, args.n_gen) for _ in range(args.reps)]
    tps = sorted(r[0] for r in runs)[len(runs) // 2]
    text = tok.decode(runs[0][1])

    wbytes = weight_bytes_per_token(model)
    gbps = achievable_gbps()
    roof_ms = wbytes / (gbps * 1e9) * 1e3
    meas_ms = 1e3 / tps
    result = {
        "model": MODEL_DIR.name, "dtype": "float16", "attn": args.attn,
        "torch": torch.__version__, "n_gen": args.n_gen,
        "tok_s": round(tps, 1), "ms_per_token": round(meas_ms, 3),
        "weight_bytes_per_token": wbytes,
        "roofline_tok_s": round(1e3 / roof_ms), "roofline_ms_per_token": round(roof_ms, 3),
        "pct_of_roofline": round(100 * roof_ms / meas_ms, 1),
        "overhead_ms_per_token": round(meas_ms - roof_ms, 3),
        "sample_output": text,
    }
    for k, v in result.items():
        if k != "sample_output":
            print(f"{k:<24} {v}")
    print("sample:", text[:200].replace("\n", " "))
    out = ROOT / "results" / f"hf_decode_{args.attn}.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
