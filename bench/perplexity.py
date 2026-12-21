"""Quality of the engine's decode path: WikiText-2 perplexity, llama-perplexity style.

Same protocol as llama.cpp's `llama-perplexity -c 512 --chunks N` so the numbers are
comparable with the GGUF baselines (FINDINGS F16): the test split is concatenated
as raw text, tokenized once (no BOS, as for Qwen2), cut into consecutive 512-token
chunks, and each chunk is scored independently from position 0; only the second half
of each chunk counts: logits at positions 256..510 predicting tokens 257..511, exactly
the positions llama-perplexity scores (tools/perplexity/perplexity.cpp, `first = n_ctx/2`).

Every token goes through the engine's *decode* path (1 token per step, teacher
forced, inside a CUDA graph), so this measures exactly what generation uses,
quantized kernels included. For each configuration it also reports how often its
top-1 prediction equals the FP16 Triton engine's (same positions).

Input: .cache/data/wiki.test.raw (see docs/SETUP.md). Writes results/perplexity.json.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.qwen2 import Qwen2Engine  # noqa: E402
from engine.models import DEFAULT_MODEL, model_dir, result_suffix  # noqa: E402

TEXT = ROOT / ".cache" / "data" / "wiki.test.raw"
CONFIGS = {  # name: (backend, weights)
    "triton_fp16": ("triton", "fp16"),
    "torch_fp16": ("torch", "fp16"),
    "triton_int8_g128": ("triton", "int8"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--chunks", type=int, default=40)
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--model", default=DEFAULT_MODEL, help="folder under models/")
    args = ap.parse_args()
    MODEL_DIR = model_dir(args.model)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    ids = tok(TEXT.read_text(encoding="utf-8"), return_tensors="pt", add_special_tokens=False).input_ids[0]
    n_chunks = min(args.chunks, ids.numel() // args.ctx)
    chunks = ids[: n_chunks * args.ctx].view(n_chunks, args.ctx).clone().cuda()
    # llama-perplexity overwrites each chunk's first token with BOS when the model adds
    # one (Llama 3); Qwen2 adds none, so its chunks are unchanged.
    probe = tok("a").input_ids
    bos = tok.bos_token_id if tok.bos_token_id is not None and probe[0] == tok.bos_token_id else None
    if bos is not None:
        chunks[:, 0] = bos
    first = args.ctx // 2
    print(f"{ids.numel()} tokens, scoring {n_chunks} chunks of {args.ctx} "
          f"(logits at positions {first}..{args.ctx - 2} predict the next token)")

    results, top1_ref = {}, None
    for name in args.configs.split(","):
        backend, weights = CONFIGS[name]
        eng = Qwen2Engine(MODEL_DIR, max_ctx=args.ctx, backend=backend, weights=weights)
        t0 = time.perf_counter()
        nll_all, top1_all = [], []
        for c in chunks:
            nll, top1 = eng.score(c)
            nll_all.append(nll[first:])   # logits at positions first..ctx-2
            top1_all.append(top1[first:])
        nll = torch.cat(nll_all)
        top1 = torch.cat(top1_all)
        mean = nll.mean().item()
        sem = (nll.std().item() / math.sqrt(nll.numel()))
        ppl = math.exp(mean)
        r = {"backend": backend, "weights": weights, "ppl": round(ppl, 4),
             "ppl_pm": round(ppl * sem, 4), "scored_tokens": nll.numel(),
             "seconds": round(time.perf_counter() - t0, 1)}
        if top1_ref is None:
            top1_ref = top1
        else:
            r["top1_agreement_vs_" + next(iter(results))] = round((top1 == top1_ref).float().mean().item(), 4)
        results[name] = r
        print(f"{name:<20} PPL {ppl:8.4f} +- {ppl * sem:.4f}  " +
              " ".join(f"{k}={v}" for k, v in r.items() if k.startswith("top1") or k == "seconds"))
        del eng
        torch.cuda.empty_cache()

    out = ROOT / "results" / f"perplexity{result_suffix(args.model)}.json"
    # Merge with configs measured by earlier runs (one engine per process avoids the
    # memory spill of F25); a config measured again replaces its old entry.
    prev = json.loads(out.read_text(encoding="utf-8"))["configs"] if out.exists() else {}
    out.write_text(json.dumps({"model": args.model, "dataset": "wikitext-2-raw-v1 test", "ctx": args.ctx,
                               "chunks": n_chunks, "bos_per_chunk": bos is not None,
                               "configs": {**prev, **results}}, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
