"""Custom engine (engine/qwen2.py): correctness against transformers, then decode speed.

Correctness (FP16, greedy):
  - prefill logits vs transformers: max |diff| and whether argmax agrees
  - generated tokens vs transformers' generate(): length of the common prefix, in
    every decode mode. FP16 kernels differ, so a late divergence on a near-tie is
    possible; it is reported, not hidden.

Speed: decode tok/s over n_gen tokens after the prompt, per mode:
  eager       Python calls the step each token
  graph       CUDA graph replay, no host sync until the end
  graph_sync  CUDA graph replay + read the token each step (streaming UI)

Writes results/engine_decode.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.qwen2 import Qwen2Engine  # noqa: E402
from engine.models import DEFAULT_MODEL, model_dir, result_suffix  # noqa: E402

from roofline import achievable_gbps  # noqa: E402

MODEL_DIR = model_dir(DEFAULT_MODEL)  # replaced by --model in main()
PROMPT = "Explain in one paragraph why GPUs are fast at matrix multiplication."
MODES = ("eager", "graph", "graph_sync")


@torch.inference_mode()
def reference(ids: torch.Tensor, n_gen: int):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float16,
                                                 attn_implementation="sdpa").cuda().eval()
    # Plain greedy loop, not model.generate(): generate() applies the model's
    # generation_config (Qwen2.5 sets repetition_penalty=1.1) even with do_sample=False.
    out = model(input_ids=ids[None], use_cache=True)
    logits = out.logits[0, -1].float()
    def top2_gap(lg: torch.Tensor) -> float:
        t = lg[0, -1].float().topk(2).values
        return float(t[0] - t[1])

    past, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
    tokens, gaps = [int(nxt)], [top2_gap(out.logits)]
    for _ in range(n_gen - 1):
        out = model(input_ids=nxt, past_key_values=past, use_cache=True)
        past, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
        tokens.append(int(nxt))
        gaps.append(top2_gap(out.logits))
    del model
    torch.cuda.empty_cache()
    return logits, tokens, gaps


def common_prefix(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


@torch.inference_mode()
def time_decode(eng: Qwen2Engine, ids: torch.Tensor, n_gen: int, mode: str, reps: int) -> float:
    """Median decode tok/s (prefill excluded)."""
    if mode != "eager" and eng.graph is None:
        eng.prefill(ids)
        eng.capture()
    # Warm-up: the GPU needs ~1 s of steady load to reach full clocks; a fast decode
    # (INT8: ~0.18 s per 128 tokens) otherwise finishes its runs at ramp-up clocks and
    # reads ~2x slow (FINDINGS F17). Repeat whole runs (prefill resets pos, so the KV
    # cache never overflows max_ctx) for >= 1.5 s.
    t_warm = time.perf_counter()
    while time.perf_counter() - t_warm < 1.5:
        eng.prefill(ids)
        for _ in range(n_gen):
            if mode == "eager":
                eng._step()
            else:
                eng.graph.replay()
        torch.cuda.synchronize()
    runs = []
    for _ in range(reps + 1):
        eng.prefill(ids)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_gen):
            if mode == "eager":
                eng._step()
            else:
                eng.graph.replay()
                if mode == "graph_sync":
                    int(eng.tok)
        torch.cuda.synchronize()
        runs.append(n_gen / (time.perf_counter() - t0))
    runs = sorted(runs[1:])  # first run is warm-up
    return runs[len(runs) // 2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-gen", type=int, default=128)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--max-ctx", type=int, default=512)
    ap.add_argument("--backend", default="torch", help="engine backend: torch | compile | triton")
    ap.add_argument("--weights", default="fp16", help="fp16 | int8 (triton backend only)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="folder under models/")
    args = ap.parse_args()
    global MODEL_DIR
    MODEL_DIR = model_dir(args.model)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    ids = tok(PROMPT, return_tensors="pt").input_ids[0].cuda()

    ref_logits, ref_tokens, ref_gaps = reference(ids, args.n_gen)
    eng = Qwen2Engine(MODEL_DIR, max_ctx=args.max_ctx, backend=args.backend, weights=args.weights)

    eng.pos.zero_()
    with torch.inference_mode():
        logits = eng.forward(ids, eng.pos).float()
    diff = (logits - ref_logits).abs().max().item()
    same_argmax = int(logits.argmax()) == int(ref_logits.argmax())
    print(f"prefill logits: max|diff| = {diff:.4f}, argmax agrees: {same_argmax}")

    result = {"model": MODEL_DIR.name, "dtype": "float16", "torch": torch.__version__, "backend": args.backend, "weights": args.weights,
              "max_ctx": args.max_ctx, "n_gen": args.n_gen, "prompt_tokens": int(ids.shape[0]),
              "prefill_logits_max_abs_diff": round(diff, 4), "prefill_argmax_agrees": same_argmax,
              "modes": {}}
    for mode in MODES:
        toks = eng.generate(ids, args.n_gen, mode=mode)
        match = common_prefix(toks, ref_tokens)
        result["modes"][mode] = {"tokens_matching_reference": match}
        print(f"{mode:<11} tokens matching transformers: {match}/{args.n_gen}")
        if mode == "graph" and match < args.n_gen:
            # A divergence on a near-tie (small top-1/top-2 logit gap in the reference)
            # is FP16 rounding, not a bug. Typical gaps elsewhere are reported for scale.
            gap = ref_gaps[match]
            med = sorted(ref_gaps)[len(ref_gaps) // 2]
            result["divergence"] = {"at_token": match, "reference_top2_logit_gap": round(gap, 4),
                                    "median_top2_gap": round(med, 4)}
            print(f"   diverges at token {match}: reference top-2 logit gap {gap:.4f} "
                  f"(median gap over the run {med:.3f})")
            print("   ref :", tok.decode(ref_tokens[max(0, match - 5):match + 5]))
            print("   ours:", tok.decode(toks[max(0, match - 5):match + 5]))
    result["sample_output"] = tok.decode(eng.generate(ids, args.n_gen, mode="graph"))

    gbps = achievable_gbps()
    wbytes = eng.weight_bytes_per_token()
    roof = gbps * 1e9 / wbytes
    result.update({"weight_bytes_per_token": wbytes, "roofline_tok_s": round(roof)})
    print(f"\nroofline (weights only): {roof:.0f} tok/s")
    for mode in MODES:
        tps = time_decode(eng, ids, args.n_gen, mode, args.reps)
        result["modes"][mode].update({"tok_s": round(tps, 1), "pct_of_roofline": round(100 * tps / roof, 1)})
        print(f"{mode:<11} {tps:8.1f} tok/s  ({100 * tps / roof:.1f}% of roofline)")

    suffix = "" if args.backend == "torch" else f"_{args.backend}"
    suffix += "" if args.weights == "fp16" else f"_{args.weights}"
    suffix += result_suffix(args.model)
    out = ROOT / "results" / f"engine_decode{suffix}.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
