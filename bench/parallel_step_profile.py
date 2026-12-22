"""Where a ParallelSampler step spends its time, by timing its parts as CUDA graphs.

Parts: guess lookup, model forward, sampling (Gumbel noise and argmax over the
vocabulary). Each part is replayed for about half a second after a warm-up.
Usage: python bench/parallel_step_profile.py. Writes
results/parallel_step_profile_qwen2.5-1.5b.json."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.models import ROOT, model_dir  # noqa: E402
from engine.parallel import ParallelSampler  # noqa: E402
from engine.qwen2 import Qwen2Engine  # noqa: E402
from engine.speculative import _lin, forward_tokens  # noqa: E402


def timed(fn) -> float:
    fn()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for reps in (100, 100):  # the first pass brings the clocks up
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            g.replay()
        torch.cuda.synchronize()
    return round((time.perf_counter() - t0) / reps * 1e3, 3)


def main():
    eng = Qwen2Engine(model_dir("Qwen2.5-1.5B-Instruct"), max_ctx=1024, backend="triton", weights="int8")
    prompt = torch.randint(100, 20000, (200,), device="cuda")
    out = {}
    for d in (1, 3):
        sm = ParallelSampler(eng, 8, 0.7, draft=d, stop_ids=(151645,))
        sm.start(prompt)
        rows = 8 * (1 + d)
        with torch.inference_mode():
            toks = torch.randint(100, 20000, (rows,), device="cuda")
            q_pos = (sm.pos.view(-1, 1) + sm.ar).view(-1)
            logits = torch.randn(rows, eng.cfg.vocab, device="cuda", dtype=torch.float16)

            def matmuls(rows=rows):
                for W in eng.decode_weights:
                    for w in W.values():
                        _lin(xs[w[0].shape[1]], w)
            xs = {w[0].shape[1]: torch.randn(rows, w[0].shape[1], device="cuda", dtype=torch.float16)
                  for W in eng.decode_weights for w in W.values()}
            t_end = time.perf_counter() + 1.5
            while time.perf_counter() < t_end:
                sm.graph.replay()
            out[rows] = {
                "forward": timed(lambda: forward_tokens(eng, toks, q_pos, sm.kv, sm.att, B=8)),
                "forward_matmuls": timed(matmuls),
                "sampling": timed(lambda: sm._sample(logits)),
                "guess_lookup": timed(sm._propose)}
        print(rows, "rows", out[rows], flush=True)
    (ROOT / "results" / "parallel_step_profile_qwen2.5-1.5b.json").write_text(json.dumps(
        {"unit": "ms", "parts_by_rows": out}, indent=1))


if __name__ == "__main__":
    main()
