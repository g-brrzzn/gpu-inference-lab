"""Parallel sampling (engine/parallel.py): batched attention over per-sequence caches,
and the sampler against greedy decoding at a near-zero temperature."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import speculative as sp  # noqa: E402

MODEL = ROOT / "models" / "Qwen2.5-0.5B-Instruct"


@pytest.mark.parametrize("B", [2, 5, 16])
def test_batched_attention(B):
    torch.manual_seed(0)
    H, KVH, HD, C = 14, 2, 64, 512
    att = sp.MultiAttention(H, KVH, HD, C, 1, "cuda", max_b=B)
    kv = torch.randn(B, 2, KVH, C, HD, device="cuda", dtype=torch.float16)
    q = torch.randn(B, H, HD, device="cuda", dtype=torch.float16)
    pos = torch.randint(0, C, (B,), device="cuda")
    o = att(q, kv[0, 0], kv[0, 1], pos, 1, B=B, cache_stride=kv.stride(0)).float()
    for b in range(B):
        k = kv[b, 0].repeat_interleave(H // KVH, 0).float()
        v = kv[b, 1].repeat_interleave(H // KVH, 0).float()
        sc = torch.einsum("hd,hcd->hc", q[b].float(), k) * HD ** -0.5
        sc = sc.masked_fill(torch.arange(C, device="cuda")[None] > pos[b], float("-inf"))
        ref = torch.einsum("hc,hcd->hd", sc.softmax(-1), v)
        assert (o[b] - ref).abs().max().item() < 2e-3


@pytest.mark.skipif(not (MODEL / "model.safetensors").exists(), reason="model not downloaded")
def test_sampler_matches_greedy_at_low_temperature():
    from engine.parallel import ParallelSampler
    from engine.qwen2 import Qwen2Engine
    eng = Qwen2Engine(MODEL, max_ctx=512, backend="triton", weights="int8")
    prompt = torch.tensor([151644, 872, 198, 3838, 374, 220, 17, 10, 17, 30, 151645, 198, 151644, 77091, 198],
                          device="cuda")
    greedy = eng.generate(prompt, 24)
    sm = ParallelSampler(eng, 3, temperature=1e-4)
    sm.start(prompt)
    seqs, _ = sm.run(24, [151645])
    for s in seqs:
        n = min(len(s), 24)
        assert s[:n] == greedy[:n]


@pytest.mark.skipif(not (MODEL / "model.safetensors").exists(), reason="model not downloaded")
def test_run_stops_when_told():
    from engine.parallel import ParallelSampler
    from engine.qwen2 import Qwen2Engine
    eng = Qwen2Engine(MODEL, max_ctx=512, backend="triton", weights="int8")
    prompt = torch.tensor([151644, 872, 198, 3838, 374, 220, 17, 10, 17, 30, 151645, 198, 151644, 77091, 198],
                          device="cuda")
    sm = ParallelSampler(eng, 4, temperature=1.0)
    seen = []

    def one_is_enough(finished):
        seen.append(dict(finished))
        return True

    sm.start(prompt)
    seqs, steps = sm.run(256, [151645], check_every=8, stop_when=one_is_enough)
    assert len(seen) == 1 and steps < 256
    for b, s in seen[0].items():
        assert seqs[b] == s and s[-1] == 151645 and 151645 not in s[:-1]
