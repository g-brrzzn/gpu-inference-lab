"""Speculative decoding pieces (engine/speculative.py): the multi-token INT8 matmul and
attention against references, the multi-token forward against the prefill forward, and
the speculative loop against plain greedy decoding."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import speculative as sp  # noqa: E402
from engine.triton_kernels import dequantize_int8, quantize_int8  # noqa: E402

TARGET = ROOT / "models" / "Qwen2.5-1.5B-Instruct"
DRAFT = ROOT / "models" / "Qwen2.5-0.5B-Instruct"
have_models = (TARGET / "model.safetensors").exists() and (DRAFT / "model.safetensors").exists()


@pytest.mark.parametrize("N,K,M", [(2048, 1536, 5), (1536, 8960, 9), (896, 4864, 2), (300, 896, 16), (1152, 896, 1), (2048, 1536, 32), (1536, 8960, 20)])
@pytest.mark.parametrize("split", [1, 2])
def test_mm_int8(N, K, M, split):
    torch.manual_seed(0)
    if (K // 128) % split:
        pytest.skip("split must hold whole groups")
    q, s = quantize_int8(torch.randn(N, K, device="cuda", dtype=torch.float16) * 0.02)
    x = torch.randn(M, K, device="cuda", dtype=torch.float16)
    ref = x.float() @ dequantize_int8(q, s).t()
    out = torch.zeros(M, N, device="cuda") if split > 1 else None
    y = sp.mm_int8(x, q, s, out, (32, split, 4, 2)).float()
    assert ((y - ref).abs().max() / ref.abs().max()).item() < 2e-3
    if split == 1:  # residual epilogue, in place
        r = torch.randn(M, N, device="cuda", dtype=torch.float16)
        r0 = r.float()  # r is overwritten in place
        z = sp.mm_int8(x, q, s, r, (32, 1, 4, 2), res=r).float()
        assert ((z - ref - r0).abs().max() / ref.abs().max()).item() < 2e-3


@pytest.mark.parametrize("H,KVH,HD", [(12, 2, 128), (14, 2, 64), (32, 8, 64)])
@pytest.mark.parametrize("T,p0", [(1, 0), (5, 300), (9, 63), (16, 1000)])
def test_multi_attention(H, KVH, HD, T, p0):
    torch.manual_seed(0)
    C = 1024 + 64
    if (T * (H // KVH)) > 128:
        pytest.skip("rows beyond one tile")
    att = sp.MultiAttention(H, KVH, HD, C, 16, "cuda")
    kc = torch.randn(KVH, C, HD, device="cuda", dtype=torch.float16)
    vc = torch.randn_like(kc)
    q = torch.randn(T, H, HD, device="cuda", dtype=torch.float16)
    o = att(q, kc, vc, torch.tensor([p0], device="cuda"), T).float()
    k, v = kc.repeat_interleave(H // KVH, 0).float(), vc.repeat_interleave(H // KVH, 0).float()
    sc = torch.einsum("thd,hcd->thc", q.float(), k) * HD ** -0.5
    pos = p0 + torch.arange(T, device="cuda")
    sc = sc.masked_fill(torch.arange(C, device="cuda")[None, None] > pos[:, None, None], float("-inf"))
    ref = torch.einsum("thc,hcd->thd", sc.softmax(-1), v)
    assert (o - ref).abs().max().item() < 2e-3


@pytest.mark.skipif(not have_models, reason="models not downloaded")
def test_forward_multi_and_speculative_loop():
    from engine.qwen2 import Qwen2Engine
    t = Qwen2Engine(TARGET, max_ctx=512, backend="triton", weights="int8")
    d = Qwen2Engine(DRAFT, max_ctx=512, backend="triton", weights="int8")
    zero = torch.zeros(1, dtype=torch.long, device="cuda")
    toks = torch.randint(100, 20000, (40,), device="cuda")
    with torch.inference_mode():
        for eng in (t, d):  # last 3 positions: multi-token pass vs the prefill forward
            eng.forward(toks[:37], zero)
            lg = sp.forward_multi(eng, toks[37:], 37 + torch.arange(3, device="cuda")).float()
            ref = eng.forward(toks, zero).float()
            assert (lg[-1] - ref).abs().max().item() < 0.5
        prompt = torch.tensor([151644, 872, 198, 7985, 264, 13027, 729, 429, 4675, 279, 79683, 1372, 13,
                               151645, 198, 151644, 77091, 198], device="cuda")  # chat: a Fibonacci function
        plain = t.generate(prompt, 64)
        dec = sp.SpecDecoder(t, d, k=4)
        spec = dec.generate(prompt, 64)
    assert spec == plain
    assert dec.stats()["tokens_per_round"] > 2.0
