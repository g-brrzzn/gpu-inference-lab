"""Unit tests: each Triton decode kernel against a PyTorch reference.

Run: .venv\\Scripts\\python.exe -m pytest tests -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import triton_kernels as tk  # noqa: E402

DEV = "cuda"
H, KVH, HD = 14, 2, 64


def rms_ref(x, w, eps=1e-6):
    xf = x.float()
    return w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).half()


# Both GEMV code paths: a K loop (BLOCK_K < K) and the single-tile path (BLOCK_K >= K).
LOOP = {"BLOCK_N": 4, "BLOCK_K": 128, "num_warps": 4, "num_stages": 2}
ONE_TILE = {"BLOCK_N": 4, "BLOCK_K": 8192, "num_warps": 8, "num_stages": 2}
CONFIGS = pytest.mark.parametrize("cfg", [None, LOOP, ONE_TILE], ids=["table", "loop", "one_tile"])


@pytest.mark.parametrize("N,K", [(1152, 896), (896, 896), (896, 4864), (151936, 896), (100, 300)])
@pytest.mark.parametrize("norm", [False, True])
@CONFIGS
def test_gemv(N, K, norm, cfg):
    torch.manual_seed(0)
    w = (torch.randn(N, K, device=DEV) * 0.05).half()
    x = torch.randn(K, device=DEV).half()
    nw = torch.rand(K, device=DEV).half() + 0.5
    b = torch.randn(N, device=DEV).half()
    y = torch.empty(N, device=DEV, dtype=torch.float16)
    tk.gemv(w, x, y, norm_w=nw if norm else None, bias=b, config=cfg)
    xin = rms_ref(x, nw) if norm else x
    ref = (w.float() @ xin.float() + b.float()).half()
    torch.testing.assert_close(y, ref, atol=2e-2, rtol=1e-2)


@CONFIGS
def test_gemv_residual(cfg):
    torch.manual_seed(1)
    w = (torch.randn(896, 4864, device=DEV) * 0.02).half()
    h = torch.randn(4864, device=DEV).half()
    x = torch.randn(896, device=DEV).half()
    ref = x + (w.float() @ h.float()).half()
    tk.gemv(w, h, x, add_residual=True, config=cfg)
    torch.testing.assert_close(x, ref, atol=2e-2, rtol=1e-2)


@CONFIGS
def test_gemv_glu(cfg):
    torch.manual_seed(2)
    I, K = 4864, 896
    w = (torch.randn(2 * I, K, device=DEV) * 0.05).half()
    x = torch.randn(K, device=DEV).half()
    nw = torch.rand(K, device=DEV).half() + 0.5
    y = torch.empty(I, device=DEV, dtype=torch.float16)
    tk.gemv(w, x, y, norm_w=nw, glu=True, config=cfg)
    gu = (w.float() @ rms_ref(x, nw).float()).half()
    ref = F.silu(gu[:I]) * gu[I:]
    torch.testing.assert_close(y, ref, atol=2e-2, rtol=1e-2)


@pytest.mark.parametrize("N,K", [(1152, 896), (896, 4864), (151936, 896)])
@pytest.mark.parametrize("norm", [False, True])
@CONFIGS
def test_gemv_int8(N, K, norm, cfg):
    torch.manual_seed(3)
    w = (torch.randn(N, K, device=DEV) * 0.05).half()
    q, s = tk.quantize_int8(w, 128)
    # quantisation error itself is small and bounded by half a step per group
    deq = tk.dequantize_int8(q, s)
    step = s.float().repeat_interleave(128, dim=1)
    assert ((deq - w.float()).abs() <= 0.5 * step + 1e-6).all()
    x = torch.randn(K, device=DEV).half()
    nw = torch.rand(K, device=DEV).half() + 0.5
    b = torch.randn(N, device=DEV).half()
    y = torch.empty(N, device=DEV, dtype=torch.float16)
    tk.gemv(q, x, y, norm_w=nw if norm else None, bias=b, scales=s, config=cfg)
    xin = rms_ref(x, nw) if norm else x
    ref = (deq @ xin.float() + b.float()).half()
    torch.testing.assert_close(y, ref, atol=2e-2, rtol=1e-2)


@CONFIGS
def test_gemv_int8_glu_residual(cfg):
    torch.manual_seed(4)
    I, K = 4864, 896
    w = (torch.randn(2 * I, K, device=DEV) * 0.05).half()
    q, s = tk.quantize_int8(w)
    x = torch.randn(K, device=DEV).half()
    nw = torch.rand(K, device=DEV).half() + 0.5
    h = torch.empty(I, device=DEV, dtype=torch.float16)
    tk.gemv(q, x, h, norm_w=nw, glu=True, scales=s, config=cfg)
    gu = (tk.dequantize_int8(q, s) @ rms_ref(x, nw).float()).half()
    torch.testing.assert_close(h, F.silu(gu[:I]) * gu[I:], atol=2e-2, rtol=1e-2)

    wd = (torch.randn(K, I, device=DEV) * 0.02).half()
    qd, sd = tk.quantize_int8(wd)
    res = torch.randn(K, device=DEV).half()
    ref = res + (tk.dequantize_int8(qd, sd) @ h.float()).half()
    tk.gemv(qd, h, res, add_residual=True, scales=sd, config=cfg)
    torch.testing.assert_close(res, ref, atol=2e-2, rtol=1e-2)


def _rope_ref(x, cos, sin):
    half = x.shape[-1] // 2
    rot = torch.cat([-x[..., half:], x[..., :half]], -1)
    return x * cos + rot * sin


@pytest.mark.parametrize("fused", [True, False], ids=["fused", "split_combine"])
@pytest.mark.parametrize("pos", [0, 5, 63, 64, 300, 511])
def test_rope_kv_and_attention(pos, fused):
    torch.manual_seed(pos)
    max_ctx = 512
    inv = 1.0 / (1e6 ** (torch.arange(0, HD, 2, device=DEV).float() / HD))
    fr = torch.outer(torch.arange(max_ctx, device=DEV).float(), inv)
    emb = torch.cat([fr, fr], -1)
    cos, sin = emb.cos().half(), emb.sin().half()

    kc = torch.randn(KVH, max_ctx, HD, device=DEV).half()
    vc = torch.randn(KVH, max_ctx, HD, device=DEV).half()
    qkv = torch.randn((H + 2 * KVH) * HD, device=DEV).half()
    q_rot = torch.empty(H * HD, device=DEV, dtype=torch.float16)
    pos_t = torch.tensor([pos], device=DEV)
    kc_ref, vc_ref = kc.clone(), vc.clone()

    tk.rope_kv_write(qkv, q_rot, kc, vc, cos, sin, pos_t, H, KVH, HD, max_ctx)

    q = qkv[:H * HD].view(H, HD)
    k = qkv[H * HD:(H + KVH) * HD].view(KVH, HD)
    v = qkv[(H + KVH) * HD:].view(KVH, HD)
    q_ref = _rope_ref(q, cos[pos], sin[pos])
    kc_ref[:, pos] = _rope_ref(k, cos[pos], sin[pos])
    vc_ref[:, pos] = v
    torch.testing.assert_close(q_rot.view(H, HD), q_ref, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(kc, kc_ref, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(vc, vc_ref)

    attn = tk.DecodeAttention(H, KVH, HD, max_ctx, DEV, fused=fused)
    out = torch.empty(H * HD, device=DEV, dtype=torch.float16)
    for _ in range(3):  # repeated calls: the fused counter must reset itself
        out.zero_()
        attn(q_rot, kc, vc, out, pos_t)
    assert int(attn.counter.sum()) == 0
    kk = kc[:, :pos + 1].repeat_interleave(H // KVH, 0).float()
    vv = vc[:, :pos + 1].repeat_interleave(H // KVH, 0).float()
    s = torch.einsum("hd,htd->ht", q_rot.view(H, HD).float(), kk) * HD ** -0.5
    ref = torch.einsum("ht,htd->hd", s.softmax(-1), vv).half()
    torch.testing.assert_close(out.view(H, HD), ref, atol=3e-3, rtol=3e-3)


@CONFIGS
@pytest.mark.parametrize("quant", [False, True])
@pytest.mark.parametrize("pos", [0, 77])
def test_gemv_rope_fused(cfg, quant, pos):
    """QKV GEMV with the RoPE/KV epilogue == plain GEMV followed by rope_kv_write."""
    torch.manual_seed(pos + 10 * quant)
    max_ctx, K = 512, 896
    rows = (H + 2 * KVH) * HD
    inv = 1.0 / (1e6 ** (torch.arange(0, HD, 2, device=DEV).float() / HD))
    emb = torch.outer(torch.arange(max_ctx, device=DEV).float(), inv).repeat(1, 2)
    cos, sin = emb.cos().half(), emb.sin().half()
    w = (torch.randn(rows, K, device=DEV) * 0.02).half()
    b = (torch.randn(rows, device=DEV) * 0.1).half()
    x = torch.randn(K, device=DEV).half()
    nw = torch.rand(K, device=DEV).half()
    pos_t = torch.tensor([pos], device=DEV)
    order = tk.rope_pair_order(H + 2 * KVH, HD, DEV)
    if quant:
        q, s = tk.quantize_int8(w)
        args_ref, args_fused = (q, s), (q[order].contiguous(), s[order].contiguous())
    else:
        args_ref, args_fused = (w, None), (w[order].contiguous(), None)

    # reference: unfused GEMV (default config) + separate RoPE/KV kernel
    qkv = torch.empty(rows, device=DEV, dtype=torch.float16)
    tk.gemv(args_ref[0], x, qkv, norm_w=nw, bias=b, scales=args_ref[1])
    q_ref = torch.empty(H * HD, device=DEV, dtype=torch.float16)
    kc_ref = torch.zeros(KVH, max_ctx, HD, device=DEV, dtype=torch.float16)
    vc_ref = torch.zeros_like(kc_ref)
    tk.rope_kv_write(qkv, q_ref, kc_ref, vc_ref, cos, sin, pos_t, H, KVH, HD, max_ctx)

    q_rot = torch.empty_like(q_ref)
    kc, vc = torch.zeros_like(kc_ref), torch.zeros_like(vc_ref)
    rope = dict(q_rot=q_rot, k_cache=kc, v_cache=vc, cos=cos, sin=sin, pos=pos_t,
                heads=H, kv_heads=KVH, head_dim=HD, max_ctx=max_ctx)
    tk.gemv(args_fused[0], x, qkv, norm_w=nw, bias=b[order].contiguous(), scales=args_fused[1],
            config=cfg, rope=rope)
    # GEMV configs differ (reduction order), so allow fp16 rounding differences
    torch.testing.assert_close(q_rot, q_ref, atol=4e-3, rtol=4e-3)
    torch.testing.assert_close(kc, kc_ref, atol=4e-3, rtol=4e-3)
    torch.testing.assert_close(vc, vc_ref, atol=4e-3, rtol=4e-3)


@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("max_ctx,pos,max_splits", [
    (512, 300, 4),      # short cache, few splits: several tiles per split
    (8192, 5000, None),  # long context, default split cap
    (8192, 8191, None),  # cache full
    (640, 600, None),   # non-power-of-2 split count (separate combine pads)
])
def test_decode_attention_long(fused, max_ctx, pos, max_splits):
    """Splits that loop over several CHUNK tiles (online softmax) == reference softmax."""
    torch.manual_seed(pos)
    kc = torch.randn(KVH, max_ctx, HD, device=DEV).half()
    vc = torch.randn(KVH, max_ctx, HD, device=DEV).half()
    q = torch.randn(H * HD, device=DEV).half()
    pos_t = torch.tensor([pos], device=DEV)
    attn = tk.DecodeAttention(H, KVH, HD, max_ctx, DEV, fused=fused, max_splits=max_splits)
    out = torch.empty(H * HD, device=DEV, dtype=torch.float16)
    for _ in range(2):
        attn(q, kc, vc, out, pos_t)
    assert int(attn.counter.sum()) == 0
    kk = kc[:, :pos + 1].repeat_interleave(H // KVH, 0).float()
    vv = vc[:, :pos + 1].repeat_interleave(H // KVH, 0).float()
    s = torch.einsum("hd,htd->ht", q.view(H, HD).float(), kk) * HD ** -0.5
    ref = torch.einsum("ht,htd->hd", s.softmax(-1), vv).half()
    torch.testing.assert_close(out.view(H, HD), ref, atol=3e-3, rtol=3e-3)
