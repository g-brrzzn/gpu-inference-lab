"""Triton kernels for batch-1 decode of Llama-family models.

Targets from docs/FINDINGS.md F12: the PyTorch engine spends ~23% of a token in ~400
small ATen kernels and ~8% in attention. These kernels fold the small ops into the
weight matvecs and replace attention with a split-KV decode kernel. Per layer:

  gemv(norm=attn_norm, bias)      x -> qkv              RMSNorm prologue + bias
  rope_kv_write                   qkv -> q_rot, KV cache  RoPE on Q and K, cache write
  attn_decode_split               q_rot, cache -> partial (m, l, acc) per KV chunk
  attn_decode_combine             partials -> attn_out
  gemv(residual)                  attn_out -> x += W_o @ attn_out
  gemv(norm=mlp_norm, glu)        x -> h = silu(gate) * up
  gemv(residual)                  h -> x += W_down @ h

Numerics mirror transformers' FP16 Qwen2 where it is cheap to do so: RMSNorm in fp32,
normalised value rounded to fp16 before the fp16 weight multiply, fp32 accumulation,
fp16 rounding of each op's output before the next fp16 op (residual add, SiLU, product).

The decode position is read from a device tensor, so every kernel can be replayed
inside one CUDA graph for any position.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import triton
import triton.language as tl

# ----------------------------------------------------------------------------- GEMV

# Launch configs per GEMV problem come from an offline sweep (bench/tune_gemv.py), not
# from triton.autotune: tuning at run time on this shared desktop GPU picked configs up
# to 2.2x slower than the best (FINDINGS F17). Keys: gemv_key(); values: kernel meta.
_CONFIG_FILE = Path(__file__).with_name("gemv_configs.json")
_DEFAULT_CONFIG = {"BLOCK_N": 8, "BLOCK_K": 256, "num_warps": 4, "num_stages": 3}
_DEFAULT_ROPE_CONFIG = {"BLOCK_N": 4, "BLOCK_K": 1024, "num_warps": 4, "num_stages": 2}
_configs: dict[str, dict] = (json.loads(_CONFIG_FILE.read_text(encoding="utf-8"))
                             if _CONFIG_FILE.exists() else {})


def gemv_key(N: int, K: int, norm: bool, glu: bool, quant: bool, rope: bool = False) -> str:
    return (f"N{N}_K{K}_norm{int(norm)}_glu{int(glu)}_{'int8' if quant else 'fp16'}"
            + ("_rope" if rope else ""))

@triton.jit
def _group_dot(w, xf, sc, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP: tl.constexpr):
    """Row sums of w * x for an int8 tile w [BLOCK_N, BLOCK_K] whose columns form
    BLOCK_K / GROUP whole scale groups; sc [BLOCK_N, BLOCK_K / GROUP] are their scales.
    One multiply by the scale per group instead of per weight."""
    part = tl.reshape(w.to(tl.float32) * xf[None, :], [BLOCK_N, BLOCK_K // GROUP, GROUP])
    return tl.sum(tl.sum(part, axis=2) * sc.to(tl.float32), axis=1)


@triton.jit
def _gemv_kernel(W, X, Y, NORM_W, BIAS, S, eps, N, K,
                 QROT, KCACHE, VCACHE, COS, SIN, POS, max_ctx,
                 HAS_NORM: tl.constexpr, HAS_BIAS: tl.constexpr, ADD_RES: tl.constexpr,
                 GLU: tl.constexpr, QUANT: tl.constexpr, GROUP: tl.constexpr,
                 ROPE: tl.constexpr, N_HEADS: tl.constexpr, N_KV: tl.constexpr, HD: tl.constexpr,
                 BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, ONE_TILE: tl.constexpr,
                 GROUP_TILED: tl.constexpr):
    """Y[n] = op(sum_k W[n, k] * xin[k]) for n in this program's BLOCK_N rows.

    xin = rmsnorm(X) * NORM_W if HAS_NORM else X.
    GLU: W has 2N rows (gate then up); Y[n] = silu(gate[n]) * up[n].
    ADD_RES: Y[n] += result (Y is the fp16 residual stream, updated in place; each
    row is owned by exactly one program, and X never aliases Y).
    QUANT: W is int8 with one fp16 scale per GROUP consecutive columns of a row,
    S[row, k // GROUP] (symmetric, weight = int8 * scale). GROUP_TILED (BLOCK_K a
    multiple of GROUP): each group's products are summed first and scaled once per
    group, instead of scaling every weight (FINDINGS F21).
    ROPE: fused QKV epilogue instead of storing Y. W's rows are the QKV rows in RoPE
    pair order (rope_pair_order: within each head, dims d and d + HD/2 are adjacent
    rows), so every program holds whole rotation pairs. Q heads are rotated into
    QROT, K heads rotated and V heads as-is are written to KCACHE / VCACHE at POS.
    Replaces the separate _rope_kv_kernel launch; same arithmetic.
    """
    pid = tl.program_id(0)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < N
    cols0 = tl.arange(0, BLOCK_K)

    if ONE_TILE:
        # K <= BLOCK_K: the whole row tile fits in one step. Issue every global load
        # first (weights, scales, x, norm weight), so the program waits for one memory
        # latency instead of three in series (x for the norm, then weights, then the
        # epilogue). Same arithmetic as the loop below.
        c = cols0
        cmask = c < K
        wmask = rmask[:, None] & cmask[None, :]
        w = tl.load(W + rows[:, None] * K + c[None, :], mask=wmask, other=0)
        if GLU:
            w2 = tl.load(W + (rows[:, None] + N) * K + c[None, :], mask=wmask, other=0)
        if QUANT:
            NG1 = K // GROUP
            if GROUP_TILED:
                gi = tl.arange(0, BLOCK_K // GROUP)
                gmask = rmask[:, None] & (gi < NG1)[None, :]
                s1 = tl.load(S + rows[:, None] * NG1 + gi[None, :], mask=gmask, other=0.0)
                if GLU:
                    s2 = tl.load(S + (rows[:, None] + N) * NG1 + gi[None, :], mask=gmask, other=0.0)
            else:
                s1 = tl.load(S + rows[:, None] * NG1 + (c // GROUP)[None, :], mask=wmask, other=0.0)
                if GLU:
                    s2 = tl.load(S + (rows[:, None] + N) * NG1 + (c // GROUP)[None, :], mask=wmask, other=0.0)
        xv = tl.load(X + c, mask=cmask, other=0.0)
        if HAS_BIAS:
            bv = tl.load(BIAS + rows, mask=rmask, other=0.0)
        if ADD_RES:
            res = tl.load(Y + rows, mask=rmask, other=0.0)
        if HAS_NORM:
            nw = tl.load(NORM_W + c, mask=cmask, other=0.0)
            xf32 = xv.to(tl.float32)
            inv = tl.rsqrt(tl.sum(xf32 * xf32, axis=0) / K + eps)
            xv = nw * (xf32 * inv).to(tl.float16)
        xf = xv.to(tl.float32)
        if QUANT and GROUP_TILED:
            acc = _group_dot(w, xf, s1, BLOCK_N, BLOCK_K, GROUP)
            if GLU:
                acc2 = _group_dot(w2, xf, s2, BLOCK_N, BLOCK_K, GROUP)
        else:
            wf = w.to(tl.float32)
            if QUANT:
                wf = wf * s1.to(tl.float32)
            acc = tl.sum(wf * xf[None, :], axis=1)
            if GLU:
                wf2 = w2.to(tl.float32)
                if QUANT:
                    wf2 = wf2 * s2.to(tl.float32)
                acc2 = tl.sum(wf2 * xf[None, :], axis=1)
        if HAS_BIAS:
            acc += bv.to(tl.float32)
        if GLU:
            g = acc.to(tl.float16).to(tl.float32)
            act = (g * tl.sigmoid(g)).to(tl.float16)
            out = act * acc2.to(tl.float16)
        else:
            out = acc.to(tl.float16)
        if ADD_RES:
            out = res + out

    else:
        if HAS_NORM:
            ss = tl.zeros([BLOCK_K], dtype=tl.float32)
            for k0 in range(0, K, BLOCK_K):
                c = k0 + cols0
                xv = tl.load(X + c, mask=c < K, other=0.0).to(tl.float32)
                ss += xv * xv
            inv = tl.rsqrt(tl.sum(ss, axis=0) / K + eps)

        acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        if GLU:
            acc2 = tl.zeros([BLOCK_N], dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            c = k0 + cols0
            cmask = c < K
            xv = tl.load(X + c, mask=cmask, other=0.0)
            if HAS_NORM:
                xn = (xv.to(tl.float32) * inv).to(tl.float16)
                nw = tl.load(NORM_W + c, mask=cmask, other=0.0)
                xv = nw * xn  # fp16 x fp16 -> fp16, as transformers' `weight * x.to(fp16)`
            xf = xv.to(tl.float32)
            wmask = rmask[:, None] & cmask[None, :]
            if QUANT and GROUP_TILED:
                NG = K // GROUP
                gi = k0 // GROUP + tl.arange(0, BLOCK_K // GROUP)
                gmask = rmask[:, None] & (gi < NG)[None, :]
                w = tl.load(W + rows[:, None] * K + c[None, :], mask=wmask, other=0)
                sc = tl.load(S + rows[:, None] * NG + gi[None, :], mask=gmask, other=0.0)
                acc += _group_dot(w, xf, sc, BLOCK_N, BLOCK_K, GROUP)
                if GLU:
                    w2 = tl.load(W + (rows[:, None] + N) * K + c[None, :], mask=wmask, other=0)
                    sc2 = tl.load(S + (rows[:, None] + N) * NG + gi[None, :], mask=gmask, other=0.0)
                    acc2 += _group_dot(w2, xf, sc2, BLOCK_N, BLOCK_K, GROUP)
            else:
                w = tl.load(W + rows[:, None] * K + c[None, :], mask=wmask, other=0).to(tl.float32)
                if QUANT:
                    NG = K // GROUP
                    w = w * tl.load(S + rows[:, None] * NG + (c // GROUP)[None, :], mask=wmask, other=0.0).to(tl.float32)
                acc += tl.sum(w * xf[None, :], axis=1)
                if GLU:
                    w2 = tl.load(W + (rows[:, None] + N) * K + c[None, :], mask=wmask, other=0).to(tl.float32)
                    if QUANT:
                        w2 = w2 * tl.load(S + (rows[:, None] + N) * NG + (c // GROUP)[None, :], mask=wmask, other=0.0).to(tl.float32)
                    acc2 += tl.sum(w2 * xf[None, :], axis=1)

        if HAS_BIAS:
            acc += tl.load(BIAS + rows, mask=rmask, other=0.0).to(tl.float32)
        if GLU:
            g = acc.to(tl.float16).to(tl.float32)
            u = acc2.to(tl.float16)
            act = (g * tl.sigmoid(g)).to(tl.float16)
            out = act * u
        else:
            out = acc.to(tl.float16)
        if ADD_RES:
            out = tl.load(Y + rows, mask=rmask, other=0.0) + out

    if ROPE:
        half = HD // 2
        a, b = tl.split(tl.reshape(out, [BLOCK_N // 2, 2]))  # dims d and d + half
        r0 = pid * BLOCK_N + 2 * tl.arange(0, BLOCK_N // 2)  # first row of each pair
        pmask = r0 < N
        h = r0 // HD
        d = (r0 % HD) // 2
        pos = tl.load(POS)
        cos_lo = tl.load(COS + pos * HD + d, mask=pmask, other=0.0).to(tl.float32)
        cos_hi = tl.load(COS + pos * HD + d + half, mask=pmask, other=0.0).to(tl.float32)
        sin_lo = tl.load(SIN + pos * HD + d, mask=pmask, other=0.0).to(tl.float32)
        sin_hi = tl.load(SIN + pos * HD + d + half, mask=pmask, other=0.0).to(tl.float32)
        af, bf = a.to(tl.float32), b.to(tl.float32)
        ra = (af * cos_lo - bf * sin_lo).to(tl.float16)
        rb = (bf * cos_hi + af * sin_hi).to(tl.float16)
        is_q = pmask & (h < N_HEADS)
        is_k = pmask & (h >= N_HEADS) & (h < N_HEADS + N_KV)
        is_v = pmask & (h >= N_HEADS + N_KV)
        q_off = h * HD + d
        k_off = ((h - N_HEADS) * max_ctx + pos) * HD + d
        v_off = ((h - N_HEADS - N_KV) * max_ctx + pos) * HD + d
        tl.store(QROT + q_off, ra, mask=is_q)
        tl.store(QROT + q_off + half, rb, mask=is_q)
        tl.store(KCACHE + k_off, ra, mask=is_k)
        tl.store(KCACHE + k_off + half, rb, mask=is_k)
        tl.store(VCACHE + v_off, a, mask=is_v)
        tl.store(VCACHE + v_off + half, b, mask=is_v)
    else:
        tl.store(Y + rows, out, mask=rmask)


def gemv(w: torch.Tensor, x: torch.Tensor, y: torch.Tensor, *, norm_w=None, bias=None,
         eps: float = 1e-6, add_residual: bool = False, glu: bool = False,
         scales: torch.Tensor | None = None, config: dict | None = None,
         rope: dict | None = None) -> None:
    """y = W @ x with optional RMSNorm prologue, bias, GLU and residual epilogue.
    w: [N or 2N, K] row-major, fp16 or int8 (then `scales`: [N or 2N, K // group] fp16,
    see quantize_int8); x: [K] fp16; y: [N] fp16 (written in place).
    rope: fused QKV epilogue (w, bias and scales in rope_pair_order; y is not written):
    dict(q_rot, k_cache, v_cache, cos, sin, pos, heads, kv_heads, head_dim, max_ctx)."""
    K = w.shape[1]
    N = w.shape[0] // 2 if glu else w.shape[0]
    quant = w.dtype == torch.int8
    assert quant == (scales is not None)
    group = K // scales.shape[1] if quant else 1
    if config is None:
        default = _DEFAULT_ROPE_CONFIG if rope else _DEFAULT_CONFIG
        config = _configs.get(gemv_key(N, K, norm_w is not None, glu, quant, rope is not None), default)
    grid = (triton.cdiv(N, config["BLOCK_N"]),)
    if rope:
        assert not glu and not add_residual and config["BLOCK_N"] % 2 == 0
        r = rope
        rope_args = (r["q_rot"], r["k_cache"], r["v_cache"], r["cos"], r["sin"], r["pos"], r["max_ctx"])
        rope_meta = dict(N_HEADS=r["heads"], N_KV=r["kv_heads"], HD=r["head_dim"])
    else:
        rope_args = (x, x, x, x, x, x, 0)
        rope_meta = dict(N_HEADS=1, N_KV=1, HD=2)
    _gemv_kernel[grid](w, x, y, norm_w if norm_w is not None else x,
                       bias if bias is not None else x, scales if quant else x, eps, N, K,
                       *rope_args,
                       HAS_NORM=norm_w is not None, HAS_BIAS=bias is not None,
                       ADD_RES=add_residual, GLU=glu, QUANT=quant, GROUP=group,
                       ROPE=rope is not None, **rope_meta,
                       ONE_TILE=config["BLOCK_K"] >= K,
                       GROUP_TILED=quant and config["BLOCK_K"] % group == 0, **config)


def rope_pair_order(n_heads_total: int, head_dim: int, device=None) -> torch.Tensor:
    """Row order for gemv(rope=...): within each head, row 2j is dim j and row 2j + 1
    is dim j + head_dim/2 (the two dims RoPE rotates together). Apply as w[order],
    bias[order], scales[order]."""
    half = head_dim // 2
    j = torch.arange(half, device=device)
    within = torch.stack([j, j + half], dim=1).reshape(-1)  # [0, half, 1, half+1, ...]
    heads = torch.arange(n_heads_total, device=device)[:, None] * head_dim
    return (heads + within[None, :]).reshape(-1)


def quantize_int8(w: torch.Tensor, group: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric weight-only INT8 with one fp16 scale per `group` columns of each row:
    scale = max|w| / 127 over the group, q = round(w / scale) in [-127, 127].
    Returns (q [N, K] int8, scales [N, K // group] fp16)."""
    N, K = w.shape
    assert K % group == 0, (K, group)
    q = torch.empty(N, K, dtype=torch.int8, device=w.device)
    scales = torch.empty(N, K // group, dtype=torch.float16, device=w.device)
    step = max(1, (64 * 2**20) // (K * 4))  # rows per slice: <= 64 MB of fp32 temporaries
    for r in range(0, N, step):
        g = w[r:r + step].float().view(-1, K // group, group)
        # Round the scale to fp16 first, so q is computed against the scale the kernel uses
        scale = (g.abs().amax(-1, keepdim=True) / 127.0).clamp(min=1e-7).to(torch.float16)
        q[r:r + step] = torch.round(g / scale.float()).clamp(-127, 127).to(torch.int8).view(-1, K)
        scales[r:r + step] = scale.squeeze(-1)
    return q, scales


def dequantize_int8(q: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Inverse of quantize_int8, to fp32 (for tests and quality checks)."""
    N, K = q.shape
    G = K // scales.shape[1]
    return (q.float().view(N, -1, G) * scales.float().unsqueeze(-1)).view(N, K)


# ----------------------------------------------------------------------------- RoPE + KV

@triton.jit
def _rope_kv_kernel(QKV, QROT, KCACHE, VCACHE, COS, SIN, POS, max_ctx,
                    N_HEADS: tl.constexpr, N_KV: tl.constexpr, HD: tl.constexpr):
    """One program per head of Q (N_HEADS) and K (N_KV). Applies RoPE at the current
    position; Q goes to QROT, K and the matching V head go to the cache at POS.
    QKV layout: [Q heads | K heads | V heads] x HD."""
    h = tl.program_id(0)
    pos = tl.load(POS)
    half = HD // 2
    d = tl.arange(0, HD)
    partner = tl.where(d < half, d + half, d - half)
    sign = tl.where(d < half, -1.0, 1.0)
    cos = tl.load(COS + pos * HD + d).to(tl.float32)
    sin = tl.load(SIN + pos * HD + d).to(tl.float32)
    x = tl.load(QKV + h * HD + d).to(tl.float32)
    xp = tl.load(QKV + h * HD + partner).to(tl.float32)
    r = (x * cos + sign * xp * sin).to(tl.float16)
    if h < N_HEADS:
        tl.store(QROT + h * HD + d, r)
    else:
        kh = h - N_HEADS
        tl.store(KCACHE + (kh * max_ctx + pos) * HD + d, r)
        v = tl.load(QKV + (N_HEADS + N_KV + kh) * HD + d)
        tl.store(VCACHE + (kh * max_ctx + pos) * HD + d, v)


# ----------------------------------------------------------------------------- attention

@triton.jit
def _attn_split_kernel(QROT, KCACHE, VCACHE, PM, PL, PACC, POS, scale, max_ctx,
                       COUNTER, OUT,
                       GROUP: tl.constexpr, GPAD: tl.constexpr, HD: tl.constexpr,
                       CHUNK: tl.constexpr, N_SPLITS: tl.constexpr, FUSED: tl.constexpr):
    """Grid (kv_heads, N_SPLITS). The filled cache, positions 0..POS, is n_tiles tiles
    of CHUNK positions; each program takes a contiguous run of ceil(n_tiles / N_SPLITS)
    tiles (one tile while the context is short), attends the GROUP query heads of one
    KV head to them with an online softmax, and writes the partial softmax state (max,
    sum, unnormalised output). Programs past the filled cache exit. The split length
    follows POS at run time, so one CUDA graph serves every position and the number of
    partial states to merge never exceeds N_SPLITS (flash-decoding; F25).

    FUSED: no separate combine launch. Each active program increments COUNTER[kh]
    (acq_rel atomic, so its partial state is visible first); the program that arrives
    last merges the partial states of its KV head's GROUP query heads into OUT, reading
    them past L1 (.cg, L1 is not coherent), and resets the counter for the next call."""
    kh = tl.program_id(0)
    s = tl.program_id(1)
    pos = tl.load(POS)
    n_tiles = pos // CHUNK + 1
    per = (n_tiles + N_SPLITS - 1) // N_SPLITS  # tiles per split
    t0 = s * per
    if t0 >= n_tiles:
        return
    t1 = tl.minimum(t0 + per, n_tiles)
    g = tl.arange(0, GPAD)
    d = tl.arange(0, HD)
    gmask = g < GROUP
    q = tl.load(QROT + ((kh * GROUP + g)[:, None]) * HD + d[None, :], mask=gmask[:, None], other=0.0)
    base = kh * max_ctx * HD
    m = tl.full([GPAD], float("-inf"), dtype=tl.float32)
    l = tl.zeros([GPAD], dtype=tl.float32)
    acc = tl.zeros([GPAD, HD], dtype=tl.float32)
    for ti in range(t0, t1):
        t = ti * CHUNK + tl.arange(0, CHUNK)
        tmask = t <= pos
        k = tl.load(KCACHE + base + t[:, None] * HD + d[None, :], mask=tmask[:, None], other=0.0)
        v = tl.load(VCACHE + base + t[:, None] * HD + d[None, :], mask=tmask[:, None], other=0.0)
        sc = tl.dot(q, tl.trans(k)) * scale  # [GPAD, CHUNK] fp32
        sc = tl.where(tmask[None, :], sc, float("-inf"))
        m_new = tl.maximum(m, tl.max(sc, axis=1))
        alpha = tl.exp(m - m_new)
        p = tl.exp(sc - m_new[:, None])
        l = l * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)  # [GPAD, HD] fp32
        m = m_new
    o = (kh * N_SPLITS + s) * GPAD + g
    tl.store(PM + o, m)
    tl.store(PL + o, l)
    tl.store(PACC + o[:, None] * HD + d[None, :], acc)

    if FUSED:
        n_active = (n_tiles + per - 1) // per  # splits that got tiles
        arrived = tl.atomic_add(COUNTER + kh, 1, sem="acq_rel", scope="gpu")
        if arrived == n_active - 1:
            tl.store(COUNTER + kh, 0)
            M = tl.full([GPAD], float("-inf"), dtype=tl.float32)
            L = tl.zeros([GPAD], dtype=tl.float32)
            A = tl.zeros([GPAD, HD], dtype=tl.float32)
            for sp in range(0, n_active):
                os_ = (kh * N_SPLITS + sp) * GPAD + g
                m_s = tl.load(PM + os_, cache_modifier=".cg")
                l_s = tl.load(PL + os_, cache_modifier=".cg")
                a_s = tl.load(PACC + os_[:, None] * HD + d[None, :], cache_modifier=".cg")
                M_new = tl.maximum(M, m_s)
                c_old = tl.exp(M - M_new)
                c_new = tl.exp(m_s - M_new)
                L = L * c_old + l_s * c_new
                A = A * c_old[:, None] + a_s * c_new[:, None]
                M = M_new
            out = A / L[:, None]
            tl.store(OUT + ((kh * GROUP + g)[:, None]) * HD + d[None, :], out.to(tl.float16),
                     mask=gmask[:, None])


@triton.jit
def _attn_combine_kernel(PM, PL, PACC, OUT, POS,
                         GROUP: tl.constexpr, GPAD: tl.constexpr, HD: tl.constexpr,
                         CHUNK: tl.constexpr, N_SPLITS: tl.constexpr, NSP_PAD: tl.constexpr):
    """One program per query head: merge the partial states of the active splits."""
    h = tl.program_id(0)
    kh = h // GROUP
    gi = h % GROUP
    n_tiles = tl.load(POS) // CHUNK + 1
    per = (n_tiles + N_SPLITS - 1) // N_SPLITS
    n_active = (n_tiles + per - 1) // per
    sp = tl.arange(0, NSP_PAD)
    smask = sp < n_active
    o = (kh * N_SPLITS + sp) * GPAD + gi
    m = tl.load(PM + o, mask=smask, other=float("-inf"))
    l = tl.load(PL + o, mask=smask, other=0.0)
    d = tl.arange(0, HD)
    acc = tl.load(PACC + o[:, None] * HD + d[None, :], mask=smask[:, None], other=0.0)
    M = tl.max(m, axis=0)
    wgt = tl.where(smask, tl.exp(m - M), 0.0)
    out = tl.sum(acc * wgt[:, None], axis=0) / tl.sum(l * wgt, axis=0)
    tl.store(OUT + h * HD + d, out.to(tl.float16))


class DecodeAttention:
    """Split-KV decode attention over a [kv_heads, max_ctx, head_dim] cache per layer.
    Holds the scratch buffers for the partial softmax states."""

    CHUNK = 64
    # Partial states per KV head; longer contexts loop inside a split. 16 was best at
    # 2k-32k tokens on the 0.5B model (2 KV heads; sweep in F25).
    MAX_SPLITS = 16

    def __init__(self, heads: int, kv_heads: int, head_dim: int, max_ctx: int, device,
                 fused: bool = True, max_splits: int | None = None):
        """fused: one launch (last split program merges, FINDINGS F19); False: split
        kernel + separate combine kernel."""
        assert max_ctx % self.CHUNK == 0
        self.heads, self.kv_heads, self.hd, self.max_ctx = heads, kv_heads, head_dim, max_ctx
        self.group = heads // kv_heads
        self.gpad = max(16, triton.next_power_of_2(self.group))  # tl.dot needs M >= 16
        self.n_splits = min(max_ctx // self.CHUNK, max_splits or self.MAX_SPLITS)
        n = kv_heads * self.n_splits * self.gpad
        self.pm = torch.empty(n, dtype=torch.float32, device=device)
        self.pl = torch.empty(n, dtype=torch.float32, device=device)
        self.pacc = torch.empty(n * head_dim, dtype=torch.float32, device=device)
        self.scale = head_dim ** -0.5
        self.fused = fused
        self.counter = torch.zeros(kv_heads, dtype=torch.int32, device=device)

    def __call__(self, q_rot, k_cache, v_cache, out, pos) -> None:
        _attn_split_kernel[(self.kv_heads, self.n_splits)](
            q_rot, k_cache, v_cache, self.pm, self.pl, self.pacc, pos, self.scale, self.max_ctx,
            self.counter, out,
            GROUP=self.group, GPAD=self.gpad, HD=self.hd, CHUNK=self.CHUNK, N_SPLITS=self.n_splits,
            FUSED=self.fused, num_warps=4)
        if self.fused:
            return
        _attn_combine_kernel[(self.heads,)](
            self.pm, self.pl, self.pacc, out, pos,
            GROUP=self.group, GPAD=self.gpad, HD=self.hd, CHUNK=self.CHUNK, N_SPLITS=self.n_splits,
            NSP_PAD=triton.next_power_of_2(self.n_splits), num_warps=1)


def rope_kv_write(qkv, q_rot, k_cache, v_cache, cos, sin, pos, heads, kv_heads, head_dim, max_ctx):
    _rope_kv_kernel[(heads + kv_heads,)](qkv, q_rot, k_cache, v_cache, cos, sin, pos, max_ctx,
                                         N_HEADS=heads, N_KV=kv_heads, HD=head_dim, num_warps=1)
