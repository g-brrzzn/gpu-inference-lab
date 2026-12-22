"""Greedy speculative decoding with the whole loop on the GPU.

A small draft model proposes k tokens; the target model checks all of them in one
multi-token pass, which at batch 1 costs about one weight read (FINDINGS F27); the
longest correct prefix plus the target's own next token is kept. Greedy speculative
decoding yields the target's greedy text: it changes speed, not output (up to the
numeric differences between the 1-token and the k-token kernels, which can flip a
near-tie, like any other kernel change).

Pieces:
  mm_int8        INT8 (group-scaled) weights x a few activation rows, on tensor cores
  forward_multi  a T-token forward of a Qwen2Engine over its KV cache, with mm_int8
  SpecDecoder    draft k tokens, verify, accept: one CUDA graph per round, no host sync
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

BLOCK_M = 16   # tl.dot needs >= 16 rows, so passes up to 16 tokens are padded to it
MAX_ROWS = 32  # wider passes are padded to 32, with their own launch configs


@triton.jit
def _mm_int8_kernel(X, W, S, Y, RES, M, N, K, K_PER_SPLIT,
                    BLOCK_N: tl.constexpr, GROUP: tl.constexpr, SPLIT_K: tl.constexpr,
                    BM: tl.constexpr, HAS_RES: tl.constexpr):
    """Y[M, N] (+)= X[M, K] @ (W[N, K] * S[N, K // GROUP])^T. One program: BLOCK_N output
    columns over one K slice; each weight tile is read once and used for every row."""
    pid_n, pid_k = tl.program_id(0), tl.program_id(1)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rm = tl.arange(0, BM)
    rk = tl.arange(0, GROUP)
    n_ok, m_ok = rn < N, rm < M
    acc = tl.zeros((BM, BLOCK_N), dtype=tl.float32)
    k0 = pid_k * K_PER_SPLIT
    for kk in range(k0, k0 + K_PER_SPLIT, GROUP):
        x = tl.load(X + rm[:, None] * K + kk + rk[None, :], mask=m_ok[:, None], other=0.0)
        w = tl.load(W + rn[:, None] * K + kk + rk[None, :], mask=n_ok[:, None], other=0)
        s = tl.load(S + rn * (K // GROUP) + kk // GROUP, mask=n_ok, other=0.0)
        wf = w.to(tl.float16) * s[:, None]
        acc += tl.dot(x, tl.trans(wf))
    ptr = Y + rm[:, None] * N + rn[None, :]
    mask = m_ok[:, None] & n_ok[None, :]
    if SPLIT_K == 1:
        if HAS_RES:  # residual add; RES may be Y itself (each element read, then written)
            acc += tl.load(RES + rm[:, None] * N + rn[None, :], mask=mask, other=0.0).to(tl.float32)
        tl.store(ptr, acc.to(Y.dtype.element_ty), mask=mask)
    else:
        tl.atomic_add(ptr, acc, mask=mask)


@triton.jit
def _attn_multi_kernel(Q, KCACHE, VCACHE, PM, PL, PACC, POS, scale, max_ctx, COUNTER, OUT,
                       T, QB, CS, H: tl.constexpr, GROUP: tl.constexpr, RPAD: tl.constexpr,
                       HD: tl.constexpr, CHUNK: tl.constexpr, N_SPLITS: tl.constexpr, KVH: tl.constexpr):
    """Attention of T consecutive query positions (POS .. POS + T - 1) over a static
    cache, the multi-token form of triton_kernels._attn_split_kernel: grid (kv_heads,
    N_SPLITS), each program takes a run of CHUNK-position tiles and the T * GROUP query
    rows of one KV head (row r: token r // GROUP, head kh * GROUP + r % GROUP), masks
    each row to cache positions <= its own position, and keeps an online softmax; the
    last program of a KV head to finish merges the partial states into OUT [T, H, HD].

    Grid axis 2 is the batch: sequence b has its queries and output at b * QB, its cache
    at b * CS, its first query position at POS[b] (independent sequences, e.g. parallel
    samples; QB = CS = 0 and one sequence for a multi-token pass)."""
    kh = tl.program_id(0)
    s = tl.program_id(1)
    bi = tl.program_id(2)
    Q += bi * QB
    OUT += bi * QB
    KCACHE += bi * CS
    VCACHE += bi * CS
    COUNTER += bi * KVH
    part = bi * KVH * N_SPLITS * RPAD
    PM += part
    PL += part
    PACC += part * HD
    p0 = tl.load(POS + bi)
    n_tiles = (p0 + T - 1) // CHUNK + 1
    per = (n_tiles + N_SPLITS - 1) // N_SPLITS
    t0 = s * per
    if t0 >= n_tiles:
        return
    t1 = tl.minimum(t0 + per, n_tiles)
    r = tl.arange(0, RPAD)
    d = tl.arange(0, HD)
    rmask = r < T * GROUP
    tok = r // GROUP
    head = kh * GROUP + r % GROUP
    qoff = (tok * H + head) * HD
    rpos = p0 + tok
    q = tl.load(Q + qoff[:, None] + d[None, :], mask=rmask[:, None], other=0.0)
    base = kh * max_ctx * HD
    m = tl.full([RPAD], float("-inf"), dtype=tl.float32)
    l = tl.zeros([RPAD], dtype=tl.float32)
    acc = tl.zeros([RPAD, HD], dtype=tl.float32)
    for ti in range(t0, t1):
        t = ti * CHUNK + tl.arange(0, CHUNK)
        tmask = t <= p0 + T - 1
        k = tl.load(KCACHE + base + t[:, None] * HD + d[None, :], mask=tmask[:, None], other=0.0)
        v = tl.load(VCACHE + base + t[:, None] * HD + d[None, :], mask=tmask[:, None], other=0.0)
        sc = (tl.dot(q, tl.trans(k)) * scale).to(tl.float32)
        sc = tl.where(t[None, :] <= rpos[:, None], sc, float("-inf"))
        m_new = tl.maximum(m, tl.max(sc, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)  # rows with nothing visible yet
        alpha = tl.exp(m - m_safe)
        pr = tl.exp(sc - m_safe[:, None])
        l = l * alpha + tl.sum(pr, axis=1)
        acc = acc * alpha[:, None] + tl.dot(pr.to(tl.float16), v)
        m = m_new
    o = (kh * N_SPLITS + s) * RPAD + r
    tl.store(PM + o, m)
    tl.store(PL + o, l)
    tl.store(PACC + o[:, None] * HD + d[None, :], acc)
    n_active = (n_tiles + per - 1) // per
    arrived = tl.atomic_add(COUNTER + kh, 1, sem="acq_rel", scope="gpu")
    if arrived == n_active - 1:
        tl.store(COUNTER + kh, 0)
        M = tl.full([RPAD], float("-inf"), dtype=tl.float32)
        L = tl.zeros([RPAD], dtype=tl.float32)
        A = tl.zeros([RPAD, HD], dtype=tl.float32)
        for sp in range(0, n_active):
            os_ = (kh * N_SPLITS + sp) * RPAD + r
            m_s = tl.load(PM + os_, cache_modifier=".cg")
            l_s = tl.load(PL + os_, cache_modifier=".cg")
            a_s = tl.load(PACC + os_[:, None] * HD + d[None, :], cache_modifier=".cg")
            M_new = tl.maximum(M, m_s)
            M_safe = tl.where(M_new == float("-inf"), 0.0, M_new)
            c_old = tl.exp(M - M_safe)
            c_new = tl.exp(m_s - M_safe)
            L = L * c_old + l_s * c_new
            A = A * c_old[:, None] + a_s * c_new[:, None]
            M = M_new
        out = A / L[:, None]
        tl.store(OUT + qoff[:, None] + d[None, :], out.to(tl.float16), mask=rmask[:, None])


class MultiAttention:
    """Scratch buffers and launch for _attn_multi_kernel (up to `max_t` query tokens)."""
    CHUNK, N_SPLITS = 64, 16

    def __init__(self, heads, kv_heads, head_dim, max_ctx, max_t, device, max_b: int = 1):
        self.h, self.kvh, self.hd, self.max_ctx = heads, kv_heads, head_dim, max_ctx
        self.group = heads // kv_heads
        self.rpad = max(16, triton.next_power_of_2(max_t * self.group))
        self.max_b = max_b
        n = max_b * kv_heads * self.N_SPLITS * self.rpad
        self.pm = torch.empty(n, dtype=torch.float32, device=device)
        self.pl = torch.empty(n, dtype=torch.float32, device=device)
        self.pacc = torch.empty(n * head_dim, dtype=torch.float32, device=device)
        self.counter = torch.zeros(max_b * kv_heads, dtype=torch.int32, device=device)
        self.scale = head_dim ** -0.5

    def __call__(self, q, kc, vc, pos0, T, B: int = 1, cache_stride: int = 0) -> torch.Tensor:
        """q [B * T, H, HD] fp16 (RoPE applied); pos0 [B]: position of each sequence's first
        query; kc/vc: the first sequence's [KVH, max_ctx, HD] cache, the others every
        cache_stride elements -> [B * T, H, HD]."""
        assert B <= self.max_b
        out = torch.empty_like(q)
        rpad = max(16, triton.next_power_of_2(T * self.group))  # <= self.rpad: buffers fit
        _attn_multi_kernel[(self.kvh, self.N_SPLITS, B)](
            q, kc, vc, self.pm, self.pl, self.pacc, pos0, self.scale, self.max_ctx, self.counter, out,
            T, T * self.h * self.hd, cache_stride, H=self.h, GROUP=self.group, RPAD=rpad, HD=self.hd,
            CHUNK=self.CHUNK, N_SPLITS=self.N_SPLITS, KVH=self.kvh, num_warps=4)
        return out


@triton.jit
def _qkv_post_kernel(QKV, BIAS, COS, SIN, POS, QOUT, KCACHE, VCACHE, max_ctx, CS, T,
                     H: tl.constexpr, KVH: tl.constexpr, HD: tl.constexpr, HAS_BIAS: tl.constexpr):
    """Grid (T, H + 2 * KVH): one token and one head of the QKV output, whose rows are in
    RoPE pair order (row 2j = dim j, row 2j + 1 = dim j + HD/2). Adds the bias, applies
    RoPE to Q and K heads, and writes Q to QOUT [T, H, HD] and K/V to the cache at the
    token's position, all in the model's dim order. Rows are T consecutive
    tokens per sequence; sequence b's cache is at b * CS."""
    t = tl.program_id(0)
    h = tl.program_id(1)
    half: tl.constexpr = HD // 2
    NT: tl.constexpr = (H + 2 * KVH) * HD
    j = tl.arange(0, half)
    base = t * NT + h * HD
    a = tl.load(QKV + base + 2 * j).to(tl.float32)      # dim j
    b = tl.load(QKV + base + 2 * j + 1).to(tl.float32)  # dim j + half
    if HAS_BIAS:
        a += tl.load(BIAS + h * HD + 2 * j).to(tl.float32)
        b += tl.load(BIAS + h * HD + 2 * j + 1).to(tl.float32)
    pos = tl.load(POS + t)
    if h < H + KVH:
        c = tl.load(COS + pos * HD + j).to(tl.float32)
        sn = tl.load(SIN + pos * HD + j).to(tl.float32)
        a, b = a * c - b * sn, b * c + a * sn
    if h < H:
        o = QOUT + (t * H + h) * HD
    elif h < H + KVH:
        o = KCACHE + (t // T) * CS + ((h - H) * max_ctx + pos) * HD
    else:
        o = VCACHE + (t // T) * CS + ((h - H - KVH) * max_ctx + pos) * HD
    tl.store(o + j, a.to(tl.float16))
    tl.store(o + half + j, b.to(tl.float16))


@triton.jit
def _silu_mul_kernel(GU, OUT, FF, BLOCK: tl.constexpr):
    """OUT[t, :] = silu(GU[t, :FF]) * GU[t, FF:]; grid (T, cdiv(FF, BLOCK))."""
    t = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = c < FF
    g = tl.load(GU + t * 2 * FF + c, mask=m, other=0.0).to(tl.float32)
    u = tl.load(GU + t * 2 * FF + FF + c, mask=m, other=0.0).to(tl.float32)
    tl.store(OUT + t * FF + c, (g / (1.0 + tl.exp(-g)) * u).to(tl.float16), mask=m)


# (N, K) -> (BLOCK_N, SPLIT_K, num_warps, num_stages), from bench/tune_mm_int8.py
_CFG_FILE = Path(__file__).with_name("mm_int8_configs.json")
MM_CONFIGS: dict[tuple[int, int], tuple[int, int, int, int]] = {
    tuple(map(int, k.split(","))): tuple(v)
    for k, v in (json.loads(_CFG_FILE.read_text()) if _CFG_FILE.exists() else {}).items()}


# The same for passes of 17-32 rows, from bench/tune_mm_rows.py (16-row configs are up to
# 2x slower there)
_CFG_FILE_R32 = Path(__file__).with_name("mm_int8_configs_r32.json")
MM_CONFIGS_R32: dict[tuple[int, int], tuple[int, int, int, int]] = {
    tuple(map(int, k.split(","))): tuple(v)
    for k, v in (json.loads(_CFG_FILE_R32.read_text()) if _CFG_FILE_R32.exists() else {}).items()}


def _config(N: int, K: int, rows: int) -> tuple[int, int, int, int]:
    wide = MM_CONFIGS_R32.get((N, K)) if rows > BLOCK_M else None
    return wide or MM_CONFIGS.get((N, K)) or _default_config(N, K)


def _default_config(N: int, K: int) -> tuple[int, int, int, int]:
    # enough programs to cover 48 SMs a few times over, split K when N is small
    bn = 32
    split = 1
    groups = K // 128
    while (N // bn) * split < 192 and split < 8 and groups % (2 * split) == 0 and groups // (2 * split) >= 8:
        split *= 2
    return bn, split, 4, 3


def mm_int8(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor, out: torch.Tensor | None = None,
            config=None, res: torch.Tensor | None = None) -> torch.Tensor:
    """x [M, K] fp16 (M <= 32), q [N, K] int8, s [N, K // G] fp16 -> [M, N] (fp16, or the
    fp32 `out` given when K is split, which the caller zeroes or fills with the residual).
    res: [M, N] fp16 added in the epilogue (unsplit K only); may be `out` itself."""
    M, K = x.shape
    N = q.shape[0]
    G = K // s.shape[1]
    assert M <= MAX_ROWS and G == 128 and x.is_contiguous()
    bn, split, warps, stages = config or _config(N, K, M)
    assert (K // G) % split == 0, "each K split must hold whole scale groups"

    if split > 1:
        if out is None:
            out = torch.zeros(M, N, dtype=torch.float32, device=x.device)
        assert out.dtype == torch.float32
    elif out is None:
        out = torch.empty(M, N, dtype=torch.float16, device=x.device)
    grid = (triton.cdiv(N, bn), split)
    assert res is None or split == 1
    _mm_int8_kernel[grid](x, q, s, out, res if res is not None else out, M, N, K, K // split,
                          BLOCK_N=bn, GROUP=G, SPLIT_K=split,
                          BM=BLOCK_M if M <= BLOCK_M else MAX_ROWS, HAS_RES=res is not None,
                          num_warps=warps, num_stages=stages)
    return out


def _lin(x: torch.Tensor, wq, res: torch.Tensor | None = None) -> torch.Tensor:
    """x [T, K] fp16 @ INT8 weight (q, s) (+ res [T, N] fp16) -> [T, N] fp16."""
    q, s = wq
    N, K = q.shape
    cfg = _config(N, K, x.shape[0])
    if cfg[1] > 1:
        out = res.float() if res is not None else torch.zeros(x.shape[0], N, dtype=torch.float32, device=x.device)
        return mm_int8(x.contiguous(), q, s, out, cfg).to(torch.float16)
    return mm_int8(x.contiguous(), q, s, None, cfg, res=res)


def forward_multi(eng, tokens: torch.Tensor, q_pos: torch.Tensor) -> torch.Tensor:
    """T-token forward of an INT8 Qwen2Engine (triton backend): tokens [T] long at
    positions q_pos [T] long (consecutive), both on the GPU. Writes K/V at q_pos into
    eng.kv_cache and returns the logits of every position, [T, vocab] fp16.

    Same math as Qwen2Engine.forward (the prefill path), with the matmuls on the INT8
    weights through mm_int8 instead of dequantizing whole matrices, and attention by a
    split-KV Triton kernel masked to kv position <= query position, so the pass has
    fixed shapes and can be captured in a CUDA graph."""
    att = getattr(eng, "multi_attention", None)
    if att is None:
        cfg = eng.cfg
        att = eng.multi_attention = MultiAttention(cfg.heads, cfg.kv_heads, cfg.head_dim, eng.max_ctx,
                                                   BLOCK_M, eng.device)
    return forward_tokens(eng, tokens, q_pos, eng.kv_cache.unsqueeze(0), att, B=1)


def forward_tokens(eng, tokens: torch.Tensor, q_pos: torch.Tensor, kv: torch.Tensor, att: MultiAttention,
                   B: int) -> torch.Tensor:
    """Forward of B * T tokens with the multi-token kernels; returns [B * T, vocab] fp16.

    Rows are ordered by sequence: T consecutive tokens (positions q_pos) of sequence 0,
    then of sequence 1, ...; sequence b has its own cache kv[b].
    kv: [B, layers, 2, kv_heads, max_ctx, head_dim]."""
    cfg, hd = eng.cfg, eng.cfg.head_dim
    n = tokens.shape[0]
    T = n // B
    assert n == B * T
    cs = kv.stride(0) if B > 1 else 0
    nq = cfg.heads * hd
    first_pos = q_pos[::T].contiguous()
    bias = eng.decode_b_qkv  # in RoPE pair order, like the QKV rows
    x = F.embedding(tokens, eng.embed)
    for i, L in enumerate(eng.layers):
        W = eng.decode_weights[i]
        kc, vc = kv[0, i, 0], kv[0, i, 1]
        h = eng._rms_norm(x, L["attn_norm"])
        qkv = _lin(h, W["w_qkv"])  # rows in RoPE pair order
        q = torch.empty(n, cfg.heads, hd, dtype=x.dtype, device=x.device)
        _qkv_post_kernel[(n, cfg.heads + 2 * cfg.kv_heads)](
            qkv, bias[i] if bias[i] is not None else qkv, eng.cos, eng.sin, q_pos, q,
            kc, vc, eng.max_ctx, cs, T,
            H=cfg.heads, KVH=cfg.kv_heads, HD=hd, HAS_BIAS=bias[i] is not None, num_warps=1)
        o = att(q, kc, vc, first_pos, T, B=B, cache_stride=cs).view(n, nq)
        x = _lin(o, W["w_o"], res=x)
        h = eng._rms_norm(x, L["mlp_norm"])
        gu = _lin(h, W["w_gate_up"])
        act = torch.empty(n, cfg.intermediate, dtype=x.dtype, device=x.device)
        _silu_mul_kernel[(n, triton.cdiv(cfg.intermediate, 1024))](gu, act, cfg.intermediate, BLOCK=1024)
        x = _lin(act, W["w_down"], res=x)
    x = eng._rms_norm(x, eng.final_norm)
    return _lin(x, eng.decode_weights[-1]["lm_head"])


class SpecDecoder:
    """Greedy speculative decoding: `draft` proposes k tokens, `target` verifies them.

    Both are INT8 Qwen2Engine instances (triton backend) with the same tokenizer. One
    round is one CUDA graph, with every decision taken on the GPU:
      1. the draft runs a 2-token pass over the last two committed tokens (this also
         fills its KV entry for a token it never saw when all k drafts were accepted),
         then k - 1 one-token steps: k proposals;
      2. the target runs one (k + 1)-token pass over [last committed token, proposals];
      3. a = length of the proposals' prefix that matches the target's argmaxes; the
         round commits a + 1 tokens (the matched proposals, then the target's own next
         token) and moves the position by a + 1.
    The host replays rounds and reads the position only every `sync_every` rounds.
    Committed tokens live in target.out_tokens; KV entries past the position are stale
    and rewritten before any query can attend to them."""

    def __init__(self, target, draft, k: int = 4):
        assert k + 1 <= BLOCK_M
        assert target.cfg.vocab == draft.cfg.vocab
        self.t, self.d, self.k = target, draft, k
        dev = target.device
        self.ar = torch.arange(k + 1, device=dev)
        self.props = torch.zeros(k, dtype=torch.long, device=dev)
        self.d_tok = torch.zeros(1, dtype=torch.long, device=dev)
        self.d_pos = torch.zeros(1, dtype=torch.long, device=dev)
        self.n_rounds = torch.zeros(1, dtype=torch.long, device=dev)
        self.n_accepted = torch.zeros(1, dtype=torch.long, device=dev)
        self.graph = None

    def _round(self) -> None:
        t, d, k = self.t, self.d, self.k
        P = t.pos  # [1]: position of t.tok, the last committed token (not yet fed)
        out = t.out_tokens
        # 1. draft: [token at P-1, token at P] -> first proposal; then k-1 single steps
        out.index_copy_(0, P, t.tok)
        two_pos = torch.cat([P - 1, P])
        logits = forward_multi(d, out[two_pos], two_pos)
        self.props[0:1].copy_(logits[1].argmax().view(1))
        for j in range(1, k):
            self.d_tok.copy_(self.props[j - 1:j])
            self.d_pos.copy_(P + j)
            lg = d._decode_forward(self.d_tok, self.d_pos)
            self.props[j:j + 1].copy_(lg.argmax().view(1))
        # 2. verify all k proposals in one target pass
        q_pos = P + self.ar
        toks = torch.cat([t.tok, self.props])
        y = forward_multi(t, toks, q_pos).argmax(dim=-1)          # [k + 1]
        # 3. accept the matching prefix, then the target's next token
        a = torch.cumprod((self.props == y[:k]).long(), 0).sum().view(1)
        out.index_copy_(0, q_pos, toks)                            # positions P..P+a are now committed
        t.tok.copy_(y.gather(0, a))
        t.pos.add_(a + 1)
        self.n_rounds.add_(1)
        self.n_accepted.add_(a)

    @torch.inference_mode()
    def capture(self) -> None:
        t, d = self.t, self.d
        saved = [x.clone() for x in (t.tok, t.pos, t.out_tokens, t.kv_cache, d.kv_cache)]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._round()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._round()
        for x, v in zip((t.tok, t.pos, t.out_tokens, t.kv_cache, d.kv_cache), saved):
            x.copy_(v)
        torch.cuda.synchronize()

    @torch.inference_mode()
    def start(self, prompt: torch.Tensor) -> None:
        """Prefill both models with the prompt and capture the round graph on first use."""
        t, d = self.t, self.d
        L = prompt.shape[0]
        assert L >= 1
        t.prefill(prompt)
        d.prefill(prompt)
        t.out_tokens[:L].copy_(prompt)
        if self.graph is None:
            self.capture()  # its warm-up rounds run for real and are undone
        self.prompt_len = L
        self.n_rounds.zero_()
        self.n_accepted.zero_()

    @torch.inference_mode()
    def run(self, n_gen: int, sync_every: int = 8) -> list[int]:
        """Decode until at least n_gen tokens follow the prompt; returns the first n_gen.
        Reads the position back only every `sync_every` rounds."""
        L = self.prompt_len
        assert L + n_gen + (sync_every + 1) * (self.k + 1) <= min(self.t.max_ctx, self.d.max_ctx)
        while True:
            for _ in range(sync_every):
                self.graph.replay()
            if int(self.t.pos) >= L + n_gen:
                break
        return self.t.out_tokens[L:L + n_gen].tolist()

    def generate(self, prompt: torch.Tensor, n_gen: int, sync_every: int = 8) -> list[int]:
        """Greedy generation of n_gen tokens after the prompt."""
        self.start(prompt)
        return self.run(n_gen, sync_every)

    def stats(self) -> dict:
        r, a = int(self.n_rounds), int(self.n_accepted)
        return {"rounds": r, "accepted": a, "tokens_per_round": (r + a) / max(r, 1)}
