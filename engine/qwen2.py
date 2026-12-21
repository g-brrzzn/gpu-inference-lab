"""Qwen2 forward pass in plain PyTorch, built for batch-1 decode and CUDA graphs.

Design (docs/ROADMAP.md phase 2, targets from docs/FINDINGS.md F8):
  - Static shapes everywhere: the KV cache is preallocated for `max_ctx` tokens and
    attention always runs over all of it with a mask, so one decode step can be
    captured once as a CUDA graph and replayed for every token.
  - The position lives on the GPU (`self.pos`), and so does greedy sampling: the
    graph reads the current token, writes the next one and advances the position
    itself. The host never has to touch a token to keep decoding (F8: llama.cpp
    spends ~11% of each token copying 598 KiB of logits to the host and sampling).
  - Q/K/V weights are concatenated into one 1152-row matrix and gate/up into one
    9728-row matrix: fewer, larger matvecs (F9: small matvecs are inefficient).

Numerics follow transformers' Qwen2 implementation: RMSNorm in fp32, RoPE tables in
fp32 cast to the model dtype, softmax in fp32. Outputs are checked against
transformers by bench/engine_decode.py.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch.nn.attention import SDPBackend, sdpa_kernel

# Preference order; PyTorch falls back to the next one if cuDNN rejects a shape
# (e.g. multi-token prefill with this mask).
ATTN_BACKENDS = [SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]


@dataclass
class Qwen2Config:
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    intermediate: int
    vocab: int
    rope_theta: float
    eps: float
    tie_embeddings: bool
    head_dim: int
    rope_scaling: dict | None = None  # Llama 3.x "llama3" frequency scaling

    @classmethod
    def from_dir(cls, path: Path) -> "Qwen2Config":
        c = json.loads((path / "config.json").read_text(encoding="utf-8"))
        return cls(hidden=c["hidden_size"], layers=c["num_hidden_layers"],
                   heads=c["num_attention_heads"], kv_heads=c["num_key_value_heads"],
                   intermediate=c["intermediate_size"], vocab=c["vocab_size"],
                   rope_theta=c["rope_theta"], eps=c["rms_norm_eps"],
                   tie_embeddings=c.get("tie_word_embeddings", False),
                   head_dim=c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"],
                   rope_scaling=c.get("rope_scaling"))


def rope_inv_freq(cfg: Qwen2Config, device) -> torch.Tensor:
    """RoPE inverse frequencies, with Llama 3.x's "llama3" scaling when configured
    (same formula as transformers' _compute_llama3_parameters)."""
    hd = cfg.head_dim
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, hd, 2, device=device).float() / hd))
    rs = cfg.rope_scaling
    if not rs or rs.get("rope_type", rs.get("type")) in (None, "default"):
        return inv_freq
    if rs.get("rope_type", rs.get("type")) != "llama3":
        raise NotImplementedError(f"rope_scaling {rs}")
    factor, lo, hi = rs["factor"], rs["low_freq_factor"], rs["high_freq_factor"]
    old = rs["original_max_position_embeddings"]
    wavelen = 2 * torch.pi / inv_freq
    out = torch.where(wavelen > old / lo, inv_freq / factor, inv_freq)
    smooth = (old / wavelen - lo) / (hi - lo)
    smoothed = (1 - smooth) * out / factor + smooth * out
    medium = ~(wavelen < old / hi) & ~(wavelen > old / lo)
    return torch.where(medium, smoothed, out)


class Qwen2Engine:
    def __init__(self, model_dir: Path, max_ctx: int = 512, dtype=torch.float16, device="cuda",
                 backend: str = "torch", weights: str = "fp16", group: int = 128):
        """backend: how the 1-token decode forward is executed.
        "torch"    plain PyTorch ops (cuBLAS, cuDNN, ATen elementwise kernels)
        "compile"  the same forward through torch.compile (TorchInductor + Triton,
                   which fuses the elementwise ops); prefill stays eager
        "triton"   hand-written Triton kernels (engine/triton_kernels.py): 5 kernels
                   per layer instead of ~22; prefill stays eager PyTorch

        weights (triton backend only): "fp16", or "int8" = weight-only symmetric INT8
        with one fp16 scale per `group` input columns, for every matmul weight
        (QKV, o, gate/up, down, LM head). The FP16 copies are dropped; prefill
        dequantizes one matrix at a time, so prompt and generated tokens use the
        same INT8 weights.
        """
        self.cfg = cfg = Qwen2Config.from_dir(model_dir)
        self.dtype, self.device, self.max_ctx = dtype, device, max_ctx
        self.backend, self.weights = backend, weights
        if weights != "fp16" and backend != "triton":
            raise ValueError("quantized weights need backend='triton'")
        self._decode_forward = self.forward
        if backend == "compile":
            self._decode_forward = torch.compile(self.forward, fullgraph=True, dynamic=False)
        elif backend == "triton":
            assert dtype == torch.float16, "triton kernels are FP16-only"
            self._decode_forward = self._forward_triton
        elif backend != "torch":
            raise ValueError(f"unknown backend {backend!r}")
        # Convert on the CPU, then move: loading BF16 to the GPU and converting there
        # holds both copies at once (6.2 GB peak for the 1.5B model on an 8 GB card).
        # INT8 engines leave the matmul weights on the CPU until each one is quantized
        # (_build_decode_weights), so the FP16 model never sits whole on the GPU (the 3B
        # model is 6.2 GB in FP16).
        w = {}
        for f in sorted(model_dir.glob("model*.safetensors")):  # one file or shards
            w.update(load_file(str(f), device="cpu"))
        keep_on_cpu = weights == "int8"
        w = {k: v.to(dtype) if keep_on_cpu and k.endswith("proj.weight") else v.to(dtype).to(device)
             for k, v in w.items()}

        self.embed = w["model.embed_tokens.weight"]
        self.lm_head = self.embed if cfg.tie_embeddings else w["lm_head.weight"]
        self.final_norm = w["model.norm.weight"]
        self.layers = []
        for i in range(cfg.layers):
            p = f"model.layers.{i}."
            a, m = p + "self_attn.", p + "mlp."
            self.layers.append({
                "attn_norm": w[p + "input_layernorm.weight"],
                "mlp_norm": w[p + "post_attention_layernorm.weight"],
                "w_qkv": torch.cat([w[a + "q_proj.weight"], w[a + "k_proj.weight"],
                                    w[a + "v_proj.weight"]]).contiguous(),
                # Qwen2 has QKV biases; Llama does not (None: no bias load at all)
                "b_qkv": torch.cat([w[a + "q_proj.bias"], w[a + "k_proj.bias"],
                                    w[a + "v_proj.bias"]]).contiguous()
                         if a + "q_proj.bias" in w else None,
                "w_o": w[a + "o_proj.weight"],
                "w_gate_up": torch.cat([w[m + "gate_proj.weight"],
                                        w[m + "up_proj.weight"]]).contiguous(),
                "w_down": w[m + "down_proj.weight"],
            })
        del w

        hd = cfg.head_dim
        inv_freq = rope_inv_freq(cfg, device)
        freqs = torch.outer(torch.arange(max_ctx, device=device).float(), inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.cos, self.sin = emb.cos().to(dtype), emb.sin().to(dtype)  # [max_ctx, hd]

        # RoPE as x*cos + flip_halves(x)*sin_signed, sin_signed = [-sin_lo, sin_hi]:
        # one flip instead of slice+neg+cat (fewer kernels, same result).
        self.sin_signed = torch.cat([-self.sin[:, :hd // 2], self.sin[:, hd // 2:]], dim=-1)

        # KV cache: [layers, 2 (K, V), kv_heads, max_ctx, head_dim]; K and V of a
        # layer are written by one index_copy_.
        self.kv_cache = torch.zeros((cfg.layers, 2, cfg.kv_heads, max_ctx, hd), dtype=dtype, device=device)
        self.kv_pos = torch.arange(max_ctx, device=device)

        # Decode state on the GPU (used by the graph-captured step)
        self.tok = torch.zeros(1, dtype=torch.long, device=device)
        self.pos = torch.zeros(1, dtype=torch.long, device=device)
        self.out_tokens = torch.zeros(max_ctx, dtype=torch.long, device=device)
        self.graph: torch.cuda.CUDAGraph | None = None

        if backend == "triton":
            from engine.triton_kernels import DecodeAttention
            # Preallocated activations for the 1-token decode path
            e = lambda n: torch.empty(n, dtype=dtype, device=device)  # noqa: E731
            self.t_x = e(cfg.hidden)                                   # residual stream
            self.t_qkv = e((cfg.heads + 2 * cfg.kv_heads) * hd)
            self.t_q = e(cfg.heads * hd)
            self.t_attn = e(cfg.heads * hd)
            self.t_h = e(cfg.intermediate)
            self.t_logits = e(cfg.vocab)
            self.t_attention = DecodeAttention(cfg.heads, cfg.kv_heads, hd, max_ctx, device)

        # Matmul weights as the decode path reads them: name -> (weight, scales or None)
        self.decode_weights = self._build_decode_weights(weights, group)

    def _build_decode_weights(self, weights: str, group: int) -> list[dict]:
        """Matmul weights as the decode path reads them. Triton backend: the QKV rows
        (and bias) are put in RoPE pair order, so the QKV GEMV applies RoPE and writes
        the KV cache itself (gemv(rope=...), FINDINGS F19); self.decode_b_qkv holds the
        matching biases. Prefill keeps using self.layers in the original order."""
        names = ("w_qkv", "w_o", "w_gate_up", "w_down")
        if weights not in ("fp16", "int8"):
            raise ValueError(f"unknown weights {weights!r}")
        cfg = self.cfg
        mats = [{n: L[n] for n in names} for L in self.layers]
        self.decode_b_qkv = [L["b_qkv"] for L in self.layers]
        if self.backend == "triton":
            from engine.triton_kernels import rope_pair_order
            order = rope_pair_order(cfg.heads + 2 * cfg.kv_heads, cfg.head_dim, self.device)
            for m in mats:
                m["w_qkv"] = m["w_qkv"][order.to(m["w_qkv"].device)].contiguous()
            self.decode_b_qkv = [b[order].contiguous() if b is not None else None for b in self.decode_b_qkv]
            self.qkv_inv_order = torch.argsort(order)
        mats.append({"lm_head": self.lm_head})
        if weights == "fp16":
            return [{n: (w, None) for n, w in m.items()} for m in mats]
        # INT8: the FP16 matmul weights are dropped as each layer is quantized, so the
        # engine holds one copy of the weights (1.5B: 1.8 GB instead of 3.1 + 1.8 GB).
        # Prefill then dequantizes one matrix at a time (_prefill_w): the prompt's KV
        # cache comes from the same INT8 weights as the generated tokens.
        from engine.triton_kernels import quantize_int8
        out = []
        for i, m in enumerate(mats):
            out.append({n: quantize_int8(w.to(self.device), group) for n, w in m.items()})
            mats[i] = None
            if i < len(self.layers):
                for n in names:
                    self.layers[i][n] = None
        if not cfg.tie_embeddings:
            self.lm_head = None  # the embedding stays FP16 for the token lookup
        torch.cuda.empty_cache()
        return out

    def _prefill_w(self, i: int, name: str) -> torch.Tensor:
        """FP16 weight for the PyTorch (prefill) path: stored, or dequantized from the
        INT8 decode weights (original row order) when the FP16 copy was dropped."""
        w = self.lm_head if name == "lm_head" else self.layers[i][name]
        if w is not None:
            return w
        from engine.triton_kernels import dequantize_int8
        idx = -1 if name == "lm_head" else i
        w = dequantize_int8(*self.decode_weights[idx][name]).to(self.dtype)
        if name == "w_qkv" and self.backend == "triton":
            w = w[self.qkv_inv_order]
        return w

    def weight_bytes_per_token(self) -> int:
        """Bytes streamed per decoded token: every matmul weight (and its scales) as the
        decode path stores it, plus biases and norm weights. The embedding gather reads
        one row and is not counted; the LM head is (it is the full embedding when tied)."""
        size = lambda t: t.numel() * t.element_size() if t is not None else 0  # noqa: E731
        total = sum(size(w) + size(s) for d in self.decode_weights for w, s in d.values())
        total += sum(size(L[n]) for L in self.layers for n in ("attn_norm", "mlp_norm", "b_qkv"))
        return total + size(self.final_norm)

    # ------------------------------------------------------------------ forward

    def _rms_norm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        # Fused kernel; computes in fp32 internally. Bit-identical to the fp32
        # reference formulation for fp16 inputs (checked when it was introduced).
        return F.rms_norm(x, (self.cfg.hidden,), eps=self.cfg.eps) * w

    @staticmethod
    def _rope(x: torch.Tensor, cos: torch.Tensor, sin_signed: torch.Tensor) -> torch.Tensor:
        # x: [T, H, D]; cos/sin_signed: [T, 1, D]. Equivalent to the usual
        # x*cos + rotate_half(x)*sin: flipping the two halves and signing sin gives
        # rotate_half(x)*sin.
        T, H, D = x.shape
        swapped = x.view(T, H, 2, D // 2).flip(2).view(T, H, D)
        return x * cos + swapped * sin_signed

    def forward(self, tokens: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
        """Logits of the last position. tokens: [T] long on GPU; start: [1] long on GPU,
        the position of tokens[0]. Writes K/V for positions start..start+T-1."""
        cfg, hd = self.cfg, self.cfg.head_dim
        T = tokens.shape[0]
        q_pos = start + torch.arange(T, device=self.device)  # [T]
        cos, sin_s = self.cos[q_pos].unsqueeze(1), self.sin_signed[q_pos].unsqueeze(1)
        # [1, 1, T, max_ctx], True = may attend (causal over the filled cache)
        attend = (self.kv_pos.unsqueeze(0) <= q_pos.unsqueeze(1)).view(1, 1, T, self.max_ctx)
        nq, nk = cfg.heads * hd, cfg.kv_heads * hd
        n_rope = cfg.heads + cfg.kv_heads

        x = F.embedding(tokens, self.embed)  # [T, hidden]
        for i, L in enumerate(self.layers):
            h = self._rms_norm(x, L["attn_norm"])
            qkv = F.linear(h, self._prefill_w(i, "w_qkv"), L["b_qkv"])
            # RoPE on Q and K heads in one pass (they are contiguous in qkv)
            qk = self._rope(qkv[:, :nq + nk].view(T, n_rope, hd), cos, sin_s)
            q = qk[:, :cfg.heads]
            kv = torch.cat([qk[:, cfg.heads:], qkv[:, nq + nk:].view(T, cfg.kv_heads, hd)], dim=1)
            self.kv_cache[i].index_copy_(2, q_pos, kv.view(T, 2, cfg.kv_heads, hd).permute(1, 2, 0, 3))

            # cuDNN backend: 2.6x faster than the default mem-efficient pick for
            # 1-token decode over the masked static cache (F11).
            # set_priority: without it the list only *allows* backends and PyTorch's
            # own order (mem-efficient before cuDNN) still wins.
            with sdpa_kernel(ATTN_BACKENDS, set_priority=True):
                o = F.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0),  # [1, heads, T, hd]
                    self.kv_cache[i, 0].unsqueeze(0), self.kv_cache[i, 1].unsqueeze(0),
                    attn_mask=attend, enable_gqa=True)
            x = x + F.linear(o[0].transpose(0, 1).reshape(T, nq), self._prefill_w(i, "w_o"))

            h = self._rms_norm(x, L["mlp_norm"])
            gu = F.linear(h, self._prefill_w(i, "w_gate_up"))
            g, u = gu.split(cfg.intermediate, dim=-1)
            x = x + F.linear(F.silu(g) * u, self._prefill_w(i, "w_down"))

        x = self._rms_norm(x[-1:], self.final_norm)
        return F.linear(x, self._prefill_w(-1, "lm_head"))[0]  # [vocab]

    def _forward_triton(self, tokens: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """1-token decode forward with the Triton kernels. Same contract as forward()
        for T == 1: writes K/V at pos, returns the logits."""
        from engine.triton_kernels import gemv
        cfg, hd, eps = self.cfg, self.cfg.head_dim, self.cfg.eps
        torch.index_select(self.embed, 0, tokens, out=self.t_x.view(1, -1))
        for i, L in enumerate(self.layers):
            W = self.decode_weights[i]
            kc, vc = self.kv_cache[i, 0], self.kv_cache[i, 1]
            # QKV GEMV with RoPE + KV-cache write fused in its epilogue
            rope = dict(q_rot=self.t_q, k_cache=kc, v_cache=vc, cos=self.cos, sin=self.sin,
                        pos=pos, heads=cfg.heads, kv_heads=cfg.kv_heads, head_dim=hd,
                        max_ctx=self.max_ctx)
            w, s = W["w_qkv"]
            gemv(w, self.t_x, self.t_qkv, norm_w=L["attn_norm"], bias=self.decode_b_qkv[i],
                 eps=eps, scales=s, rope=rope)
            self.t_attention(self.t_q, kc, vc, self.t_attn, pos)
            w, s = W["w_o"]
            gemv(w, self.t_attn, self.t_x, add_residual=True, scales=s)
            w, s = W["w_gate_up"]
            gemv(w, self.t_x, self.t_h, norm_w=L["mlp_norm"], glu=True, eps=eps, scales=s)
            w, s = W["w_down"]
            gemv(w, self.t_h, self.t_x, add_residual=True, scales=s)
        w, s = self.decode_weights[-1]["lm_head"]
        gemv(w, self.t_x, self.t_logits, norm_w=self.final_norm, eps=eps, scales=s)
        return self.t_logits

    # ------------------------------------------------------------------ decode

    @torch.inference_mode()
    def prefill(self, prompt: torch.Tensor) -> None:
        """Process the prompt and leave the first generated token in self.tok."""
        self.pos.zero_()
        logits = self.forward(prompt, self.pos)
        self.tok.copy_(logits.argmax().view(1))
        self.pos.fill_(prompt.shape[0])

    def _step(self) -> None:
        """One greedy decode step, entirely on the GPU: record the current token,
        compute the next one, advance the position."""
        self.out_tokens.index_copy_(0, self.pos, self.tok)
        logits = self._decode_forward(self.tok, self.pos)
        self.tok.copy_(logits.argmax().view(1))
        self.pos.add_(1)

    @torch.inference_mode()
    def capture(self) -> None:
        """Capture _step as a CUDA graph. Saves and restores the decode state, since
        warm-up and capture run the step for real."""
        saved = (self.tok.clone(), self.pos.clone(), self.kv_cache.clone())
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._step()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._step()
        self.tok.copy_(saved[0]); self.pos.copy_(saved[1]); self.kv_cache.copy_(saved[2])
        torch.cuda.synchronize()

    # ------------------------------------------------------------------ scoring

    def _score_step(self) -> None:
        """Teacher-forced decode step for perplexity: feed chunk[pos], record the
        negative log-likelihood of chunk[pos + 1] and the argmax, advance pos."""
        tok = self.score_tokens[self.pos]
        logits = self._decode_forward(tok, self.pos).float()
        lp = torch.log_softmax(logits, dim=-1)
        target = self.score_tokens[self.pos + 1]
        self.score_nll.index_copy_(0, self.pos, -lp.gather(0, target))
        self.score_top1.index_copy_(0, self.pos, logits.argmax().view(1))
        self.pos.add_(1)

    @torch.inference_mode()
    def score(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run every token of `tokens` (1D, len <= max_ctx) through the decode path,
        teacher-forced, from position 0. Returns (nll, top1) per position 0..len-2:
        the NLL of the next token and the predicted next token. Uses one CUDA graph,
        captured on first use, so the whole chunk runs without host round trips."""
        n = tokens.shape[0]
        assert 2 <= n <= self.max_ctx
        if getattr(self, "score_graph", None) is None:
            self.score_tokens = torch.zeros(self.max_ctx + 1, dtype=torch.long, device=self.device)
            self.score_nll = torch.zeros(self.max_ctx, dtype=torch.float32, device=self.device)
            self.score_top1 = torch.zeros(self.max_ctx, dtype=torch.long, device=self.device)
            self.pos.zero_()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    self._score_step()
            torch.cuda.current_stream().wait_stream(s)
            self.score_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.score_graph):
                self._score_step()
        self.score_tokens[:n].copy_(tokens)
        self.pos.zero_()
        for _ in range(n - 1):
            self.score_graph.replay()
        return self.score_nll[:n - 1].clone(), self.score_top1[:n - 1].clone()

    @torch.inference_mode()
    def generate(self, prompt: torch.Tensor, n_gen: int, mode: str = "graph") -> list[int]:
        """Greedy generation of n_gen tokens after the prompt.

        mode="eager"        _step from Python each token
        mode="graph"        replay the CUDA graph; host never syncs until the end
        mode="graph_sync"   replay and read each token back (what a streaming UI does)
        """
        start = prompt.shape[0]
        assert start + n_gen <= self.max_ctx
        self.prefill(prompt)
        if mode != "eager" and self.graph is None:
            self.capture()
        for _ in range(n_gen):
            if mode == "eager":
                self._step()
            else:
                self.graph.replay()
                if mode == "graph_sync":
                    int(self.tok)  # 8-byte device->host read per token
        return self.out_tokens[start:start + n_gen].tolist()
