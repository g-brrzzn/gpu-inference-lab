"""N sampled answers at once, for about the time of one.

At batch 1 decode is bound by streaming the weights (FINDINGS F27): one step for 16
independent sequences reads the weights once, like one step for one sequence. This
module decodes N sequences that share a prompt, each with its own KV cache, in one CUDA
graph per step, with temperature sampling on the GPU (Gumbel-max: argmax of
logits / temperature + Gumbel noise, which samples from softmax(logits / temperature)).

With draft > 0 each step also checks `draft` guessed tokens per sequence. Guesses are
copied from the text so far: the tokens that followed the latest place where the
sequence's last 2-4 tokens already occurred, in its own text or in the other answers
(answers to one prompt repeat each other's phrases; Li et al., arXiv 2503.05330). A guess
is kept only if it equals the token sampled for that position, so the answers follow the
same distribution as without drafting; a wrong guess only wastes its row.
"""

from __future__ import annotations

import time

import torch
import triton
import triton.language as tl

from engine.speculative import MAX_ROWS, MultiAttention, forward_tokens


@triton.jit
def _gumbel_max_kernel(LOGITS, SEED, BEST, WHERE, inv_t, V, CHUNK: tl.constexpr):
    """Grid (rows, cdiv(V, CHUNK)): max and position of logits * inv_t + Gumbel noise over
    one chunk of the vocabulary. Noise is Philox (tl.rand) keyed by SEED and the element."""
    r = tl.program_id(0)
    c = tl.program_id(1)
    i = c * CHUNK + tl.arange(0, CHUNK)
    ok = i < V
    x = tl.load(LOGITS + r * V + i, mask=ok, other=float("-inf")).to(tl.float32) * inv_t
    u = tl.maximum(tl.rand(tl.load(SEED), r * V + i), 1e-20)
    x = tl.where(ok, x - tl.log(-tl.log(u)), float("-inf"))
    o = r * tl.num_programs(1) + c
    tl.store(BEST + o, tl.max(x, axis=0))
    tl.store(WHERE + o, c * CHUNK + tl.argmax(x, axis=0))


def gumbel_max(logits: torch.Tensor, seed: torch.Tensor, temperature: float) -> torch.Tensor:
    """One sample per row from softmax(logits / temperature). logits [R, V] fp16; seed: int32
    [1] on the GPU, to be changed by the caller between calls."""
    R, V = logits.shape
    chunks = triton.cdiv(V, 2048)
    best = torch.empty(R, chunks, dtype=torch.float32, device=logits.device)
    where = torch.empty(R, chunks, dtype=torch.int32, device=logits.device)
    _gumbel_max_kernel[(R, chunks)](logits, seed, best, where, 1.0 / temperature, V, CHUNK=2048)
    return where.gather(1, best.argmax(1, keepdim=True)).view(-1).long()


class ParallelSampler:
    def __init__(self, eng, n: int, temperature: float = 0.7, draft: int = 0,
                 stop_ids: tuple[int, ...] = ()):
        """stop_ids: tokens after which a sequence is frozen on the GPU (needed with
        draft > 0, where sequences advance at different rates)."""
        assert n >= 1 and n * (1 + draft) <= MAX_ROWS and eng.weights == "int8"
        assert draft == 0 or stop_ids
        cfg = eng.cfg
        self.eng, self.n, self.temperature, self.draft = eng, n, temperature, draft
        dev, C = eng.device, eng.max_ctx
        self.kv = torch.zeros((n, cfg.layers, 2, cfg.kv_heads, C, cfg.head_dim), dtype=eng.dtype, device=dev)
        self.att = MultiAttention(cfg.heads, cfg.kv_heads, cfg.head_dim, C, 1 + draft, dev, max_b=n)
        self.tok = torch.zeros(n, dtype=torch.long, device=dev)   # last sampled token, not yet fed
        self.pos = torch.zeros(n, dtype=torch.long, device=dev)   # its position
        self.out = torch.zeros(n, C, dtype=torch.long, device=dev)
        self.done = torch.zeros(n, dtype=torch.bool, device=dev)
        self.limit = torch.zeros(1, dtype=torch.long, device=dev)  # freeze at this position
        self.stop = torch.tensor(stop_ids, dtype=torch.long, device=dev) if stop_ids else None
        self.ar = torch.arange(1 + draft, device=dev)
        self.cols = torch.arange(C, device=dev)
        self.own = torch.eye(n, dtype=torch.long, device=dev).unsqueeze(-1)
        self.seed = torch.randint(0, 2**30, (1,), dtype=torch.int32, device=dev)  # torch.manual_seed
        self.graph = None

    def _sample(self, logits: torch.Tensor) -> torch.Tensor:
        self.seed.add_(1)
        return gumbel_max(logits.contiguous(), self.seed, self.temperature)

    def _propose(self) -> torch.Tensor:
        """[n, draft] guessed next tokens. Every place (answer o, column e) whose next
        token is already known is scored by how many of the sequence's last tokens match
        there (2 to 4), then own text before the others, then the latest column."""
        C = self.out.shape[1]
        hit = (self.cols < self.pos.view(-1, 1)).unsqueeze(0)      # [1, n, C]: next token known
        length = torch.zeros((), dtype=torch.long, device=self.out.device)
        for back in range(4):
            key = self.out.gather(1, (self.pos - back).clamp_min(0).view(-1, 1))  # [n, 1]
            prev = torch.roll(self.out, back, dims=1)               # prev[o, e] = out[o, e - back]
            hit = hit & (prev.unsqueeze(0) == key.unsqueeze(1)) & (self.cols >= back)
            length = length + hit
        score = torch.where(length >= 2, (length * 2 + self.own) * C + self.cols, -1)
        best = score.view(self.n, -1).argmax(1)                     # no match: any guess is safe
        idx = (best % C).view(-1, 1) + 1 + self.ar[:-1]
        return self.out[(best // C).view(-1, 1), idx.clamp_max(C - 1)]

    def _step(self) -> None:
        n, T = self.n, 1 + self.draft
        self.out.scatter_(1, self.pos.view(-1, 1), self.tok.view(-1, 1))
        toks = self.tok.view(-1, 1)
        if self.draft:
            toks = torch.cat([toks, self._propose()], 1)            # [n, T]
        q_pos = self.pos.view(-1, 1) + self.ar
        self.out.scatter_(1, q_pos, toks)  # kept guesses are now text; others get overwritten
        y = self._sample(forward_tokens(self.eng, toks.view(-1), q_pos.view(-1), self.kv, self.att,
                                        B=n)).view(n, T)
        kept = torch.cumprod((toks[:, 1:] == y[:, :-1]).long(), 1).sum(1)  # [n]
        go = (~self.done).long()
        last = y.gather(1, kept.view(-1, 1)).view(-1)
        if self.stop is not None:
            fresh = self.ar <= kept.view(-1, 1)
            self.done.logical_or_((torch.isin(y, self.stop) & fresh).any(1))
        self.tok.copy_(torch.where(go.bool(), last, self.tok))
        self.pos.add_((kept + 1) * go)
        self.done.logical_or_(self.pos >= self.limit)

    @torch.inference_mode()
    def start(self, prompt: torch.Tensor) -> None:
        """Prefill once, copy the prompt's KV to every sequence, sample N first tokens."""
        eng, L = self.eng, prompt.shape[0]
        logits = eng.forward(prompt, torch.zeros(1, dtype=torch.long, device=eng.device))
        self.kv[:, :, :, :, :L] = eng.kv_cache[:, :, :, :L].unsqueeze(0)
        self.out[:, :L] = prompt
        self.tok.copy_(self._sample(logits.unsqueeze(0).expand(self.n, -1)))
        self.pos.fill_(L)
        self.done.zero_()
        if self.stop is not None:
            self.done.copy_(torch.isin(self.tok, self.stop))
        # a step may pass the limit by `draft` tokens and then still write `draft` guesses
        self.limit.fill_(eng.max_ctx - 1 - 2 * self.draft)
        self.prompt_len = L
        if self.graph is None:
            state = (self.tok, self.pos, self.kv, self.out, self.done)
            saved = [x.clone() for x in state]
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    self._step()
            torch.cuda.current_stream().wait_stream(s)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self._step()
            for x, v in zip(state, saved):
                x.copy_(v)
            torch.cuda.synchronize()

    @torch.inference_mode()
    def run(self, max_new: int, stop_ids: list[int], check_every: int = 32,
            stop_when=None, stop_at: float | None = None) -> tuple[list[list[int]], int]:
        """Decode until every sequence has produced a stop token or max_new tokens.
        Returns each sequence's tokens (cut after its stop token) and the steps run.

        stop_when: optional callback, called after a check in which sequences finished,
        with {sequence index: tokens} of all finished sequences; returning True ends the
        run, and the unfinished sequences come back as they are (e.g. a decided vote).
        stop_at: time.perf_counter() value; no check starts that would probably end after it."""
        L = self.prompt_len
        assert L + max_new + 2 * self.draft < self.eng.max_ctx
        self.limit.fill_(L + max_new)
        stops = set(stop_ids)
        finished: dict[int, list[int]] = {}
        seen = [0] * self.n
        steps = 0
        took, rows = 0.0, [[] for _ in range(self.n)]
        while True:
            began = time.perf_counter()
            if stop_at is not None and began + took > stop_at:
                break
            for _ in range(check_every):
                self.graph.replay()
            steps += check_every
            # one transfer per check: positions, pending tokens, text
            state = torch.cat([self.pos.view(-1, 1), self.tok.view(-1, 1),
                               self.out[:, L:L + max_new]], 1).tolist()
            rows = [(r[2:2 + r[0] - L] + [r[1]])[:max_new] for r in state]
            before = len(finished)
            for b, row in enumerate(rows):
                cut = next((j for j in range(seen[b], len(row)) if row[j] in stops), None)
                seen[b] = len(row)
                if b not in finished and cut is not None:
                    finished[b] = row[:cut + 1]
            if stop_when is not None and len(finished) > before and stop_when(finished):
                break
            if all(b in finished or len(rows[b]) >= max_new for b in range(self.n)):
                break
            took = time.perf_counter() - began
        return [finished.get(b, rows[b]) for b in range(self.n)], steps
