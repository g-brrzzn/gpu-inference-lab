"""N sampled answers at once, for about the time of one.

At batch 1 decode is bound by streaming the weights (FINDINGS F27): one step for 16
independent sequences reads the weights once, like one step for one sequence. This
module decodes N sequences that share a prompt, each with its own KV cache, in one CUDA
graph per step, with temperature sampling on the GPU (Gumbel-max: argmax of
logits / temperature + Gumbel noise, which samples from softmax(logits / temperature)).
"""

from __future__ import annotations

import torch

from engine.speculative import BLOCK_M, MultiAttention, forward_tokens


class ParallelSampler:
    def __init__(self, eng, n: int, temperature: float = 0.7):
        assert 1 <= n <= BLOCK_M and eng.weights == "int8"
        cfg = eng.cfg
        self.eng, self.n, self.temperature = eng, n, temperature
        dev, C = eng.device, eng.max_ctx
        self.kv = torch.zeros((n, cfg.layers, 2, cfg.kv_heads, C, cfg.head_dim), dtype=eng.dtype, device=dev)
        self.att = MultiAttention(cfg.heads, cfg.kv_heads, cfg.head_dim, C, 1, dev, max_b=n)
        self.tok = torch.zeros(n, dtype=torch.long, device=dev)
        self.pos = torch.zeros(n, dtype=torch.long, device=dev)
        self.out = torch.zeros(n, C, dtype=torch.long, device=dev)
        self.graph = None

    def _sample(self, logits: torch.Tensor) -> torch.Tensor:
        u = torch.rand(logits.shape, device=logits.device, dtype=torch.float32).clamp_(1e-20, 1.0)
        return (logits.float() / self.temperature - torch.log(-torch.log(u))).argmax(-1)

    def _step(self) -> None:
        self.out.scatter_(1, self.pos.view(-1, 1), self.tok.view(-1, 1))
        logits = forward_tokens(self.eng, self.tok, self.pos, self.kv, self.att, B=self.n)
        self.tok.copy_(self._sample(logits))
        self.pos.add_(1)

    @torch.inference_mode()
    def start(self, prompt: torch.Tensor) -> None:
        """Prefill once, copy the prompt's KV to every sequence, sample N first tokens."""
        eng, L = self.eng, prompt.shape[0]
        logits = eng.forward(prompt, torch.zeros(1, dtype=torch.long, device=eng.device))
        self.kv[:, :, :, :, :L] = eng.kv_cache[:, :, :, :L].unsqueeze(0)
        self.tok.copy_(self._sample(logits.unsqueeze(0).expand(self.n, -1)))
        self.pos.fill_(L)
        self.prompt_len = L
        if self.graph is None:
            saved = (self.tok.clone(), self.pos.clone(), self.kv.clone())
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    self._step()
            torch.cuda.current_stream().wait_stream(s)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self._step()
            self.tok.copy_(saved[0]); self.pos.copy_(saved[1]); self.kv.copy_(saved[2])
            torch.cuda.synchronize()

    @torch.inference_mode()
    def run(self, max_new: int, stop_ids: list[int], check_every: int = 32,
            stop_when=None) -> tuple[list[list[int]], int]:
        """Decode until every sequence has produced a stop token or max_new tokens.
        Returns each sequence's tokens (cut after its stop token) and the steps run.

        stop_when: optional callback, called after a check in which sequences finished,
        with {sequence index: tokens} of all finished sequences; returning True ends the
        run, and the unfinished sequences come back as they are (e.g. a decided vote)."""
        L = self.prompt_len
        assert L + max_new + check_every <= self.eng.max_ctx
        stops = set(stop_ids)
        finished: dict[int, list[int]] = {}
        steps = 0
        while steps < max_new and len(finished) < self.n:
            for _ in range(check_every):
                self.graph.replay()
            new = self.out[:, L + steps:L + steps + check_every].tolist()  # waits for the GPU
            before = len(finished)
            for b, row in enumerate(new):
                cut = next((j for j, t in enumerate(row) if t in stops), None)
                if b not in finished and cut is not None:
                    finished[b] = self.out[b, L:L + steps + cut + 1].tolist()
            steps += check_every
            if stop_when is not None and len(finished) > before and stop_when(finished):
                break
        rows = self.out[:, L:L + min(steps, max_new)].tolist()
        return [finished.get(b, rows[b])[:max_new] for b in range(self.n)], steps
