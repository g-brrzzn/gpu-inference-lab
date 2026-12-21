"""Bytes read per decoded token, and the tokens/s roofline that follows from it.

For batch-1 decode every weight matrix is read once per token. Two exceptions:
  - token_embd: only one row is gathered per token, unless the model has no separate
    output.weight, in which case token_embd doubles as the LM head and is read in full.
  - the KV cache: read in full by attention every token; it grows with context.

roofline_tps = achievable_bandwidth / bytes_per_token
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class TokenBytes:
    weights: int  # bytes of weights streamed per token
    kv_per_ctx_token: int  # bytes of KV cache read per token, per token of context (fp16 cache)
    n_layers: int

    def at_context(self, ctx: int) -> int:
        return self.weights + self.kv_per_ctx_token * ctx


def gguf_token_bytes(path: Path) -> TokenBytes:
    from gguf import GGUFReader

    reader = GGUFReader(str(path))
    tensors = {t.name: int(t.n_bytes) for t in reader.tensors}
    has_output = "output.weight" in tensors
    embd = tensors.get("token_embd.weight", 0)
    weights = sum(tensors.values())
    if has_output:
        weights -= embd  # embedding lookup reads one row: negligible

    def field(key: str) -> int:
        f = reader.fields[key]
        return int(f.parts[f.data[0]][0])

    arch = bytes(reader.fields["general.architecture"].parts[-1]).decode()
    n_layers = field(f"{arch}.block_count")
    n_embd = field(f"{arch}.embedding_length")
    n_head = field(f"{arch}.attention.head_count")
    n_kv = field(f"{arch}.attention.head_count_kv")
    head_dim = n_embd // n_head
    kv = n_layers * 2 * n_kv * head_dim * 2  # K and V, fp16
    return TokenBytes(weights=weights, kv_per_ctx_token=kv, n_layers=n_layers)


def achievable_gbps() -> float:
    data = json.loads((ROOT / "results" / "membw.json").read_text(encoding="utf-8"))
    return float(data["gbps"]["read"])


def roofline_tps(token_bytes: int, gbps: float | None = None) -> float:
    gbps = achievable_gbps() if gbps is None else gbps
    return gbps * 1e9 / token_bytes


if __name__ == "__main__":
    gbps = achievable_gbps()
    print(f"achievable read bandwidth: {gbps} GB/s (results/membw.json)")
    for p in sorted((ROOT / "models").rglob("*.gguf")):
        tb = gguf_token_bytes(p)
        b = tb.at_context(128)
        print(f"{p.name:<40} {b / 2**20:8.1f} MiB/token @ctx128  roofline {roofline_tps(b, gbps):7.0f} tok/s")
