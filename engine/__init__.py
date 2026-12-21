"""Minimal batch-1 inference engine for Llama-family models (Qwen2 first)."""

import os
from pathlib import Path

# Keep compiler caches inside the repository (docs/SETUP.md): Triton and TorchInductor
# default to the user profile on C:.
_CACHE = Path(__file__).resolve().parents[1] / ".cache"
os.environ.setdefault("TRITON_CACHE_DIR", str(_CACHE / "triton"))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(_CACHE / "inductor"))
