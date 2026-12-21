"""Model selection shared by the bench scripts.

Models live in models/<name> (Hugging Face snapshot). The default is the project's
first model; results for any other model get a suffix so they do not overwrite it.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "Qwen2.5-0.5B-Instruct"


def model_dir(name: str = DEFAULT_MODEL) -> Path:
    d = ROOT / "models" / name
    if not (d / "config.json").exists():
        raise FileNotFoundError(f"{d} has no config.json")
    return d


def result_suffix(name: str = DEFAULT_MODEL) -> str:
    """'' for the default model, else e.g. '_qwen2.5-1.5b'."""
    if name == DEFAULT_MODEL:
        return ""
    return "_" + name.lower().replace("-instruct", "")


def gemv_problems(name: str = DEFAULT_MODEL) -> tuple[dict, tuple[int, int, int]]:
    """Engine GEMV problems of a Qwen2- or Llama-architecture model: name -> (N output rows, K,
    norm, glu, add_residual, bias, rope), and (heads, kv_heads, head_dim)."""
    c = json.loads((model_dir(name) / "config.json").read_text(encoding="utf-8"))
    d, ff, h, kvh = c["hidden_size"], c["intermediate_size"], c["num_attention_heads"], c["num_key_value_heads"]
    hd = c.get("head_dim") or d // h
    bias = c.get("attention_bias", c.get("model_type") == "qwen2")
    qkv = (h + 2 * kvh) * hd
    problems = {
        "qkv": (qkv, d, True, False, False, bias, False),
        "qkv_rope": (qkv, d, True, False, False, bias, True),
        "o_proj": (d, h * hd, False, False, True, False, False),
        "gate_up": (ff, d, True, True, False, False, False),
        "down": (d, ff, False, False, True, False, False),
        "lm_head": (c["vocab_size"], d, True, False, False, False, False),
    }
    return problems, (h, kvh, hd)
