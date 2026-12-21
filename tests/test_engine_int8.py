"""INT8 engine: prefill dequantizes the INT8 decode weights (the FP16 copies are
dropped); each must equal dequantize(quantize(FP16)) in the checkpoint's row order."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import triton_kernels as tk  # noqa: E402
from engine.models import DEFAULT_MODEL  # noqa: E402
from engine.qwen2 import Qwen2Engine  # noqa: E402

MODEL = ROOT / "models" / DEFAULT_MODEL


@pytest.mark.skipif(not (MODEL / "model.safetensors").exists(), reason="model not downloaded")
def test_int8_prefill_weights():
    f = Qwen2Engine(MODEL, backend="triton", weights="fp16")
    layers = (0, f.cfg.layers - 1)
    ref = {i: {n: f.layers[i][n].clone() for n in ("w_qkv", "w_o", "w_gate_up", "w_down")} for i in layers}
    del f
    torch.cuda.empty_cache()
    q = Qwen2Engine(MODEL, backend="triton", weights="int8")
    assert all(q.layers[i][n] is None for i in layers for n in ref[i])  # one copy only
    for i, mats in ref.items():
        for n, w in mats.items():
            torch.testing.assert_close(q._prefill_w(i, n), tk.dequantize_int8(*tk.quantize_int8(w)).half(),
                                       rtol=0, atol=0)
