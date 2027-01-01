"""Would INT4 weights make the engine worth using against llama.cpp's Q4_K_M? An estimate from stored runs, no GPU.

Time of a token: weights read / 568.7 GB/s + 16.1 us per layer (F39, fitted on INT8 and FP16; that INT4 kernels would be as efficient is assumed).
Quality: loss of perplexity against FP16. F50 measured simulated weights with a share of the matrices in 8 bits and the rest in 4 (one scale per 32
weights, plain rounding). The estimate takes the mix whose loss equals that of Q4_K_M, and the bound "all 4 bits" as if a better quantizer had no more loss than Q4_K_M.
The 7B has no perplexity runs here, so it gets the mix of the 1.5B.

Usage: python bench/int4_estimate.py. Writes results/int4_estimate.json.
"""

from __future__ import annotations

import json
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results"


def load(name):
    return json.loads((RES / name).read_text(encoding="utf-8-sig"))


def read_time_for(rows, loss):
    """Reading time against all-4-bit weights at which the mix by matrix loses this share of perplexity (linear between measured points)."""
    base = next(r["ppl"] for r in rows if r["method"] == "FP16")
    pts = sorted((r["read_time"], r["ppl"] / base - 1) for r in rows if r["method"] in ("all 4 bits", "by matrix", "all 8 bits"))
    for (t0, l0), (t1, l1) in zip(pts, pts[1:]):
        if l0 >= loss >= l1:
            return t0 + (t1 - t0) * (l0 - loss) / (l0 - l1)
    raise ValueError("loss outside the measured range")


def main():
    fit = load("predict_time.json")
    c, shapes = fit["constants"], dict(fit["weights_GB_layers"])
    hidden, inner, layers, kv, vocab = 3584, 18944, 28, 512, 152064  # Qwen2.5-7B, from its public config
    per_layer = (hidden + 2 * kv) * hidden + hidden * hidden + 3 * inner * hidden
    shapes["Qwen2.5-7B-Instruct"] = [round((layers * per_layer + vocab * hidden) * (1 + 2 / 128) / 1e9, 3), layers]

    def tok_s(gb, n):
        return 1e3 / (1e3 * gb / c["B1_GBps"] + c["c1_us_per_layer"] * n / 1e3)

    def q4(name, f16, q4_ppl, speeds):
        return {"loss": q4_ppl / f16 - 1, "tok_s": sum(speeds) / len(speeds), "name": name}
    ppl15 = load("llama_perplexity_qwen2.5-1.5b.json")["ppl"]
    rival = {"Qwen2.5-0.5B-Instruct": q4("F21", 13.789, 14.063, (575, 584)),
             "Qwen2.5-1.5B-Instruct": q4("F23", ppl15["f16"]["ppl"], ppl15["q4_k_m"]["ppl"], (344, 347)),
             "Qwen2.5-7B-Instruct": {"loss": None, "tok_s": load("speed_7b_draft.json")["none"]["tok_s"], "name": "served, sampling included"}}
    mix = {m: read_time_for(load(f)["rows"], rival[m]["loss"]) for m, f in (("Qwen2.5-0.5B-Instruct", "block_precision.json"),
                                                                       ("Qwen2.5-1.5B-Instruct", "block_precision_qwen2.5-1.5b.json"))}
    mix["Qwen2.5-7B-Instruct"] = mix["Qwen2.5-1.5B-Instruct"]
    out = {}
    for m, r in rival.items():
        gb, n = shapes[m]
        half = gb / (1 + 2 / 128) * (0.5 + 2 / 32)  # all 4 bits, one 16-bit scale per 32 weights
        full8 = gb / (1 + 2 / 128) * (1 + 2 / 32)
        share8 = mix[m] - 1  # read_time 1 is all 4 bits, 2 is all 8 bits
        size = half + share8 * (full8 - half)
        out[m] = {"int8_GB": gb, "int8_tok_s": round(tok_s(gb, n)), "q4_k_m_tok_s": round(r["tok_s"], 1), "q4_k_m_loss_%": None if r["loss"] is None else round(100 * r["loss"], 1),
                  "share_in_8_bits": round(share8, 2), "mix_GB": round(size, 2), "mix_tok_s": round(tok_s(size, n)), "mix_gain": round(tok_s(size, n) / r["tok_s"], 2),
                  "all4_GB": round(half, 2), "all4_tok_s": round(tok_s(half, n)), "all4_gain": round(tok_s(half, n) / r["tok_s"], 2)}
        print(m, out[m])
    (RES / "int4_estimate.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
