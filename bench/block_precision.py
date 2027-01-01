"""Is precision chosen by block of 512 weights better than precision chosen by matrix, at equal reading time?

Follow-up of F49. Compressible memory would let the high 4 bits of 8-bit weights be zero, and cheap to read, in any
block of 512 weights that needs only 4 bits. That is worth building only if choosing by block beats giving 8 bits to
whole matrices, which needs no compression. Weights are only simulated here (quantized, then kept in FP16).

Base: symmetric 4 bits, one scale per 32 weights. A share f of the weights gets 8 bits instead, the ones with
the largest gain. Gain = (error at 4 bits - error at 8 bits) x mean input^2 x mean gradient^2 at the output, from
16 chunks of text that are not scored. Reading time against packed 4 bits:
  by matrix   1 + f
  by block    1 + f + z (1 - f), z = time of a zero half-block against a full one (F49: 0.149)

Perplexity: WikiText-2 test, first 80 chunks of 512 tokens, second half scored, as in bench/perplexity.py.

Usage: python bench/block_precision.py [--model Qwen2.5-0.5B-Instruct]
Writes results/block_precision{suffix}.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.models import ROOT, model_dir, result_suffix  # noqa: E402

CTX, SCORED, CALIBRATION, GROUP, BLOCK = 512, 80, range(400, 416), 32, 512
ZERO = 0.149
TIMES = (1.15, 1.25, 1.35, 1.5, 1.7)


def quantize(w, bits):
    g = w.float().view(w.shape[0], -1, GROUP)
    top = (1 << (bits - 1)) - 1
    s = g.abs().amax(-1, keepdim=True).clamp_min(1e-9) / top
    return (torch.round(g / s) * s).view_as(w)


def nll(model, chunks):
    """Sum of the negative log-likelihood of the second half of each chunk."""
    out = []
    with torch.inference_mode():
        for c in chunks.split(4):
            x = model(c).logits[:, CTX // 2 - 1:-1].float()
            out.append(torch.nn.functional.cross_entropy(x.flatten(0, 1), c[:, CTX // 2:].flatten(), reduction="none").view(len(c), -1).sum(1))
    return torch.cat(out).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen2.5-0.5B-Instruct")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(model_dir(args.model))
    ids = torch.tensor(tok((ROOT / ".cache" / "data" / "wiki.test.raw").read_text(encoding="utf-8")).input_ids)
    chunks = ids[: len(ids) // CTX * CTX].view(-1, CTX).cuda()
    model = AutoModelForCausalLM.from_pretrained(model_dir(args.model), dtype=torch.float16).cuda()
    if model.config.tie_word_embeddings:  # the engine reads the LM head like any other matrix
        model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())
    mats = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    mats = {n: m for n, m in mats.items() if m.in_features % BLOCK == 0 or m.in_features % GROUP == 0}

    # mean input^2 per column and mean output gradient^2 per matrix
    x2, g2, hooks = {n: 0.0 for n in mats}, {n: 0.0 for n in mats}, []
    for p in model.parameters():
        p.requires_grad_(False)
    model.get_input_embeddings().register_forward_hook(lambda m, a, o: o.requires_grad_(True))
    for n, m in mats.items():
        def see(mod, a, o, n=n):
            x2[n] = x2[n] + a[0].detach().float().pow(2).mean((0, 1))
            o.register_hook(lambda g: g2.__setitem__(n, g2[n] + (g.float() / 64).pow(2).mean().item()))
        hooks.append(m.register_forward_hook(see))
    for i in CALIBRATION:
        c = chunks[i:i + 1]
        x = model(c).logits[:, :-1].float()
        (64 * torch.nn.functional.cross_entropy(x.flatten(0, 1), c[:, 1:].flatten(), reduction="sum")).backward()
    for h in hooks:
        h.remove()
    assert all(np.isfinite(g) and g > 0 for g in g2.values()), "a gradient overflowed or vanished"

    # gain of 8 bits per block (columns in runs of 512, the last run of a row may be shorter)
    full, gain, size = {}, {}, {}
    for n, m in mats.items():
        w = m.weight.data
        full[n] = w.cpu().clone()
        d = ((w.float() - quantize(w, 4)).pow(2) - (w.float() - quantize(w, 8)).pow(2)) * x2[n] * g2[n]
        pad = -w.shape[1] % BLOCK
        gain[n] = torch.nn.functional.pad(d, (0, pad)).view(w.shape[0], -1, BLOCK).sum(-1)
        size[n] = torch.nn.functional.pad(torch.ones_like(d), (0, pad)).view(w.shape[0], -1, BLOCK).sum(-1)
    total = sum(s.sum().item() for s in size.values())

    def run(choose):
        """choose(name) -> bool [rows, blocks], True where the block gets 8 bits."""
        for n, m in mats.items():
            w = full[n].cuda()
            big = choose(n).repeat_interleave(BLOCK, 1)[:, : w.shape[1]]
            m.weight.data.copy_(torch.where(big, quantize(w, 8), quantize(w, 4)))
        return nll(model, chunks[:SCORED])

    def threshold(density, weight, f):
        order = torch.argsort(density, descending=True)
        k = int((torch.cumsum(weight[order], 0) <= f * total).sum())
        return density[order][max(k - 1, 0)] if k else density.max() + 1
    tokens = SCORED * (CTX // 2)
    base = nll(model, chunks[:SCORED])
    res = {"model": args.model, "scored_tokens": tokens, "zero_block_time": ZERO, "rows": []}

    def add(name, time, f, x):
        res["rows"].append({"method": name, "read_time": round(time, 3), "share_8bit": round(f, 3), "ppl": round(float(np.exp(x.sum() / tokens)), 3)})
        print(res["rows"][-1], flush=True)
        return x
    add("FP16", 4.0, 0, base)
    add("all 4 bits", 1.0, 0, run(lambda n: torch.zeros_like(gain[n], dtype=torch.bool)))
    add("all 8 bits", 2.0, 1, run(lambda n: torch.ones_like(gain[n], dtype=torch.bool)))
    density = torch.cat([(gain[n] / size[n]).flatten() for n in mats])
    weight = torch.cat([size[n].flatten() for n in mats]).double()
    names = list(mats)
    m_density = torch.tensor([(gain[n].sum() / size[n].sum()).item() for n in names], dtype=torch.float64)
    m_weight = torch.tensor([size[n].sum().item() for n in names], dtype=torch.float64)
    for t in TIMES:
        f_block, f_mat = max(0.0, (t - 1 - ZERO) / (1 - ZERO)), t - 1
        cut = threshold(density, weight, f_block)
        a = add("by block", t, f_block, run(lambda n: gain[n] / size[n] >= cut))
        # matrices are taken greedily while they fit, so that the last bit of time is used too
        left, chosen = f_mat * total, set()
        for j in torch.argsort(m_density, descending=True).tolist():
            if m_weight[j] <= left:
                chosen.add(names[j])
                left -= m_weight[j].item()
        b = add("by matrix", t, (f_mat * total - left) / total, run(lambda n: torch.full_like(gain[n], n in chosen, dtype=torch.bool)))
        d = (a - b) / (CTX // 2)
        res["rows"][-1]["block_minus_matrix_nll"] = [round(float(d.mean()), 5), round(float(d.std(ddof=1) / len(d) ** 0.5), 5)]
        print("   block minus matrix, nll per token and its error:", res["rows"][-1]["block_minus_matrix_nll"], flush=True)
    res["gain_held_by_top_blocks"] = {s: round(float(torch.sort(density * weight, descending=True).values[: int(len(density) * s)].sum() / (density * weight).sum()), 3)
                                      for s in (0.01, 0.1, 0.25, 0.5)}
    print(res["gain_held_by_top_blocks"])
    (ROOT / "results" / f"block_precision{result_suffix(args.model)}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
