"""Hypothesis H1 of docs/RESEARCH_PLAN.md, on stored runs, CPU only: can step times of a
model that was not measured be predicted from its shape and a few constants of the GPU?

  one-token step      t = W / B1 + c1 * L
  step of up to 16 rows    t = W / B2 + c2 * L + e * rows * W

W: GB of INT8 weights read per step (from config.json), L: layers, rows: tokens in the
step. B1, B2 are effective bandwidths, c the cost per layer of launches and small kernels,
e the arithmetic per row. Constants are fitted on Qwen2.5-0.5B and 1.5B only and applied
to Qwen2.5-3B and Llama-3.2-1B. H1 fails if any error on those is above 15%.

The end-to-end check predicts the decode time of the 3B's votes in
results/confirm_vote_qwen2.5-3b.json from the number of steps they took.

The held-out times had been seen before this was written, so this is a check of the
model's form and not a blind prediction. Usage: python bench/predict_time.py
Writes results/predict_time.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.models import ROOT, gemv_problems, model_dir  # noqa: E402

RES = ROOT / "results"
Q05, Q15, Q3, L1 = ("Qwen2.5-0.5B-Instruct", "Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct", "Llama-3.2-1B-Instruct")
LIMIT = 0.15


def shape(model: str) -> tuple[float, int]:
    """(GB of INT8 weights and scales read per step, layers)."""
    layers = json.loads((model_dir(model) / "config.json").read_text())["num_hidden_layers"]
    probs, _ = gemv_problems(model)
    size = {k: (2 * p[0] if p[3] else p[0]) * p[1] * (1 + 2 / 128) for k, p in probs.items()}
    return (layers * sum(size[k] for k in ("qkv", "o_proj", "gate_up", "down")) + size["lm_head"]) / 1e9, layers


def load(name):
    return json.loads((RES / name).read_text(encoding="utf-8-sig"))


def median_ms(name, runtime="engine triton int8"):
    return 1e3 / float(np.median([r["tok_s"] for r in load(name) if r["runtime"] == runtime]))


def multi_points(model, sfx):
    cost = load(f"parallel_step_cost{sfx}.json")["ms_per_step"]
    pts = [(model, int(k[10:]), v, "parallel answers") for k, v in cost.items() if k.startswith("parallel_n")]
    for d, r in load(f"sibling_draft{sfx}.json")["draft"].items():
        pts.append((model, 8 * (1 + int(d)), r["ms_per_step"], f"8 answers, {d} guesses"))
    return pts


def fit(rows, y):
    """Least squares on relative error, coefficients kept non-negative."""
    a, y = np.array(rows, float), np.array(y, float)
    keep = list(range(a.shape[1]))
    while True:
        x = np.linalg.lstsq(a[:, keep] / y[:, None], np.ones(len(y)), rcond=None)[0]
        if (x >= 0).all():
            break
        keep.pop(int(np.argmin(x)))
    out = np.zeros(a.shape[1])
    out[keep] = x
    return out


def main():
    s = {m: shape(m) for m in (Q05, Q15, Q3, L1)}
    one = [(Q05, median_ms("compare_quant.json")), (Q15, median_ms("compare_quant_qwen2.5-1.5b.json"))]
    # F29, ms of a T-token pass of the 0.5B and 1.5B (docs/FINDINGS.md)
    f29 = {Q05: {2: 1.73, 5: 1.83, 9: 1.88}, Q15: {2: 3.89, 5: 4.04, 9: 4.34}}
    multi = [(m, t, v, "tokens of one answer") for m, d in f29.items() for t, v in d.items()]
    multi += multi_points(Q15, "_qwen2.5-1.5b")
    c1 = fit([[*s[m]] for m, _ in one], [t for _, t in one])

    def feat(m, rows):
        w, layers = s[m]
        return [w, layers, rows * w]
    c2 = fit([feat(m, r) for m, r, _, _ in multi], [t for _, _, t, _ in multi])
    checks = []

    def check(group, model, what, pred, real):
        checks.append({"set": group, "model": model, "what": what, "predicted": round(float(pred), 3),
                       "measured": round(float(real), 3), "error": round(float(pred / real - 1), 3)})
    for m, t in one:
        check("fit", m, "one-token step, ms", c1 @ s[m], t)
    for m, r, t, w in multi:
        check("fit", m, f"{w}, {r} rows, ms", c2 @ feat(m, r), t)
    check("held out", L1, "one-token step, ms", c1 @ s[L1], median_ms("compare_quant_llama-3.2-1b.json"))
    check("held out", Q3, "one-token step, ms", c1 @ s[Q3],
          load("parallel_step_cost_qwen2.5-3b.json")["ms_per_step"]["plain_1token_graph"])
    for m, r, t, w in multi_points(Q3, "_qwen2.5-3b"):
        check("held out", m, f"{w}, {r} rows, ms", c2 @ feat(m, r), t)
    v = [r["V"] for r in load("confirm_vote_qwen2.5-3b.json")["rows"]]
    check("held out", Q3, "votes end to end, decode s", np.mean([x["steps"] for x in v]) * (c2 @ feat(Q3, 16)) / 1e3,
          np.mean([x["s"] - x["prefill_s"] for x in v]))
    # Blind prediction (committed before bench/predict_round.py measured it): one round of
    # speculative decoding = 2-token draft pass + k - 1 draft steps + (k + 1)-token check
    rounds = {f"{m} k={k}": round(float(c2 @ feat(Q05, 2) + (k - 1) * (c1 @ s[Q05]) + c2 @ feat(m, k + 1)), 3)
              for m in (Q15, Q3) for k in (4, 6)}
    held = [c for c in checks if c["set"] == "held out"]
    naive = [{"model": c["model"], "what": c["what"], "error": round(s[c["model"]][0] / 562 * 1e3 / c["measured"] - 1, 3)}
             for c in held if c["what"].endswith("ms")]
    out = {"constants": {"B1_GBps": round(float(1e3 / c1[0]), 1), "c1_us_per_layer": round(float(c1[1] * 1e3), 1),
                         "B2_GBps": round(float(1e3 / c2[0]), 1), "c2_us_per_layer": round(float(c2[1] * 1e3), 1),
                         "e_us_per_row_and_GB": round(float(c2[2] * 1e3), 1)},
           "weights_GB_layers": {m: [round(w, 3), n] for m, (w, n) in s.items()},
           "held_out_max_error": max(abs(c["error"]) for c in held),
           "held_out_mean_error": round(float(np.mean([abs(c["error"]) for c in held])), 3),
           "H1_holds": max(abs(c["error"]) for c in held) <= LIMIT,
           "bandwidth_only_mean_error": round(float(np.mean([abs(c["error"]) for c in naive])), 3), "round_ms_predicted": rounds, "checks": checks}
    print({k: v for k, v in out.items() if k != "checks"})
    for c in checks:
        print(f"{c['set']:9s}{c['model']:24s}{c['what']:44s}{c['predicted']:8.3f}{c['measured']:8.3f}{c['error']:+8.1%}")
    (RES / "predict_time.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
