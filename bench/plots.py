"""Figures for README.md, docs/STUDY.md and docs/PAPER.md, drawn from the results/*.json files (no numbers typed in).

Writes docs/figures/*.svg. Static images, light surface; categorical slots and text
inks from the reference palette of the dataviz method (validated adjacent pairs).
Usage: python bench/plots.py [figures, e.g. deadline tests]
"""

from __future__ import annotations

import json
import random
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "docs" / "figures"
ENGINE, LLAMA, THIRD, FOURTH, FIFTH = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
MODELS = [("", "Qwen2.5-0.5B"), ("_qwen2.5-1.5b", "Qwen2.5-1.5B"), ("_llama-3.2-1b", "Llama-3.2-1B")]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "svg.fonttype": "path", "figure.dpi": 100,
})


def load(name):
    return json.loads((RES / name).read_text(encoding="utf-8-sig"))


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", (OUT / name).relative_to(ROOT))


def fig_speedup():
    """Engine / llama.cpp per model, FP16 vs F16 and INT8 vs Q8_0, back-to-back rounds."""
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    w = 0.36
    for j, (suffix, _label) in enumerate(MODELS):
        rows = defaultdict(list)
        for x in load(f"compare_quant{suffix}.json"):
            rows[(x["round"], x["runtime"])] = x["tok_s"]
        rounds = sorted({r for r, _ in rows})
        for k, (eng, ref, color, name) in enumerate([
                ("engine triton fp16", "llama.cpp f16", ENGINE, "FP16 vs llama.cpp F16"),
                ("engine triton int8", "llama.cpp q8_0", LLAMA, "INT8 vs llama.cpp Q8_0")]):
            ratios = [rows[(r, eng)] / rows[(r, ref)] for r in rounds]
            x = j + (k - 0.5) * w
            med = st.median(ratios)
            ax.bar(x, med - 1, bottom=1, width=w - 0.04, color=color, label=name if j == 0 else None)
            ax.vlines(x, min(ratios), max(ratios), color=TEXT2, linewidth=1.2)
            ax.text(x, max(ratios) + 0.02, f"{min(ratios):.2f}-{max(ratios):.2f}x", ha="center", va="bottom",
                    fontsize=8.5, color=TEXT)
    ax.axhline(1, color=TEXT2, linewidth=1)
    ax.set_xticks(range(len(MODELS)), [m for _, m in MODELS])
    ax.set_ylabel("speed vs llama.cpp (x)")
    ax.set_ylim(0.9, 1.75)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.set_title("Decode speed, batch 1, back to back (bar: median round; line: range)", fontsize=10, loc="left")
    save(fig, "speedup.svg")


def fig_long_context():
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    series = [
        ("long_context_before_f25.json", "int8", "0.5B INT8, before F25 fix", TEXT2, "--"),
        ("long_context.json", "int8", "0.5B INT8", ENGINE, "-"),
        ("long_context.json", "fp16", "0.5B FP16", THIRD, "-"),
        ("long_context_qwen2.5-1.5b.json", "int8", "1.5B INT8", LLAMA, "-"),
        ("long_context_qwen2.5-1.5b.json", "fp16", "1.5B FP16", FOURTH, "-"),
    ]
    for f, w, label, color, ls in series:
        rows = [r for r in load(f)["rows"] if r["engine_weights"] == w]
        d = [r["depth"] for r in rows]
        y = [r["ratio"] for r in rows]
        ax.plot(d, y, ls, color=color, linewidth=2, marker="o", markersize=5, label=label)
        dy = {"0.5B FP16": 8, "1.5B INT8": -2, "0.5B INT8": -11}.get(label, 0)  # ends within 0.1x
        ax.annotate(label, (d[-1], y[-1]), xytext=(6, dy), textcoords="offset points", va="center",
                    fontsize=8.5, color=TEXT)
    ax.axhline(1, color=TEXT2, linewidth=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks([512, 2048, 8192, 16384, 32768], ["512", "2k", "8k", "16k", "32k"])
    ax.set_xlabel("tokens already in the KV cache")
    ax.set_ylabel("engine / llama.cpp (x)")
    ax.set_xlim(400, 90000)
    ax.set_title("Lead vs context length (F25)", fontsize=10, loc="left")
    save(fig, "long_context.svg")


def fig_breakdown():
    """Per-token time, 0.5B Q8_0 vs engine INT8, from Nsight captures (scaled to busy)."""
    groups = {
        "matvec": ["matvec (weights x activation)", "_gemv_kernel"],
        "norm, act. quant, RoPE, KV write": ["rms_norm", "quantize activations", "rope", "kv cache write",
                                              "get_rows", "elementwise (add/mul)", "reduce_kernel",
                                              "indexSelectSmallIndex", "index_elementwise_kernel",
                                              "vectorized_elementwise_kernel"],
        "attention": ["attention (flash)", "_attn_split_kernel"],
    }
    colors = [ENGINE, THIRD, FOURTH, FIFTH, TEXT2]
    runs = [("llama.cpp Q8_0", load("nsys_llama_q8_0_qwen2.5-0.5b.json")),
            ("engine INT8", load("nsys_engine_int8_qwen2.5-0.5b.json"))]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    for i, (_name, r) in enumerate(runs):
        fam = {x["family"]: x["us_per_token"] for x in r["families"]}
        parts = {g: sum(fam.get(k, 0) for k in ks) for g, ks in groups.items()}
        scale = r["median_us"]["busy"] / sum(parts.values())
        parts = {g: v * scale for g, v in parts.items()}
        parts["launch gaps"] = r["median_us"]["gaps"]
        parts["GPU idle (host sampling)"] = r["median_us"]["idle"]
        left = 0
        for (g, v), c in zip(parts.items(), colors):
            ax.barh(i, v, left=left, color=c, height=0.55, edgecolor="white", linewidth=2,
                    label=g if i == 0 else None)
            left += v
        ax.text(left + 20, i, f"{left:.0f} us", va="center", fontsize=9, color=TEXT)
    ax.set_yticks([0, 1], [n for n, _ in runs])
    ax.invert_yaxis()
    ax.set_xlabel("us per token (Nsight Systems, median)")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, ncol=3, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    ax.set_title("Where a token's time goes, Qwen2.5-0.5B (F26; engine fuses the small kernels)",
                 fontsize=10, loc="left")
    save(fig, "breakdown.svg")


def fig_persistent():
    g = load("grid_sync.json")["runs"]
    b = load("persistent_chain_best.json")["us_per_step"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1, 1.6]})
    vals = [st.mean(g["graph_G48"]["us_per_step"]), st.mean(g["barrier_G48"]["us_per_step"])]
    a1.bar([0, 1], vals, color=[LLAMA, ENGINE], width=0.6)
    for i, v in enumerate(vals):
        a1.text(i, v + 0.01, f"{v:.2f} us", ha="center", va="bottom", fontsize=9)
    a1.set_xticks([0, 1], ["kernel boundary\nin CUDA graph", "grid barrier\n(persistent)"])
    a1.set_ylabel("us per step")
    a1.set_ylim(0, 0.85)
    a1.set_title("Barrier vs launch (F22)", fontsize=10, loc="left")
    a1.grid(axis="x", visible=False)
    keys = [("graph", "separate\nkernels"), ("persist", "persistent"), ("prefetch", "persistent\n+ prefetch"),
            ("engine_gemv", "tuned engine\nGEMV")]
    w = 0.38
    for j, (n, color) in enumerate([("896", ENGINE), ("1536", LLAMA)]):
        xs = [i + (j - 0.5) * w for i in range(len(keys))]
        ys = [b[n][k] for k, _ in keys]
        a2.bar(xs, ys, width=w - 0.04, color=color, label=f"n={n} ({float(n) ** 2 * 2 / 1e6:.1f} MB/step)")
        for x, y in zip(xs, ys):
            a2.text(x, y + 0.15, f"{y:.2f}", ha="center", va="bottom", fontsize=7.5)
    a2.set_xticks(range(len(keys)), [lab for _, lab in keys], fontsize=8.5)
    a2.set_ylim(0, 13.5)
    a2.set_ylabel("us per GEMV step")
    a2.set_title("Dependent GEMV chain, best tiling each (F24)", fontsize=10, loc="left")
    a2.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    a2.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "persistent.svg")


def fig_roofline():
    """Share of the weight-bytes roofline per runtime and model (last back-to-back run)."""
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    entries = [("llama.cpp f16", "f16", "llama.cpp F16", LLAMA), ("engine triton fp16", None, "engine FP16", ENGINE),
               ("llama.cpp q8_0", "q8_0", "llama.cpp Q8_0", FOURTH), ("engine triton int8", None, "engine INT8", THIRD)]
    w = 0.2
    for j, (suffix, _label) in enumerate(MODELS):
        rows = defaultdict(list)
        for x in load(f"compare_quant{suffix}.json"):
            rows[x["runtime"]].append(x["tok_s"])
        for k, (rt, q, name, color) in enumerate(entries):
            if q is None:
                wf = "_triton" + ("_int8" if "int8" in rt else "")
                roof = load(f"engine_decode{wf}{suffix}.json")["roofline_tok_s"]
            else:
                gdir = {"": "Qwen2.5-0.5B-Instruct", "_qwen2.5-1.5b": "Qwen2.5-1.5B-Instruct",
                        "_llama-3.2-1b": "Llama-3.2-1B-Instruct"}[suffix]
                size = (ROOT / "models" / f"{gdir}-GGUF-local" / f"{gdir.lower()}-{q}.gguf").stat().st_size
                roof = 562e9 / size
            pct = 100 * st.median(rows[rt]) / roof
            x = j + (k - 1.5) * w
            ax.bar(x, pct, width=w - 0.03, color=color, label=name if j == 0 else None)
            ax.text(x, pct + 1, f"{pct:.0f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(MODELS)), [m for _, m in MODELS])
    ax.set_ylabel("% of roofline (562 GB/s)")
    ax.set_ylim(0, 110)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=4, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.set_title("How close each runtime gets to the memory-bandwidth limit", fontsize=10, loc="left")
    save(fig, "roofline.svg")


def fig_votes():
    """GSM8K accuracy against time per problem: greedy, then majority vote over N
    parallel samples (F30)."""
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for f, label, color in [("parallel_votes_qwen2.5-1.5b.json", "Qwen2.5-1.5B", ENGINE),
                            ("parallel_votes_qwen2.5-3b.json", "Qwen2.5-3B", LLAMA)]:
        if not (RES / f).exists():
            continue
        sm = load(f)["summary"]
        xs = [sm["greedy"]["mean_wall_s"]] + [sm[f"vote_n{n}"]["est_wall_s"] for n in (4, 8, 16)]
        ys = [100 * sm["greedy"]["accuracy"]] + [100 * sm[f"vote_n{n}"]["accuracy"] for n in (4, 8, 16)]
        ax.plot(xs, ys, "-", color=color, linewidth=2, marker="o", markersize=6, label=label)
        for x, y, t in zip(xs, ys, ["1 answer", "vote of 4", "vote of 8", "vote of 16"]):
            ax.annotate(t, (x, y), xytext=(5, -12), textcoords="offset points", fontsize=8, color=TEXT2)
    ax.set_xlabel("seconds per problem (decode, INT8 engine)")
    ax.set_ylabel("GSM8K accuracy (%), 300 problems")
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Parallel answers at batch-1 cost: accuracy vs time (F30)", fontsize=10, loc="left")
    save(fig, "votes.svg")


def right_by(rows, t):
    """Share right (%) if every question is cut at t seconds. rows: (gold, answer, seconds, [(end, answer)])."""
    n = 0
    for gold, final, s, ends in rows:
        votes = Counter(a for e, a in ends if e <= t and a is not None)
        n += (final if s <= t else votes.most_common(1)[0][0] if votes else None) == gold
    return 100 * n / len(rows)


def fig_deadline():
    """Share right against a hard limit per question (F45, F47, F48). Color: model; dashes: vote; points: asked in time."""
    arc = {k: {r["i"]: r for r in load(f"arc_test_{k}.json")["rows"]} for k in "ABC"}
    both = sorted(arc["C"])
    vote3 = {r["i"]: r for r in load("h3_test_3b_V.json")["rows"]}
    p3 = {k: {r["i"]: r for r in load("protocol3_test.json")[k]} for k in "SV"}

    def rows(x, ids, ends=lambda r: r.get("finishes", [])):
        return [(x[i]["gold"], x[i]["answer"], x[i]["s"], ends(x[i])) for i in ids]

    def by_length(r):  # protocol 3 did not store when each answer ended: see bench/h3_map.py
        return [(r["s"] * n / max(r["tokens"]), a) for n, a in zip(r["tokens"], r["answers"])]
    panels = [("ARC-Challenge, 500 questions", 4.0, [
                  ("1.5B, one answer", ENGINE, "-", rows(arc["C"], both), 0), ("1.5B, vote", ENGINE, "--", rows(arc["A"], both), 0),
                  ("3B, one answer", LLAMA, "-", rows(arc["B"], both), 0)]),
              ("MMLU-Pro, 300 questions", 20.0, [
                  ("3B, vote", LLAMA, "--", rows(vote3, vote3), -4), ("7B, one answer", THIRD, "-", rows(p3["S"], vote3), 0),
                  ("7B, vote", THIRD, "--", rows(p3["V"], vote3, by_length), 0)])]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), sharey=True)
    for ax, (title, end, series) in zip(axes, panels):
        xs = [end * j / 200 for j in range(201)]
        for label, color, dash, data, dy in series:
            ys = [right_by(data, x) for x in xs]
            ax.plot(xs, ys, dash, color=color, linewidth=2)
            ax.annotate(label, (end, ys[-1]), xytext=(5, dy), textcoords="offset points", va="center", fontsize=8.5, color=TEXT)
        ax.set_xlim(0, end)
        ax.set_ylim(0, 90)
        ax.set_xlabel("time limit per question (s)")
        ax.set_title(title, fontsize=10, loc="left")
    asked = {float(t): r["right_B"] for t, r in load("h3_close_verdict.json").items() if t != "verdict"}
    axes[1].plot(list(asked), list(asked.values()), ":", color=THIRD, linewidth=1.5, marker="o", markersize=6, markeredgecolor="white")
    axes[1].annotate("7B, asked for its\nanswer in time", (8, asked[8.0]), xytext=(2, 10), textcoords="offset points", ha="left", va="bottom", fontsize=8.5, color=TEXT)
    axes[1].axvline(5, color=TEXT2, linewidth=1)
    axes[1].annotate("tested limit, 5 s", (5, 82), xytext=(5, 0), textcoords="offset points", fontsize=8.5, color=TEXT2)
    axes[0].set_ylabel("answered right within the limit (%)")
    fig.tight_layout(w_pad=6)
    save(fig, "deadline.svg")


def fig_tests():
    """Accuracy gaps of the seven tests with fixed rules (F35, F37, F44, F47, F48, F56, F61), with 95% intervals."""
    rows = load("confirm_vote_qwen2.5-1.5b.json")["rows"]
    d = [(r["V"]["answer"] == r["gold"]) - (r["S"]["answer"] == r["gold"]) for r in rows]
    rng = random.Random(0)
    boot = sorted(100 * sum(rng.choices(d, k=len(d))) / len(d) for _ in range(4000))
    arc, p3, h3, close = (load(f) for f in ("arc_verdict_test.json", "protocol3_verdict_test.json", "h3_verdict.json", "h3_close_verdict.json"))
    both, llama = load("h3_close_vote_verdict.json"), load("llama_vote_verdict.json")["gaps"]["vote minus greedy"]
    c, a, r5 = arc["A_vs_C"], arc["A_vs_B"], close["5.0"]
    items = [("1.5B: vote or one answer", "GSM8K, 250 questions, 1.43x the time", 100 * sum(d) / len(d), (boot[100], boot[3899])),
             ("1.5B: vote or one answer", "ARC-Challenge, 500 questions, 1.28x the time", 100 * c["gap"], [100 * x for x in c["gap_ci95"]]),
             ("Llama 1B: vote or one answer", "GSM8K, 519 questions, 1.19x, no draft model", llama[0], llama[1:]),
             ("7B: vote or one answer", "MMLU-Pro, 500 questions, 2.23x the time", p3["gap_points"], p3["gap_95"]),
             ("Voting 1.5B or 3B", "ARC-Challenge, 1172 questions, 0.71x the time", 100 * a["gap"], [100 * x for x in a["gap_ci95"]]),
             ("Voting 3B or 7B, cut at 5 s", "MMLU-Pro, 300 questions", h3["gap_points"], h3["gap_95"]),
             ("Voting 3B or 7B, 7B asked before 5 s", "MMLU-Pro, same 300 questions", r5["gap_points"], r5["gap_95"]),
             ("Voting 3B or 7B, both asked before 5 s", "MMLU-Pro, same 300 questions", both["gap_points"], both["gap_95"])]
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    for y, (name, note, gap, (lo, hi)) in enumerate(items):
        color = ENGINE if gap > 0 else LLAMA
        ax.plot([lo, hi], [y, y], color=color, linewidth=2)
        ax.plot(gap, y, "o", color=color, markersize=9, markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(f"{gap:+.1f}", (gap, y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=TEXT)
        ax.text(-0.02, y - 0.13, name, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9.5, color=TEXT)
        ax.text(-0.02, y + 0.22, note, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8, color=TEXT2)
    ax.axvline(0, color=TEXT2, linewidth=1)
    ax.set_ylim(len(items) - 0.5, -0.7)
    ax.set_xlim(-18, 18)
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("gap in points, with 95% interval")
    ax.text(0.25, 1.02, "the other side is better", transform=ax.transAxes, ha="center", fontsize=9, color=TEXT2)
    ax.text(0.75, 1.02, "the vote is better", transform=ax.transAxes, ha="center", fontsize=9, color=TEXT2)
    save(fig, "tests.svg")


def fig_vote_cost():
    """Best method by time limit and by the cost of a vote (F58). Color: model; hatching: vote; pale: not told apart from the second best."""
    d = load("vote_cost_map.json")
    hue = {"1.5B": ENGINE, "3B": LLAMA, "7B": THIRD}
    cost = d["vote_cost_against_today"]["Qwen2.5-3B-Instruct"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), sharey=True)
    for ax, task, title, labels in zip(axes, ("arc", "mmlu_pro"), ("ARC-Challenge, unfinished answers lost", "MMLU-Pro, 7B asked for its answer in time"),
                                       ([("1.5B, vote", 1.15, 0.62), ("1.5B,\none answer", 1.0, 1.65), ("3B, one answer", 3.0, 1.35)],
                                        [("7B, one answer", 6.6, 1.5), ("7B, vote", 16.3, 0.62)])):
        m, y = d[task], d["factors"]
        x = m["limits"]
        dx, dy = x[1] - x[0], y[1] - y[0]
        for k, name in enumerate(m["methods"]):
            for clear in (0, 1):
                for row, (best, sure) in enumerate(zip(m["best"], m["clear"])):
                    start = None
                    for col in range(len(x) + 1):  # one bar per run of equal cells
                        here = col < len(x) and best[col] == k and sure[col] == clear
                        if here and start is None:
                            start = col
                        elif not here and start is not None:
                            ax.barh(y[row], (col - start) * dx, left=x[start] - dx / 2, height=dy, antialiased=False, color=hue[name.split(",")[0]], alpha=0.75 if clear else 0.25,
                                    linewidth=0, hatch="////" if "vote" in name else None, edgecolor="white")
                            start = None
        for name, tx, ty in labels:
            ax.text(tx, ty, name, ha="center", va="center", fontsize=9, color=TEXT, bbox={"facecolor": "white", "edgecolor": "none", "pad": 2, "alpha": 0.85})
        ax.axhline(1, color=TEXT, linewidth=1.2)
        for v in (cost["inf"], cost["0.25"]):
            ax.axhline(v, color=TEXT2, linewidth=1, linestyle="--")
        ax.set_xlim(x[0] - dx / 2, x[-1] + dx / 2)
        ax.set_ylim(y[0] - dy / 2, y[-1] + dy / 2)
        ax.set_xlabel("time limit per question (s)")
        ax.set_title(title, fontsize=10, loc="left")
        ax.grid(False)
    for v, text in ((1, "this card"), (cost["inf"], "unlimited arithmetic"), (cost["0.25"], "a quarter of the arithmetic")):
        axes[1].annotate(text, (1, v), xycoords=("axes fraction", "data"), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8.5, color=TEXT2)
    axes[0].set_ylabel("time of a vote (1 = measured)")
    fig.tight_layout(w_pad=2)
    save(fig, "vote_cost.svg")


def fig_compression():
    """Reading speed of compressible memory by kind of data (F49), and gains of unchanged kernels (F53)."""
    data = {r["data"]: r for r in load("compress_probe.json")["rows"]}
    kinds = [("zeros", "zeros"), ("one constant", "one constant"), ("90% zero words", "90% zero words"), ("75% zero words", "75% zero words"),
             ("8-bit integers in 32-bit words", "8-bit integers\nin 32-bit words"), ("real weights, INT8 in bytes", "model weights,\nINT8"), ("random words", "random")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
    for y, (key, _) in enumerate(kinds):
        for k, (way, color, label) in enumerate([("gpu copy", ENGINE, "written by a copy"), ("kernel", LLAMA, "written by a kernel")]):
            v = data[key][way]
            a1.barh(y + (k - 0.5) * 0.36, v, height=0.32, color=color, label=label if y == 0 else None)
            if way == "gpu copy":
                a1.text(v + 40, y - 0.18, f"{v}", va="center", fontsize=8.5, color=TEXT)
    a1.axvline(data["random words"]["normal"], color=TEXT2, linewidth=1, linestyle="--")
    a1.set_yticks(range(len(kinds)), [n for _, n in kinds], color=TEXT)
    a1.invert_yaxis()
    a1.set_xlim(0, 4000)
    a1.set_xlabel("GB/s read (dashed line: normal memory)")
    a1.grid(axis="y", visible=False)
    a1.legend(frameon=False, fontsize=8.5, loc="lower right")
    a1.set_title("Reading speed by kind of data", fontsize=10, loc="left")
    use = load("compress_use.json")["rows"]

    def gain(program, **want):
        return next(r["gain"]["compressible"] for r in use if r["program"] == program and all(r[k] == v for k, v in want.items()))
    cases = [("sorted ids, mean gap 2", gain("scan", mean_gap=2)), ("sorted ids, mean gap 120", gain("scan", mean_gap=120)),
             ("sorted ids, mean gap 1000", gain("scan", mean_gap=1000)), ("sparse matrix, values one", gain("rows", window=1000, values="ones")),
             ("sparse matrix, random values", gain("rows", window=1000, values="random")), ("same matrix, cuSPARSE", gain("library", window=1000, values="random"))]
    for y, (_, v) in enumerate(cases):
        a2.barh(y, v - 1, left=1, height=0.5, color=ENGINE)
        a2.text(v + 0.03, y, f"{v:.2f}x", va="center", fontsize=8.5, color=TEXT)
    a2.set_yticks(range(len(cases)), [n for n, _ in cases], color=TEXT)
    a2.invert_yaxis()
    a2.set_xlim(1, 2.7)
    a2.set_xlabel("speed against normal memory (x)")
    a2.grid(axis="y", visible=False)
    a2.set_title("Gain of unchanged programs", fontsize=10, loc="left")
    fig.tight_layout(w_pad=2)
    save(fig, "compression.svg")


def fig_compression_model():
    """Predicted and measured reading speed of 26 kinds of data that the model had not seen (F57)."""
    rows = sorted(load("compress_predict_test.json")["rows"], key=lambda r: r["measured"])
    fig, ax = plt.subplots(figsize=(8.4, 6.6))
    for y, r in enumerate(rows):
        ax.barh(y, r["measured"] - 1, left=1, height=0.55, color=ENGINE, label="measured" if y == 0 else None)
        ax.plot(r["old_rule"], y, "x", color=TEXT2, markersize=6, label="predicted by the older rule" if y == 0 else None)
        ax.plot(r["predicted"], y, "o", color=LLAMA, markersize=7.5, markeredgecolor="white", label="predicted beforehand" if y == 0 else None)
    ax.set_yticks(range(len(rows)), [r["data"] for r in rows], color=TEXT, fontsize=8.5)
    ax.set_xlim(0.95, 2.9)
    ax.set_xlabel("reading speed against normal memory (x)")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, "compression_model.svg")


def fig_clocks():
    """Time per token of request after request while a new CUDA context is created every 4 s, off and on twice (F51)."""
    phases = [e for e in load("clock_states.json") if e.get("remedy") == "renew" or (e.get("remedy") == "none" and e["when"].endswith("10:59"))]
    fig, ax = plt.subplots(figsize=(8.6, 3.1))
    n = 0
    for e in phases:
        ms = [r["ms"] for r in e["rows"]]
        if e["on"]:
            ax.axvspan(n - 0.5, n + len(ms) - 0.5, color=ENGINE, alpha=0.1, linewidth=0)
        ax.text(n + len(ms) / 2 - 0.5, 20.3, "remedy on" if e["on"] else "off", ha="center", fontsize=9, color=TEXT2)
        ax.plot(range(n, n + len(ms)), ms, "o", color=ENGINE if e["on"] else LLAMA, markersize=6.5, markeredgecolor="white")
        n += len(ms)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(0, 22)
    ax.set_xlabel("request, in order")
    ax.set_ylabel("ms per token")
    ax.grid(axis="x", visible=False)
    save(fig, "clocks.svg")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    figures = (fig_speedup, fig_long_context, fig_breakdown, fig_persistent, fig_roofline, fig_votes, fig_deadline, fig_vote_cost, fig_tests, fig_compression, fig_compression_model, fig_clocks)
    for fig in figures:
        if not sys.argv[1:] or fig.__name__[4:] in sys.argv[1:]:
            fig()
