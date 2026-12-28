"""Speed checks for protocol 3, Qwen2.5-7B Q4_K_M in llama-server.

--part vote: why did the 8-answer steps of F41 run at two speeds? Each run decodes 200
tokens per answer (end of text ignored) and gives ms per step. Compared: one greedy answer;
8 greedy answers; 8 answers at temperature 0.7 sampled on the CPU over the whole vocabulary
(as in F40 and F41); the same after top-k 40; the same sampled on the GPU
(--backend-sampling). Every one is run with the machine as it is and with 6 busy CPU
processes. Order rotates between repeats.

--part draft: one greedy answer with and without the 0.5B as a draft model, on the first 8
questions of the MMLU-Pro pilot, up to 512 tokens each, one server per setting.

--part sampler: does sampling on the GPU follow the right probabilities? The first token of
a prompt with many plausible continuations is drawn 1200 times, 8 at once, and compared with the model's own probabilities at temperature 0.7. Also
checked: how often two of 8 answers start alike, against chance, and the speed.

--part slot: 8 answers from one request that is forced into slot 0, 1 or 7, and from 8
requests. In F41 the vote was slow whenever its request landed outside slot 0.

Usage: python bench/speed_7b.py --part vote|draft|sampler|slot
Writes results/speed_7b_{part}.json.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import statistics
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import arc_test  # noqa: E402
from bench.pilot_vote_7b import GGUF, LL, gpu_mb, mmlu_pro  # noqa: E402
from engine.models import ROOT, model_dir  # noqa: E402

PORT, STEPS, REPS, BUSY = 8795, 200, 4, 6
URL = f"http://127.0.0.1:{PORT}"
DRAFT = ROOT / "models" / "Qwen2.5-0.5B-Instruct-GGUF-local" / "qwen2.5-0.5b-instruct-q8_0.gguf"


@contextmanager
def server(name, *extra):
    with open(ROOT / ".cache" / f"speed_7b_{name}.log", "w") as log:
        proc = subprocess.Popen([str(LL / "llama-server.exe"), "-m", str(GGUF), "-ngl", "99", "-fa", "on", "-fit", "off",
                                 "--cache-ram", "0", "--port", str(PORT), "--no-webui", *extra],
                                stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(240):
                if proc.poll() is not None:
                    sys.exit(f"llama-server exited; see {log.name}")
                try:
                    urllib.request.urlopen(URL + "/health", timeout=2)
                    break
                except OSError:
                    time.sleep(0.5)
            yield
        finally:
            proc.terminate()
            proc.wait()


def post(**body):
    req = urllib.request.Request(URL + "/completion", data=json.dumps({"cache_prompt": False, **body}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        out = json.loads(r.read())
    return out if isinstance(out, list) else [out]


def step_ms(prompt, n, seed, **sampling):
    got = post(prompt=prompt, n_predict=STEPS, n_cmpl=n, seed=seed, ignore_eos=True, top_p=1.0, min_p=0.0, **sampling)
    assert len(got) == n and all(g["timings"]["predicted_n"] == STEPS for g in got)
    return max(g["timings"]["predicted_ms"] for g in got) / STEPS


def spin():
    while True:
        pass


@contextmanager
def busy(n):
    ps = [multiprocessing.Process(target=spin, daemon=True) for _ in range(n)]
    for p in ps:
        p.start()
    try:
        yield
    finally:
        for p in ps:
            p.terminate()
            p.join()


def part_vote(prompt):
    full = {"temperature": 0.7, "top_k": 0}
    servers = {"cpu": ([], {"1 greedy": (1, {"temperature": 0}), "8 greedy": (8, {"temperature": 0}),
                            "8 sampled, CPU": (8, full), "8 sampled, CPU, top-k 40": (8, {"temperature": 0.7, "top_k": 40})}),
               "gpu": (["--backend-sampling"], {"8 sampled, GPU": (8, full)})}
    runs = {}
    for name, (extra, variants) in servers.items():
        with server(f"vote_{name}", "-c", "16384", "-np", "8", *extra):
            for s in range(3):  # cold start, F41
                step_ms(prompt, 8, s, **full)
            keys = list(variants)
            for rep in range(REPS):
                for load in (0, BUSY) if rep % 2 == 0 else (BUSY, 0):
                    with busy(load):
                        time.sleep(0.5)
                        for v in keys[rep % len(keys):] + keys[:rep % len(keys)]:
                            n, sampling = variants[v]
                            ms = step_ms(prompt, n, 100 + rep, **sampling)
                            runs.setdefault(v, {}).setdefault(f"busy_{load}", []).append(round(ms, 2))
    out = {v: {k: {"median_ms_per_step": statistics.median(x), "runs": x} for k, x in d.items()} for v, d in runs.items()}
    for v, d in out.items():
        print(f"{v:28s}", {k: (x["median_ms_per_step"], x["runs"]) for k, x in d.items()})
    return out


def part_draft(prompts):
    out = {}
    base = ["-c", "2048", "-np", "1"]
    for name, k in (("none", 0), ("k=3", 3), ("k=4", 4), ("k=6", 6)):
        extra = ["--spec-type", "draft-simple", "-md", str(DRAFT), "-ngld", "99", "--spec-draft-n-max", str(k)] if k else []
        with server(f"draft_{k}", *base, *extra):
            for _ in range(3):
                post(prompt=prompts[0], n_predict=300, temperature=0)
            rows = []
            for p in prompts:
                t0 = time.perf_counter()
                (g,) = post(prompt=p, n_predict=512, temperature=0)
                t = g["timings"]
                rows.append({"wall_s": round(time.perf_counter() - t0, 3), "tokens": t["predicted_n"], "ms": t["predicted_ms"],
                             "draft_n": t.get("draft_n"), "accepted": t.get("draft_n_accepted"), "text": g["content"]})
            mb = gpu_mb()
        out[name] = {"tok_s": round(1e3 * sum(r["tokens"] for r in rows) / sum(r["ms"] for r in rows), 1),
                     "mean_wall_s": round(statistics.mean(r["wall_s"] for r in rows), 3), "gpu_mb": mb, "rows": rows}
    for name, d in out.items():
        d["same_text_as_none"] = sum(a["text"] == b["text"] for a, b in zip(d["rows"], out["none"]["rows"]))
    for d in out.values():
        for r in d["rows"]:
            del r["text"]
        drafted = sum(r["draft_n"] or 0 for r in d["rows"])
        d["accepted_share"] = round(sum(r["accepted"] or 0 for r in d["rows"]) / drafted, 3) if drafted else None
    for name, d in out.items():
        print(name, {k: v for k, v in d.items() if k != "rows"})
    return out


def eight(prompt, seed, separate, **body):
    """8 answers, from one request (n_cmpl) or from 8 requests sent together."""
    if not separate:
        return post(prompt=prompt, n_cmpl=8, seed=seed, **body)
    with ThreadPoolExecutor(8) as pool:
        return [g for r in pool.map(lambda j: post(prompt=prompt, seed=seed + j, **body), range(8)) for g in r]


def part_sampler(speed_prompt):
    """Per way of sampling: goodness of fit, likeness inside a request, and speed."""
    prompt, reps, out, probs = "A random English word:", 150, {}, {}
    ways = {"cpu": [("CPU, one request", False, 0), ("CPU, one request, top-k 1000", False, 1000)],
            "gpu": [("GPU, one request", False, 0), ("GPU, 8 requests", True, 0)]}
    for name, variants in ways.items():
        with server(f"sampler_{name}", "-c", "16384", "-np", "8", *(["--backend-sampling"] if name == "gpu" else [])):
            if not probs:  # probabilities at temperature 1 from the server, then sharpened to 0.7
                (g,) = post(prompt=prompt, n_predict=1, temperature=0, n_probs=2000)
                w = {t["id"]: math.exp(t["logprob"] / 0.7) for t in g["completion_probabilities"][0]["top_logprobs"]}
                probs = {i: x / sum(w.values()) for i, x in w.items()}
            for label, separate, k in variants:
                body = {"temperature": 0.7, "top_k": k, "top_p": 1.0, "min_p": 0.0, "ignore_eos": True}
                draws, same = Counter(), 0
                for r in range(reps):
                    ids = [g["tokens"][0] for g in eight(prompt, 1000 * (r + 1), separate, n_predict=1, return_tokens=True, **body)]
                    draws.update(ids)
                    same += sum(ids[a] == ids[b] for a in range(8) for b in range(a))
                n = 8 * reps
                big = [i for i, x in probs.items() if n * x >= 5]
                cells = [(draws[i], n * probs[i]) for i in big]
                cells.append((n - sum(o for o, _ in cells), n - sum(e for _, e in cells)))
                chi2, dof = sum((o - e) ** 2 / e for o, e in cells), len(cells) - 1
                z = ((chi2 / dof) ** (1 / 3) - (1 - 2 / (9 * dof))) / math.sqrt(2 / (9 * dof))  # Wilson-Hilferty
                walls = []
                for r in range(7):  # the first 3 warm up
                    t0 = time.perf_counter()
                    got = eight(speed_prompt, 50 + 10 * r, separate, n_predict=STEPS, **body)
                    walls.append(time.perf_counter() - t0)
                out[label] = {"draws": n, "cells": len(cells), "chi2": round(chi2, 1), "p": round(0.5 * math.erfc(z / math.sqrt(2)), 3),
                              "pairs_alike": round(same / (28 * reps), 4),
                              "pairs_alike_expected": round(sum(x * x for x in probs.values()), 4),
                              "distinct_texts_of_8": len({g["content"] for g in got}),
                              "wall_ms_per_step_with_prompt": round(statistics.median(walls[3:]) / STEPS * 1e3, 2)}
                print(label, out[label], flush=True)
    return out


def part_slot(prompt):
    """The slot that receives a request for 8 answers is forced (id_slot)."""
    out = {}
    body = {"temperature": 0.7, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "ignore_eos": True, "n_predict": STEPS}

    def run(slot, seed):
        got = eight(prompt, seed, slot is None, **body, **({} if slot is None else {"id_slot": slot}))
        return round(max(g["timings"]["predicted_ms"] for g in got) / STEPS, 2)
    for name, extra in (("CPU sampling", []), ("GPU sampling", ["--backend-sampling"])):
        with server(f"slot_{name[:3]}", "-c", "16384", "-np", "8", *extra):
            for s in range(3):
                run(0, s)
            runs = {}
            for rep in range(3):
                for slot in (0, 1, 7, None)[:: 1 if rep % 2 else -1]:
                    runs.setdefault("8 requests" if slot is None else f"one request in slot {slot}", []).append(run(slot, 100 * (rep + 1)))
        out[name] = {k: {"median_ms_per_step": statistics.median(v), "runs": v} for k, v in runs.items()}
        print(name, out[name], flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("vote", "draft", "sampler", "slot"), required=True)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(model_dir("Qwen2.5-3B-Instruct"))  # same template and vocabulary
    prompts = [tok.apply_chat_template([{"role": "user", "content": q + arc_test.SUFFIX}], add_generation_prompt=True,
                                       tokenize=False) for q, _ in mmlu_pro()[:8]]
    out = {"vote": lambda: part_vote(prompts[2]), "draft": lambda: part_draft(prompts), "sampler": lambda: part_sampler(prompts[2]),
           "slot": lambda: part_slot(prompts[2])}[args.part]()
    (ROOT / "results" / f"speed_7b_{args.part}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
