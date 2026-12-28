"""Pilots for hypothesis H2 of docs/RESEARCH_PLAN.md: does a vote of 8
from a 4-bit 7B fit in 8 GB, what does it cost, and is there room for it to gain?

llama-server, 8 slots, flash attention. Per question: one greedy answer, then 8 answers at
temperature 0.7 from one request (n_cmpl, so the prompt is shared). Tokens are streamed; the
arrival time of the end of each answer is kept, so the stopped vote (first 3 that agree)
costs the time at which its third answer arrived, with the other answers still running.

Tasks: arc and gsm8k use questions already used. mmlu_pro (TIGER-Lab/MMLU-Pro, test, in
.cache/data/mmlu_pro) is put in a fixed random order; the pilot takes the first 100, and the
rest stay unused. Its answers may run to 1024 tokens, the others' to 512.

GPU memory of the whole card is sampled during the run. With --stats the rows already
stored are summarised without using the GPU.

Usage: python bench/pilot_vote_7b.py --task arc|gsm8k|mmlu_pro [--first 0] [--problems 100] [--minutes 9]
Writes results/pilot_vote_7b_{task}.json; a rerun continues where the last one ended.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import threading
import time
import urllib.request
from collections import Counter
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import arc_test, parallel_votes  # noqa: E402
from engine.models import ROOT, model_dir  # noqa: E402

LL = ROOT / "third_party" / "llama.cpp-b13554"
GGUF = ROOT / "models" / "Qwen2.5-7B-Instruct-GGUF" / "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
PORT, N, AGREE = 8794, 8, 3
CAP = {"arc": 512, "gsm8k": 512, "mmlu_pro": 1024}  # tokens per answer; a slot holds twice that
URL = f"http://127.0.0.1:{PORT}"


def extract_option(text):
    """arc_test.extract_letter for options A to J."""
    boxed = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", text)
    if boxed:
        m = re.search(r"(?<![A-Za-z])([A-J])(?![A-Za-z])", re.sub(r"\\[a-z]+", " ", boxed[-1]))
        return m.group(1) if m else None
    m = re.findall(r"answer is:?\s*\**\s*\(?([A-J])(?![A-Za-z])", text)
    return m[-1] if m else None


def mmlu_pro():
    """All questions in a fixed random order, without the few whose text is over 3000 characters."""
    df = pd.read_parquet(ROOT / ".cache" / "data" / "mmlu_pro" / "data" / "test-00000-of-00001.parquet")
    df = df.sample(frac=1, random_state=27)
    text = [q + "\n" + "\n".join(f"{'ABCDEFGHIJ'[j]}. {t}" for j, t in enumerate(o))
            for q, o in zip(df["question"], df["options"])]
    return [(t, a) for t, a in zip(text, df["answer"]) if len(t) <= 3000]


def load_task(task):
    """(questions with gold answers, prompt suffix, answer extraction)."""
    if task == "arc":
        return arc_test.questions("test"), arc_test.SUFFIX, arc_test.extract_letter
    if task == "mmlu_pro":
        return mmlu_pro(), arc_test.SUFFIX, extract_option
    df = pd.read_parquet(parallel_votes.DATA)
    gold = [float(a.split("####")[-1].strip().replace(",", "")) for a in df["answer"]]
    return list(zip(df["question"], gold)), parallel_votes.SUFFIX, parallel_votes.extract


def gpu_mb():
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    return int(r.stdout.split()[0])


def complete(prompt, n, temperature, seed, cap):
    """n answers: [text, tokens, seconds until its end], in order of arrival, and prompt ms."""
    body = {"prompt": prompt, "n_predict": cap, "temperature": temperature, "top_k": 0, "top_p": 1.0, "min_p": 0.0,
            "seed": seed, "cache_prompt": False, "stream": True, "n_cmpl": n}
    req = urllib.request.Request(URL + "/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    text, done, prompt_ms = Counter(), [], 0.0
    parts = {}
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        for line in resp:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            d = json.loads(line[6:])
            j = d.get("index", 0)
            parts.setdefault(j, []).append(d.get("content", ""))
            if d.get("stop"):
                done.append(["".join(parts[j]), d["timings"]["predicted_n"], time.perf_counter() - t0])
                prompt_ms = max(prompt_ms, d["timings"]["prompt_ms"])
    assert len(done) == n, f"{len(done)} answers instead of {n}"
    return done, prompt_ms


def majority(answers):
    counts = Counter(a for a in answers if a is not None)
    return counts.most_common(1)[0][0] if counts else None


def stats(rows, cap):
    n = len(rows)
    out = {"questions": n}
    for k in ("single", "early", "full"):
        out[k] = {"accuracy": round(sum(r[k] == r["gold"] for r in rows) / n, 4),
                  "mean_s": round(sum(r[f"s_{k}"] for r in rows) / n, 3)}
    out["early_right_single_wrong"] = sum(r["early"] == r["gold"] != r["single"] for r in rows)
    out["single_right_early_wrong"] = sum(r["single"] == r["gold"] != r["early"] for r in rows)
    out["some_answer_right"] = round(sum(r["gold"] in r["answers"] for r in rows) / n, 4)
    out["time_ratio_early"] = round(out["early"]["mean_s"] / out["single"]["mean_s"], 3)
    out["single_tok_s"] = round(sum(r["tokens_single"] for r in rows) / sum(r["s_single"] for r in rows), 1)
    out["vote_tok_s_all_answers"] = round(sum(sum(r["tokens"]) for r in rows) / sum(r["s_full"] for r in rows), 1)
    out["answers_cut_at_cap"] = sum(t >= cap for r in rows for t in r["tokens"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=tuple(CAP), required=True)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--problems", type=int, default=100)
    ap.add_argument("--minutes", type=float, default=9.0)
    ap.add_argument("--stats", action="store_true")
    args = ap.parse_args()
    cap = CAP[args.task]
    f = ROOT / "results" / f"pilot_vote_7b_{args.task}.json"
    out = json.loads(f.read_text()) if f.exists() else {"model": GGUF.name, "n": N, "agree": AGREE, "rows": []}
    rows = out["rows"]
    if args.stats:
        print(json.dumps(stats(rows, cap), indent=1))
        return
    data, suffix, extract = load_task(args.task)
    tok = AutoTokenizer.from_pretrained(model_dir("Qwen2.5-3B-Instruct"))  # same template and vocabulary
    before = gpu_mb()
    log = open(ROOT / ".cache" / f"pilot_vote_7b_{args.task}.log", "w")
    proc = subprocess.Popen([str(LL / "llama-server.exe"), "-m", str(GGUF), "-ngl", "99", "-fa", "on", "-fit", "off",
                             "-c", str(N * 2 * cap), "-np", str(N), "--cache-ram", "0", "--port", str(PORT), "--no-webui"],
                            stdout=log, stderr=subprocess.STDOUT)
    peak, stop = [before], threading.Event()

    def sample():
        while not stop.wait(2.0):
            peak[0] = max(peak[0], gpu_mb())
    threading.Thread(target=sample, daemon=True).start()
    try:
        for _ in range(240):
            if proc.poll() is not None:
                sys.exit(f"llama-server exited; see {log.name}")
            try:
                urllib.request.urlopen(URL + "/health", timeout=2)
                break
            except OSError:
                time.sleep(0.5)

        def encode(q):
            return tok.apply_chat_template([{"role": "user", "content": q + suffix}], add_generation_prompt=True,
                                           tokenize=False)
        for _ in range(2):  # clock ramp-up
            complete(encode(data[args.first][0]), 1, 0.0, 0, cap)
        complete(encode(data[args.first][0]), N, 0.7, 0, cap)
        have, t0 = {r["i"] for r in rows}, time.perf_counter()
        for i in range(args.first, args.first + args.problems):
            if i in have:
                continue
            if time.perf_counter() - t0 > args.minutes * 60:
                break
            q, gold = data[i]
            (one,), p1 = complete(encode(q), 1, 0.0, 0, cap)
            many, p8 = complete(encode(q), N, 0.7, 1000 + i, cap)
            answers = [extract(x[0]) for x in many]
            counts, fired = Counter(), None
            for a, x in zip(answers, many):
                counts[a] += a is not None
                if a is not None and counts[a] == AGREE:
                    fired = (a, x[2])
                    break
            full = majority(answers)
            early, s_early = fired or (full, many[-1][2])
            rows.append({"i": i, "gold": gold, "single": extract(one[0]), "early": early, "full": full,
                         "answers": answers, "fired": fired is not None, "s_single": round(one[2], 3),
                         "s_early": round(s_early, 3), "s_full": round(many[-1][2], 3),
                         "ends_s": [round(x[2], 3) for x in many], "tokens_single": one[1],
                         "tokens": [x[1] for x in many], "prompt_ms": [round(p1, 1), round(p8, 1)]})
            if len(rows) % 10 == 0:
                f.write_text(json.dumps(out))
    finally:
        stop.set()
        proc.terminate()
        proc.wait()
    out["gpu_mb_before"], out["gpu_mb_peak"] = before, max(peak[0], out.get("gpu_mb_peak", 0))
    out["summary"] = stats(rows, cap)
    f.write_text(json.dumps(out))
    print({"gpu_mb_before": before, "gpu_mb_peak": peak[0]}, json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
