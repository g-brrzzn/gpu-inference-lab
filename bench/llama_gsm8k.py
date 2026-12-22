"""One greedy answer per GSM8K problem from a GGUF model in llama.cpp, to set against the
engine's votes on the same problems (results/early_vote_*_draft1.json).

Same prompt text, 512-token cap and answer extraction as bench/early_vote.py. A
long-lived llama-server slows down on this machine (F28), so three times are kept: the
wall time of each request as served; `bench_s`, generated tokens / llama-bench decode
speed + the server's own prompt time; and `fastest_s`, a floor for llama.cpp: generated
tokens at the fastest decode speed any request reached, with no prompt time.

Usage: python bench/llama_gsm8k.py --gguf PATH --name qwen2.5-7b_q4_k_m [--first 300] [--problems 100]
Writes results/llama_gsm8k_{name}.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.parallel_votes import DATA, MAX_NEW, SUFFIX, extract  # noqa: E402
from engine.models import ROOT, model_dir  # noqa: E402

LL = ROOT / "third_party" / "llama.cpp-b13554"
PORT = 8793


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--first", type=int, default=300)
    ap.add_argument("--problems", type=int, default=100)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(model_dir("Qwen2.5-3B-Instruct"))  # same template and vocabulary
    b = subprocess.run([str(LL / "llama-bench.exe"), "-m", args.gguf, "-ngl", "99", "-fa", "1", "-p", "0", "-n", "300",
                        "-r", "3", "-o", "json"], capture_output=True, text=True, check=True)
    bench = json.loads(b.stdout)[0]["avg_ts"]
    print(f"llama-bench tg300: {bench:.1f} tok/s", flush=True)
    log = open(ROOT / ".cache" / f"llama_gsm8k_{args.name}.log", "w")
    proc = subprocess.Popen([str(LL / "llama-server.exe"), "-m", args.gguf, "-ngl", "99", "-fa", "on", "-c", "1024",
                             "-np", "1", "--port", str(PORT), "--no-webui"], stdout=log, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{PORT}"
    rows = []
    try:
        for _ in range(240):
            if proc.poll() is not None:
                sys.exit("llama-server exited; see .cache/llama_gsm8k_*.log")
            try:
                urllib.request.urlopen(url + "/health", timeout=2)
                break
            except OSError:
                time.sleep(0.5)
        df = pd.read_parquet(DATA).iloc[args.first:args.first + args.problems]
        for i, r in df.iterrows():
            prompt = tok.apply_chat_template([{"role": "user", "content": r["question"] + SUFFIX}],
                                             add_generation_prompt=True, tokenize=False)
            body = json.dumps({"prompt": prompt, "temperature": 0, "n_predict": MAX_NEW, "cache_prompt": False})
            req = urllib.request.Request(url + "/completion", data=body.encode(),
                                         headers={"Content-Type": "application/json"})
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=120) as resp:
                a = json.loads(resp.read())
            wall, t = time.perf_counter() - t0, a["timings"]
            rows.append({"i": int(i), "gold": float(r["answer"].split("####")[-1].strip().replace(",", "")),
                         "answer": extract(a["content"]), "tokens": t["predicted_n"],
                         "server_tok_s": round(t["predicted_per_second"], 1), "wall_s": round(wall, 3),
                         "bench_s": round(t["prompt_ms"] / 1e3 + t["predicted_n"] / bench, 3)})
    finally:
        proc.terminate()
        proc.wait()
    n = len(rows)
    acc = sum(x["answer"] == x["gold"] for x in rows) / n
    top = max(x["server_tok_s"] for x in rows)
    for x in rows:
        x["fastest_s"] = round(x["tokens"] / top, 3)
    out = {"name": args.name, "first": args.first, "problems": n, "llama_bench_tok_s": round(bench, 1),
           "accuracy": round(acc, 4), "std_err": round((acc * (1 - acc) / n) ** 0.5, 4),
           **{f"mean_{k}": round(sum(x[k] for x in rows) / n, 3) for k in ("tokens", "wall_s", "bench_s", "fastest_s")},
           "max_server_tok_s": top,
           "rows": rows}
    (ROOT / "results" / f"llama_gsm8k_{args.name}.json").write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k != "rows"})
    by_i = {x["i"]: x for x in rows}
    for m in ("1.5b", "3b"):
        d = json.loads((ROOT / "results" / f"early_vote_qwen2.5-{m}_draft1.json").read_text())
        same = [x for x in d["rows"] if x["i"] in by_i]
        for k in ("greedy", "early", "full"):
            only_v = sum(x[k] == x["gold"] != by_i[x["i"]]["answer"] for x in same)
            only_l = sum(by_i[x["i"]]["answer"] == x["gold"] != x[k] for x in same)
            print(f"{m} {k:6s} n={len(same)} acc {sum(x[k] == x['gold'] for x in same) / len(same):.3f} "
                  f"{sum(x['s_' + k] for x in same) / len(same):.2f} s; only it right {only_v}, only {args.name} {only_l}")


if __name__ == "__main__":
    main()
