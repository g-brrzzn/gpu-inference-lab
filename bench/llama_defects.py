"""Two defects of llama-server seen in F42, as a check that needs only Python, a llama-server and a GGUF model.

  tokens  with --backend-sampling the answers of one request (n_cmpl: 8) should start with independent tokens.
          Counted: how often two of the 8 answers share the first token, against 8 separate requests.
  slots   one request for 8 answers should run at the same speed whichever slot receives it (id_slot).
          Run again with --kv-unified, where the order of the sequences in a batch does not matter.

Usage: python bench/llama_defects.py --server path/to/llama-server --model path/to/model.gguf [--out file.json]
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PORT, N = 8797, 8
SAMPLING = {"temperature": 0.7, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "ignore_eos": True, "cache_prompt": False, "return_tokens": True}


def post(**body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", json.dumps({**SAMPLING, **body}).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    return d if isinstance(d, list) else [d]


def eight(separate, seed, **body):
    """8 answers, from 8 requests sent together or from one request."""
    if separate:
        with ThreadPoolExecutor(N) as pool:
            return [g for r in pool.map(lambda j: post(seed=seed + j, **body), range(N)) for g in r]
    return post(n_cmpl=N, seed=seed, **body)


def tokens(rounds=40):
    out = {}
    for name, separate in (("one request", False), ("8 requests", True)):
        alike = 0
        for r in range(rounds):
            first = [g["tokens"][0] for g in eight(separate, 1000 * (r + 1), prompt="A random English word:", n_predict=1)]
            alike += sum(first[a] == first[b] for a in range(N) for b in range(a))
        out[name] = round(alike / (rounds * N * (N - 1) / 2), 3)
    return out


def slots(steps=150):
    prompt, runs = "Explain in detail how a refrigerator works, step by step.", {}

    def ms(slot, seed):
        where = {} if slot is None else {"id_slot": slot}
        return round(max(g["timings"]["predicted_ms"] for g in eight(slot is None, seed, prompt=prompt, n_predict=steps, **where)) / steps, 1)
    for s in range(2):  # warm up
        ms(0, s)
    for rep in range(3):
        for slot in (0, 1, 7, None)[:: 1 if rep % 2 else -1]:
            runs.setdefault("8 requests" if slot is None else f"one request, slot {slot}", []).append(ms(slot, 100 * (rep + 1)))
    return {k: {"median_ms_per_step": statistics.median(v), "runs": v} for k, v in runs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out")
    args = ap.parse_args()
    args.server = str(Path(args.server).resolve())
    version = subprocess.run([args.server, "--version"], capture_output=True, text=True)
    out = {"version": next(x for x in (version.stderr + version.stdout).splitlines() if x.startswith("version"))}
    print(out["version"], flush=True)
    ways = (("sampling on the CPU", []), ("--backend-sampling", ["--backend-sampling"]), ("--kv-unified", ["--kv-unified"]))
    for name, extra in ways:
        cmd = [args.server, "-m", args.model, "-ngl", "99", "-c", "16384", "-np", str(N), "--port", str(PORT), *extra]
        p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(600):
                if p.poll() is not None:
                    sys.exit("the server ended")
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
                    break
                except OSError:
                    time.sleep(0.5)
            out[name] = {"pairs_with_same_first_token": tokens(), "slots": slots()}
        finally:
            p.terminate()
            p.wait()
        print(name, json.dumps(out[name], indent=1), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
