"""Decode speed at long context: engine (Triton) vs llama.cpp, back to back.

Earlier comparisons decode 128 tokens after a short prompt (context < 200). Attention
reads the whole KV cache every token, so its share grows with the context; this checks
whether the engine's lead survives. For each depth D the KV cache is filled with D
tokens of WikiText-2 (engine: chunked prefill; llama.cpp: `llama-bench -d D`), then
128 tokens are decoded and timed. Engine and llama.cpp alternate per depth and weight
format (GPU clocks drift between runs, F13).

Every engine measurement runs in its own process (`--one D,weights`): engines created
one after another in one process did not release their memory, and on Windows the
driver then silently spills GPU allocations to system RAM (sysmem fallback), which
made decode up to 10x slower without an error. Each run reports its peak reservation
and is flagged `spilled` if that exceeds the memory free when it started.

Writes results/long_context[_<model>].json.
Usage: python bench/long_context.py [--model Qwen2.5-1.5B-Instruct] [--depths 512,4096,16384,32768]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.models import DEFAULT_MODEL, model_dir, result_suffix  # noqa: E402
from engine.qwen2 import Qwen2Engine  # noqa: E402

N_GEN = 128
PAIRS = {"fp16": "f16", "int8": "q8_0"}  # engine weights -> llama.cpp GGUF


@torch.inference_mode()
def engine_tok_s(eng: Qwen2Engine, ids: torch.Tensor, reps: int) -> float:
    D = ids.shape[0]
    for i in range(0, D, 512):  # chunked prefill keeps the [T, max_ctx] mask small
        logits = eng.forward(ids[i:i + 512], torch.tensor([i], device="cuda"))
    tok0 = logits.argmax().view(1)
    eng.pos.fill_(D)
    eng.tok.copy_(tok0)
    if eng.graph is None:
        eng.capture()

    def run():
        eng.pos.fill_(D)  # decode the same 128 positions after the filled cache
        eng.tok.copy_(tok0)
        for _ in range(N_GEN):
            eng.graph.replay()

    t = time.perf_counter()
    while time.perf_counter() - t < 1.5:  # clock ramp-up (F17)
        run()
        torch.cuda.synchronize()
    runs = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        run()
        torch.cuda.synchronize()
        runs.append(N_GEN / (time.perf_counter() - t0))
    return sorted(runs)[len(runs) // 2]


def engine_one(model: str, D: int, weights: str, reps: int) -> dict:
    from transformers import AutoTokenizer
    mdir = model_dir(model)
    tok = AutoTokenizer.from_pretrained(mdir)
    text = (ROOT / ".cache" / "data" / "wiki.test.raw").read_text(encoding="utf-8")
    ids = tok(text[:600_000], return_tensors="pt").input_ids[0][:D].cuda()
    max_ctx = -(-(D + N_GEN) // 64) * 64
    free0, total = torch.cuda.mem_get_info()  # other apps (desktop) also use the card
    eng = Qwen2Engine(mdir, max_ctx=max_ctx, backend="triton", weights=weights)
    tps = engine_tok_s(eng, ids, reps)
    peak = torch.cuda.max_memory_reserved()
    return {"tok_s": round(tps, 1), "peak_alloc_gb": round(peak / 2**30, 2),
            "free_at_start_gb": round(free0 / 2**30, 2), "spilled": peak > 0.97 * free0}


def llama_tok_s(gguf: Path, depth: int) -> float:
    llama = next(p for p in (ROOT / "third_party").glob("llama.cpp-b*") if "src" not in p.name)
    out = subprocess.run([str(llama / "llama-bench.exe"), "-m", str(gguf), "-ngl", "99", "-fa", "1",
                          "-p", "0", "-n", str(N_GEN), "-d", str(depth), "-r", "5", "-o", "json"],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)[0]["avg_ts"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--depths", default="512,4096,16384,32768")
    ap.add_argument("--weights", default="fp16,int8")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--one", help="internal: 'D,weights', one engine run, prints JSON")
    args = ap.parse_args()
    if args.one:
        D, w = args.one.split(",")
        print("RESULT " + json.dumps(engine_one(args.model, int(D), w, args.reps)))
        return
    depths = [int(d) for d in args.depths.split(",")]
    gguf_dir = ROOT / "models" / f"{args.model}-GGUF-local"

    rows = []
    for D in depths:
        for w in args.weights.split(","):
            r = subprocess.run([sys.executable, __file__, "--model", args.model, "--reps", str(args.reps),
                                "--one", f"{D},{w}"], capture_output=True, text=True)
            line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
            if not line:
                print(f"D={D} {w}: engine run failed\n{r.stderr[-800:]}", flush=True)
                continue
            er = json.loads(line[0][7:])
            e = er["tok_s"]
            q = PAIRS[w]
            l = llama_tok_s(gguf_dir / f"{args.model.lower()}-{q}.gguf", D)
            rows.append({"depth": D, "engine_weights": w, "engine_tok_s": round(e, 1),
                         "llama_cpp": q, "llama_tok_s": round(l, 1), "ratio": round(e / l, 3),
                         "engine_peak_alloc_gb": er["peak_alloc_gb"], "engine_spilled": er["spilled"]})
            print(f"D={D:>6}  engine {w:<5} {e:7.1f}  llama.cpp {q:<5} {l:7.1f}  ratio {e / l:.2f}"
                  f"  (engine peak {er['peak_alloc_gb']} GB{', SPILLED' if er['spilled'] else ''})", flush=True)
    out = ROOT / "results" / f"long_context{result_suffix(args.model)}.json"
    out.write_text(json.dumps({"model": args.model, "n_gen": N_GEN, "rows": rows}, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
