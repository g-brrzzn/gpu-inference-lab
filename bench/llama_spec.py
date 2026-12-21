"""llama.cpp speculative decoding baseline on the bench/spec_sim.py prompts.

Starts llama-server (flash attention, all layers on GPU) once per configuration and sends
each prompt to /v1/chat/completions, greedy (temperature 0), max 256 tokens. Decode speed
is the server's own timing (`timings.predicted_per_second`) and the draft acceptance its
`draft_n` / `draft_n_accepted` counts, where reported.

Usage: python bench/llama_spec.py [--quant q8_0]
Writes results/llama_spec_qwen2.5-1.5b.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.spec_sim import PROMPTS  # noqa: E402
from engine.models import ROOT  # noqa: E402

LL = ROOT / "third_party" / "llama.cpp-b13554" / "llama-server.exe"
PORT = 8791


def gguf(model: str, quant: str) -> Path:
    return ROOT / "models" / f"{model}-GGUF-local" / f"{model.lower()}-{quant}.gguf"


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def run_one(extra: list[str], label: str, quant: str, text: str) -> dict:
    """Fresh llama-server per prompt: in one long-lived server, decode speed fell from
    ~215 to ~120 tok/s after a few requests on this machine while the GPU itself held
    its clocks (a 40 s engine run at a steady rate), so each prompt gets a new process."""
    cmd = [str(LL), "-m", str(gguf("Qwen2.5-1.5B-Instruct", quant)), "-ngl", "99", "-fa", "on", "-c", "4096",
           "--port", str(PORT), "-np", "1", "--no-webui"] + extra
    log = open(ROOT / ".cache" / f"llama_spec_{label}.log", "a")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(240):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
                break
            except Exception:
                time.sleep(0.5)
        # warm-up (clock ramp-up, F17)
        post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Count from 1 to 300, comma separated."}],
                                      "temperature": 0, "max_tokens": 300})
        r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": text}],
                                          "temperature": 0, "max_tokens": 256})
        t = r.get("timings", {})
        return {"tokens": t.get("predicted_n"), "tok_s": round(t.get("predicted_per_second", 0), 1),
                "draft_n": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted")}
    finally:
        proc.terminate()
        proc.wait()
        time.sleep(1)


def run(extra: list[str], label: str, quant: str) -> dict:
    (ROOT / ".cache" / f"llama_spec_{label}.log").write_text("")
    res = {}
    for name, text in PROMPTS.items():
        res[name] = run_one(extra, label, quant, text)
        print(f"  {label:18s} {name:13s} {res[name]}", flush=True)
    tok = sum(v["tokens"] for v in res.values())
    sec = sum(v["tokens"] / v["tok_s"] for v in res.values())
    return {"cmd_extra": extra, "prompts": res, "tok_s_all": round(tok / sec, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant", default="q8_0")
    args = ap.parse_args()
    draft = str(gguf("Qwen2.5-0.5B-Instruct", args.quant))
    configs = {
        "none": [],
        "draft_n4": ["--spec-type", "draft-simple", "-md", draft, "-ngld", "99", "--spec-draft-n-max", "4"],
        "draft_n8": ["--spec-type", "draft-simple", "-md", draft, "-ngld", "99", "--spec-draft-n-max", "8"],
        "ngram_simple": ["--spec-type", "ngram-simple"],
    }
    out = {"target": "Qwen2.5-1.5B-Instruct", "draft": "Qwen2.5-0.5B-Instruct", "quant": args.quant,
           "llama_cpp": "b13554", "configs": {}}
    for label, extra in configs.items():
        out["configs"][label] = run(extra, label, args.quant)
        print(f"{label}: {out['configs'][label]['tok_s_all']} tok/s", flush=True)
    p = ROOT / "results" / "llama_spec_qwen2.5-1.5b.json"
    p.write_text(json.dumps(out, indent=2))
    print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
