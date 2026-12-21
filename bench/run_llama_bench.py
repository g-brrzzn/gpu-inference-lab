"""Baseline: llama.cpp (llama-bench) on every GGUF in models/, compared with the roofline.

Runs llama-bench with all layers on the GPU, prompt processing (pp) and token
generation (tg) tests, flash attention off and on. Writes the raw llama-bench JSON
and a summary with % of roofline to results/llama_bench.json.

Usage: python bench/run_llama_bench.py [--reps 5] [--n-gen 128] [--n-prompt 512]
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from roofline import achievable_gbps, gguf_token_bytes, roofline_tps

ROOT = Path(__file__).resolve().parents[1]
LLAMA_DIR = next((ROOT / "third_party").glob("llama.cpp-b*"))  # binaries; llama.cpp-src-* holds the source
LLAMA_BENCH = LLAMA_DIR / "llama-bench.exe"


def run(model: Path, args: argparse.Namespace) -> list[dict]:
    cmd = [
        str(LLAMA_BENCH),
        "-m", str(model),
        "-ngl", "99",
        "-p", str(args.n_prompt),
        "-n", str(args.n_gen),
        "-r", str(args.reps),
        "-fa", "0,1",
        "-o", "json",
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--n-gen", type=int, default=128)
    parser.add_argument("--n-prompt", type=int, default=512)
    args = parser.parse_args()

    gbps = achievable_gbps()
    summary, raw = [], {}
    print(f"llama.cpp: {LLAMA_DIR.name}   bandwidth: {gbps} GB/s")
    print(f"{'model':<36} {'fa':>2} {'test':>6} {'tok/s':>8} {'roofline':>9} {'%':>6}")
    for model in sorted((ROOT / "models").rglob("*.gguf")):
        rows = run(model, args)
        raw[model.name] = rows
        tb = gguf_token_bytes(model)
        # tg test: context grows 0..n_gen, mean context is n_gen / 2
        roof = roofline_tps(tb.at_context(args.n_gen // 2), gbps)
        for r in rows:
            is_tg = r["n_gen"] > 0
            test = f"tg{r['n_gen']}" if is_tg else f"pp{r['n_prompt']}"
            tps = r["avg_ts"]
            pct = 100 * tps / roof if is_tg else None
            fa = int(r.get("flash_attn", 0))
            summary.append({
                "model": model.name, "flash_attn": fa, "test": test,
                "tok_s": round(tps, 1), "tok_s_stddev": round(r["stddev_ts"], 1),
                "roofline_tok_s": round(roof) if is_tg else None,
                "pct_of_roofline": round(pct, 1) if pct else None,
            })
            print(f"{model.name:<36} {fa:>2} {test:>6} {tps:8.1f} "
                  f"{(f'{roof:.0f}' if is_tg else '-'):>9} {(f'{pct:.1f}' if pct else '-'):>6}")

    out = ROOT / "results" / "llama_bench.json"
    out.write_text(json.dumps({"bandwidth_gbps": gbps, "build": LLAMA_DIR.name,
                               "summary": summary, "raw": raw}, indent=2) + "\n",
                   encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
