"""ARC-Challenge runs for docs/PROTOCOL2.md.

  arm A  Qwen2.5-1.5B INT8, stopped vote of 8 parallel answers
  arm B  Qwen2.5-3B INT8, one greedy answer, 0.5B draft model
  arm C  Qwen2.5-1.5B INT8, one greedy answer, 0.5B draft model

One arm per process (both do not fit in 8 GB with room to spare). Results are saved every
25 questions and a rerun continues where the last one ended. On the test split the script
prints counts and times but never accuracy: that is read once, by arc_judge.py.

  python bench/arc_test.py --arm A --split validation --problems 150 --full
  python bench/arc_test.py --arm B --tune
  python bench/arc_test.py --arm B --split test --minutes 18

--full lets all 8 answers finish, to choose the stopping rule offline. The settings used
on the test split come from results/arc_settings.json.
Writes results/arc_{split}_{arm}.json.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.confirm_vote import N, Runner  # noqa: E402
from engine.models import ROOT  # noqa: E402

MODELS = {"A": "Qwen2.5-1.5B-Instruct", "B": "Qwen2.5-3B-Instruct", "C": "Qwen2.5-1.5B-Instruct"}
SUFFIX = "\nPlease reason step by step, and put the letter of your final answer within \\boxed{}."
SETTINGS = ROOT / "results" / "arc_settings.json"


def extract_letter(text: str) -> str | None:
    """The option letter in the last \\boxed{...}; without a box, the last 'answer is X'."""
    boxed = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", text)
    if boxed:
        m = re.search(r"(?<![A-Za-z])([A-E])(?![A-Za-z])", re.sub(r"\\[a-z]+", " ", boxed[-1]))
        return m.group(1) if m else None
    m = re.findall(r"answer is:?\s*\**\s*\(?([A-E])(?![A-Za-z])", text)
    return m[-1] if m else None


def questions(split: str) -> list[tuple[str, str]]:
    """(question with options lettered A, B, ...; gold letter) in dataset order."""
    df = pd.read_parquet(ROOT / ".cache" / "data" / "arc" / "ARC-Challenge" / f"{split}-00000-of-00001.parquet")
    out = []
    for q, c, key in zip(df["question"], df["choices"], df["answerKey"]):
        labels = list(c["label"])
        opts = "\n".join(f"{'ABCDE'[j]}. {t}" for j, t in enumerate(c["text"]))
        out.append((f"{q}\n{opts}", "ABCDE"[labels.index(key)]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("A", "B", "C"), required=True)
    ap.add_argument("--split", choices=("validation", "test"), default="validation")
    ap.add_argument("--problems", type=int, default=10**6)
    ap.add_argument("--minutes", type=float, default=18.0)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--tune", action="store_true")
    args = ap.parse_args()
    data = questions(args.split)
    run = Runner(MODELS[args.arm], SUFFIX, extract_letter, vote_arm=args.arm == "A")
    settings = json.loads(SETTINGS.read_text()) if SETTINGS.exists() else {}

    if args.tune:  # k of arms B and C on the first 15 validation questions
        prompts = [run.encode(q) for q, _ in questions("validation")[:15]]
        ks = (3, 4, 6, 8)
        for _ in range(3):
            for k in ks:
                run.single(prompts[0], k)
        secs = {k: round(sum(run.single(p, k)["s"] for p in prompts) / len(prompts), 4) for k in ks}
        settings[f"k_{args.arm}"], settings[f"k_{args.arm}_mean_s"] = min(secs, key=secs.get), secs
        SETTINGS.write_text(json.dumps(settings, indent=1))
        print(settings)
        return

    if args.arm == "A":
        agree = N + 1 if args.full else settings["agree_A"]

        def answer(p):
            return run.vote(p, agree)
    else:
        def answer(p):
            return run.single(p, settings[f"k_{args.arm}"])

    f = ROOT / "results" / f"arc_{args.split}_{args.arm}.json"
    out = json.loads(f.read_text()) if f.exists() else {"arm": args.arm, "model": MODELS[args.arm], "rows": []}
    out["settings"] = {"agree": agree} if args.arm == "A" else {"k": settings[f"k_{args.arm}"]}
    rows = out["rows"]
    torch.manual_seed(5 + len(rows))
    for _ in range(4):  # graph capture and clock ramp-up
        answer(run.encode(data[0][0] if args.split == "validation" else questions("validation")[0][0]))
    t0 = time.perf_counter()
    for i in range(len(rows), min(args.problems, len(data))):
        if time.perf_counter() - t0 > args.minutes * 60:
            break
        q, gold = data[i]
        r = answer(run.encode(q))
        rows.append({"i": i, "gold": gold, **{x: round(y, 4) if isinstance(y, float) else y for x, y in r.items()}})
        if len(rows) % 25 == 0:
            f.write_text(json.dumps(out))
    f.write_text(json.dumps(out))
    line = f"arm {args.arm} {args.split}: {len(rows)}/{len(data)} done, mean {sum(x['s'] for x in rows) / len(rows):.3f} s"
    if args.split == "validation":
        line += f", accuracy {sum(x['answer'] == x['gold'] for x in rows) / len(rows):.3f}"
        line += f", no letter found {sum(x['answer'] is None for x in rows)}"
    print(line)


if __name__ == "__main__":
    main()
