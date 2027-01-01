"""Confirmatory test of docs/PROTOCOL.md: one speculative greedy answer (S) against a
stopped vote of 8 parallel answers (V), same engine and weights.

  --tune   pick k for S on problems 0-14; writes results/confirm_k{suffix}.json
  default  run S and V on --first/--problems with that k; writes
           results/confirm_vote{suffix}.json

Usage: python bench/confirm_vote.py --tune && python bench/confirm_vote.py
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from math import comb
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.parallel_votes import DATA, MAX_NEW, SUFFIX, extract, vote  # noqa: E402
from engine.models import ROOT, model_dir, result_suffix  # noqa: E402
from engine.parallel import ParallelSampler  # noqa: E402
from engine.qwen2 import Qwen2Engine  # noqa: E402
from engine.speculative import SpecDecoder  # noqa: E402

DRAFT = "Qwen2.5-0.5B-Instruct"
N, AGREE, CHECK_V, CHECK_S = 8, 3, 16, 4


class Runner:
    def __init__(self, model: str, suffix: str = SUFFIX, extract=extract, vote_arm: bool = True,
                 max_ctx: int = 1024, max_new: int = MAX_NEW, single_arm: bool = True):
        self.max_new = max_new
        self.suffix, self.extract = suffix, extract
        self.tok = AutoTokenizer.from_pretrained(model_dir(model))
        self.eos = self.tok.eos_token_id
        self.t = Qwen2Engine(model_dir(model), max_ctx=max_ctx, backend="triton", weights="int8")
        self.d = Qwen2Engine(model_dir(DRAFT), max_ctx=max_ctx, backend="triton", weights="int8") if single_arm else None
        self.spec: dict[int, SpecDecoder] = {}
        self.sampler = ParallelSampler(self.t, N, 0.7, draft=1, stop_ids=(self.eos,)) if vote_arm else None

    def encode(self, q: str) -> torch.Tensor:
        chat = self.tok.apply_chat_template([{"role": "user", "content": q + self.suffix}], add_generation_prompt=True,
                                            tokenize=False)
        return torch.tensor(self.tok(chat, add_special_tokens=False).input_ids, device="cuda")

    def single(self, prompt, k) -> dict:
        if k not in self.spec:
            self.spec[k] = SpecDecoder(self.t, self.d, k)
        sd = self.spec[k]
        L = prompt.shape[0]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        sd.start(prompt)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        seen, cut = 0, None
        while cut is None and seen < self.max_new:
            for _ in range(CHECK_S):
                sd.graph.replay()
            row = self.t.out_tokens[L:int(self.t.pos)].tolist()
            cut = next((j for j in range(seen, len(row)) if row[j] == self.eos), None)
            seen = len(row)
        row = row[:self.max_new] if cut is None else row[:cut + 1]
        ans = self.extract(self.tok.decode(row))
        t2 = time.perf_counter()
        return {"answer": ans, "s": t2 - t0, "prefill_s": t1 - t0, "tokens": len(row),
                "rounds": int(sd.n_rounds)}

    def vote(self, prompt, agree: int = AGREE) -> dict:
        """agree > N runs every answer to its end. `finishes` lists (seconds, answer) in
        the order the answers were seen, so other stopping rules can be replayed."""
        answers: dict[int, float | str | None] = {}
        finishes = []

        def agreed(finished):
            for b in finished.keys() - answers.keys():
                answers[b] = self.extract(self.tok.decode(finished[b]))
                finishes.append((round(time.perf_counter() - t0, 4), answers[b]))
            top = Counter(a for a in answers.values() if a is not None).most_common(1)
            return bool(top) and top[0][1] >= agree

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        self.sampler.start(prompt)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        seqs, steps = self.sampler.run(self.max_new, [self.eos], CHECK_V, stop_when=agreed)
        if agreed({}):
            ans = Counter(a for a in answers.values() if a is not None).most_common(1)[0][0]
            fired = True
        else:
            ans = vote([answers[b] if b in answers else self.extract(self.tok.decode(s)) for b, s in enumerate(seqs)])
            fired = False
        t2 = time.perf_counter()
        return {"answer": ans, "s": t2 - t0, "prefill_s": t1 - t0, "steps": steps, "fired": fired,
                "finishes": finishes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen2.5-1.5B-Instruct")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--first", type=int, default=800)
    ap.add_argument("--problems", type=int, default=250)
    args = ap.parse_args()
    torch.manual_seed(4)
    df = pd.read_parquet(DATA)
    run = Runner(args.model)
    sfx = result_suffix(args.model)
    k_file = ROOT / "results" / f"confirm_k{sfx}.json"
    p0 = run.encode(df.iloc[0]["question"])

    if args.tune:
        prompts = [run.encode(q) for q in df.iloc[:15]["question"]]
        ks = (3, 4, 6)
        for _ in range(3):
            for k in ks:
                run.single(p0, k)
        secs = {k: 0.0 for k in ks}
        for p in prompts:
            for k in ks:
                secs[k] += run.single(p, k)["s"] / len(prompts)
        best = min(secs, key=secs.get)
        k_file.write_text(json.dumps({"model": args.model, "draft": DRAFT, "problems": "0-14",
                                      "mean_s_by_k": {k: round(v, 4) for k, v in secs.items()}, "k": best}, indent=1))
        print(k_file.read_text())
        return

    k = json.loads(k_file.read_text())["k"]
    for _ in range(3):  # graph capture and clock ramp-up
        run.single(p0, k)
        run.vote(p0)
    rows = []
    for j, (i, r) in enumerate(df.iloc[args.first:args.first + args.problems].iterrows()):
        prompt = run.encode(r["question"])
        arms = {}
        for a in ("SV" if j % 2 == 0 else "VS"):
            arms[a] = run.single(prompt, k) if a == "S" else run.vote(prompt)
        rows.append({"i": int(i), "gold": float(r["answer"].split("####")[-1].strip().replace(",", "")),
                     **{a: {x: round(y, 4) if x.endswith("s") and isinstance(y, float) else y
                            for x, y in arms[a].items()} for a in "SV"}})
    n = len(rows)
    ok = {a: [x[a]["answer"] == x["gold"] for x in rows] for a in "SV"}
    only_v = sum(v and not s for s, v in zip(ok["S"], ok["V"]))
    only_s = sum(s and not v for s, v in zip(ok["S"], ok["V"]))
    m = only_v + only_s
    p = min(1.0, 2 * sum(comb(m, j) for j in range(min(only_v, only_s) + 1)) / 2**m)
    rng = random.Random(0)

    def ratio(idx, f):
        return sum(f(rows[j]["V"]) for j in idx) / sum(f(rows[j]["S"]) for j in idx)
    out = {"model": args.model, "k": k, "first": args.first, "problems": n,
           "accuracy": {a: round(sum(ok[a]) / n, 4) for a in "SV"},
           "only_V_right": only_v, "only_S_right": only_s, "sign_test_p": round(p, 5),
           "mean_s": {a: round(sum(x[a]["s"] for x in rows) / n, 4) for a in "SV"},
           "mean_prefill_s": {a: round(sum(x[a]["prefill_s"] for x in rows) / n, 4) for a in "SV"},
           "stopped_early": sum(x["V"]["fired"] for x in rows)}
    for name, f in (("time_ratio", lambda x: x["s"]), ("decode_time_ratio", lambda x: x["s"] - x["prefill_s"])):
        boot = sorted(ratio([rng.randrange(n) for _ in range(n)], f) for _ in range(4000))
        out[name] = {"V_over_S": round(ratio(range(n), f), 3), "ci95": [round(boot[100], 3), round(boot[3899], 3)]}
    print(json.dumps(out, indent=1))
    out["rows"] = rows
    (ROOT / "results" / f"confirm_vote{sfx}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
