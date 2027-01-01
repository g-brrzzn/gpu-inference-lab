"""docs/PROTOCOL5.md: the 7B is asked for its final letter just before the time limit.

Uses the stored answers of protocol 3 (arm S). An answer that took longer than T is cut at the token
it had reached at T - RESERVE, CLOSING is added, and the 7B gives one letter (a grammar allows only A-J).
In real use the text so far would still be in the cache, so it is loaded into the cache first and only the
closing request is timed. A letter that takes longer than RESERVE counts as late.

The token reached at a given time assumes an even pace: time of the prompt = total - tokens x ms per token.

Usage: python bench/h3_close.py --set trial|test     (GPU)
       python bench/h3_close.py --judge              (CPU only)
Writes results/h3_close_{set}.json and results/h3_close_verdict.json.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.arc_test import SUFFIX  # noqa: E402
from bench.pilot_vote_7b import mmlu_pro  # noqa: E402
from bench.speed_7b import post, server  # noqa: E402
from engine.models import ROOT, model_dir  # noqa: E402

RES = ROOT / "results"
RESERVE = 0.1
CLOSING = "\n\nTime's up. Therefore, the final answer is \\boxed{"
LIMITS = (5.0, 4.0, 6.0, 3.0, 7.0, 8.0)  # the tested limit first
SETS = {"trial": range(388, 413), "test": [*range(138, 288), *range(413, 563)]}


def stored():
    """Arm S of protocol 3 with its texts, by question."""
    rows = {r["i"]: dict(r) for r in json.loads((RES / "protocol3_test.json").read_text())["S"]}
    with open(ROOT / ".cache" / "protocol3_test.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["arm"] == "S":
                rows[d["i"]]["text"] = d["texts"][0]
    return rows


def reached(r, t):
    """Tokens of the stored answer produced t seconds after the question."""
    per = r["ms_per_token"] / 1000
    return max(0, int((t - (r["s"] - r["tokens"][0] * per)) / per))


def run(which):
    data, rows = mmlu_pro(), stored()
    tok = AutoTokenizer.from_pretrained(model_dir("Qwen2.5-3B-Instruct"))  # same template and vocabulary

    def ids(text):
        return tok(text, add_special_tokens=False).input_ids
    closing, out = ids(CLOSING), []
    with server("h3_close", "-c", "4096", "-np", "1"):
        t_end = time.perf_counter() + 3
        while time.perf_counter() < t_end:  # clock ramp-up
            post(prompt=ids("Count to one hundred."), n_predict=100, temperature=0)
        for t in LIMITS:
            for i in SETS[which]:
                r = rows[i]
                if r["s"] <= t:
                    continue
                chat = tok.apply_chat_template([{"role": "user", "content": data[i][0] + SUFFIX}], add_generation_prompt=True, tokenize=False)
                n = reached(r, t - RESERVE)
                head = ids(chat) + ids(r["text"])[:n]
                post(prompt=head, n_predict=1, temperature=0, cache_prompt=True)
                t0 = time.perf_counter()
                (d,) = post(prompt=head + closing, n_predict=1, temperature=0, cache_prompt=True, grammar="root ::= [A-J]")
                out.append({"limit": t, "i": i, "gold": r["gold"], "cut_at": n, "tokens": r["tokens"][0],
                            "letter": d["content"].strip(), "close_s": round(time.perf_counter() - t0, 4)})
            (RES / f"h3_close_{which}.json").write_text(json.dumps({"reserve": RESERVE, "closing": CLOSING, "rows": out}))
    for t in LIMITS:
        x = [r for r in out if r["limit"] == t]
        if x:
            c = [r["close_s"] for r in x]
            print(f"limit {t}: {len(x)} closed, closing takes {statistics.median(c):.3f} s, at most {max(c):.3f} s,"
                  f" letters {len({r['letter'] for r in x})}, cut at {statistics.mean(r['cut_at'] for r in x):.0f} tokens on average")


def judge():
    from bench.h3_judge import compare
    a = {r["i"]: r for r in json.loads((RES / "h3_test_3b_V.json").read_text())["rows"]}
    b = {r["i"]: r for r in json.loads((RES / "protocol3_test.json").read_text())["S"]}
    closed = {(r["limit"], r["i"]): r for r in json.loads((RES / "h3_close_test.json").read_text())["rows"]}
    ids, out = list(SETS["test"]), {}
    for t in sorted(LIMITS):
        late = [i for i in ids if b[i]["s"] > t]
        if any((t, i) not in closed for i in late):
            sys.exit(f"not finished: limit {t}")
        c = {i: dict(b[i]) for i in ids}
        for i in late:
            r = closed[t, i]
            c[i].update(answer=r["letter"] if r["close_s"] <= RESERVE else None, s=t)
        res = compare(a, c, ids, t)
        res.update(closed=len(late), closed_right=sum(c[i]["answer"] == c[i]["gold"] for i in late),
                   closed_late=sum(closed[t, i]["close_s"] > RESERVE for i in late))
        out[t] = res
    r = out[5.0]
    ahead = "the voting 3B" if r["only_A_right"] > r["only_B_right"] else "the 7B"
    out["verdict"] = f"{ahead} is ahead at 5 s" if r["sign_test_p"] < 0.05 else "not told apart at 5 s: F47 does not hold against this rival"
    print(json.dumps(out, indent=1))
    (RES / "h3_close_verdict.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=tuple(SETS))
    ap.add_argument("--judge", action="store_true")
    args = ap.parse_args()
    if args.judge:
        judge()
    elif args.set:
        run(args.set)
    else:
        ap.error("--set or --judge is needed")
