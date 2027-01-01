"""docs/PROTOCOL6.md: the voting 3B is asked for its letters just before the time limit, as the 7B was in protocol 5.

Only the questions on which the stored vote of protocol 4 was not done after 5 s are run again. The vote runs against the clock. If it has
not ended at T - RESERVE, CLOSING is added to the 8 texts, one pass over their caches gives one letter each (only A-J allowed, greedy), and the
letters of unfinished answers are counted together with the finished answers. All of it is timed. A question that ends after T counts only its
finished answers.

Usage: python bench/h3_close_vote.py --set trial|test     (GPU, about 2 and 6 minutes)
       python bench/h3_close_vote.py --judge              (CPU only)
Writes results/h3_close_vote_{set}.json and results/h3_close_vote_verdict.json.
"""

from __future__ import annotations

import argparse
import atexit
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.arc_test import SUFFIX  # noqa: E402
from bench.confirm_vote import AGREE, CHECK_V, N, Runner  # noqa: E402
from bench.h3_close import CLOSING, SETS  # noqa: E402
from bench.h3_pilot import majority  # noqa: E402
from bench.h3_run import CTX, MODELS  # noqa: E402
from bench.pilot_vote_7b import extract_option, mmlu_pro  # noqa: E402
from bench.protocol3 import CAP, Clock  # noqa: E402
from engine.models import ROOT  # noqa: E402
from engine.speculative import MAX_ROWS, MultiAttention, forward_tokens  # noqa: E402

RES = ROOT / "results"
T, RESERVE = 5.0, 0.15
LETTERS = "ABCDEFGHIJ"


def late_questions():
    """Test questions on which the stored vote of the 3B was not done at T."""
    return [r["i"] for r in json.loads((RES / "h3_test_3b_V.json").read_text())["rows"] if r["s"] > T]


class Closer:
    def __init__(self, run):
        self.s, self.eng = run.sampler, run.t
        ids = run.tok(CLOSING, add_special_tokens=False).input_ids
        letters = [run.tok(x, add_special_tokens=False).input_ids for x in LETTERS]
        assert all(len(x) == 1 for x in letters)
        self.closing = torch.tensor(ids, device="cuda").expand(N, -1)
        self.letters = torch.tensor([x[0] for x in letters], device="cuda")
        self.width = MAX_ROWS // N  # tokens per answer and pass
        cfg = self.eng.cfg
        self.att = {t: MultiAttention(cfg.heads, cfg.kv_heads, cfg.head_dim, self.eng.max_ctx, t, "cuda", max_b=N)
                    for t in {self.width, (len(ids) + 1) % self.width} - {0}}

    @torch.inference_mode()
    def __call__(self):
        """One letter for each of the 8 texts as they stand. The sampler's own state is not changed."""
        toks = torch.cat([self.s.tok.view(-1, 1), self.closing], 1)
        for part in range(0, toks.shape[1], self.width):
            x = toks[:, part:part + self.width]
            t = x.shape[1]
            pos = self.s.pos.view(-1, 1) + part + torch.arange(t, device="cuda")
            logits = forward_tokens(self.eng, x.reshape(-1), pos.reshape(-1), self.s.kv, self.att[t], B=N)
        last = logits.view(N, t, -1)[:, -1]
        return [LETTERS[j] for j in last[:, self.letters].argmax(1).tolist()]


def ask(run, close, prompt, reserve):
    """The stopped vote of 8 against the clock."""
    answers, order = {}, []

    def agreed(finished):
        for b in finished.keys() - answers.keys():
            answers[b] = run.extract(run.tok.decode(finished[b]))
            order.append(answers[b])
        return any(a is not None and order.count(a) >= AGREE for a in order)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    run.sampler.start(prompt)
    torch.cuda.synchronize()
    prefill = time.perf_counter() - t0
    seqs, _ = run.sampler.run(CAP, [run.eos], CHECK_V, stop_when=agreed, stop_at=t0 + T - reserve)
    ended = agreed({}) or len(answers) == N or all(len(s) >= CAP for b, s in enumerate(seqs) if b not in answers)
    t1, letters = time.perf_counter(), []
    if not ended:
        letters = [x for b, x in enumerate(close()) if b not in answers]
    vote = majority(order + letters)
    t2 = time.perf_counter()
    return {"answer": vote, "s": round(t2 - t0, 4), "prefill_s": round(prefill, 4), "close_s": round(t2 - t1, 4), "closed": not ended, "finished": order, "letters": letters,
            "tokens": [len(s) for s in seqs]}


def run(which, reserve):
    data, rows = mmlu_pro(), []
    runner = Runner(MODELS["3b"], SUFFIX, extract_option, max_ctx=CTX, max_new=CAP, single_arm=False)
    close = Closer(runner)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    clock = Clock()
    atexit.register(clock.proc.terminate)
    torch.manual_seed(61)
    warm, t0 = runner.encode(data[2][0]), time.perf_counter()
    while time.perf_counter() - t0 < 8:  # graph capture and clock ramp-up
        ask(runner, close, warm, reserve)
        close()
    for i in late_questions() if which == "test" else SETS["trial"]:
        prompt, start = runner.encode(data[i][0]), time.perf_counter()
        r = ask(runner, close, prompt, reserve)
        mem, core = clock.span(start, time.perf_counter())
        rows.append({"i": i, "gold": data[i][1], "mem_mhz": mem, "core_mhz": core, **r})
    (RES / f"h3_close_vote_{which}.json").write_text(json.dumps({"limit": T, "reserve": reserve, "closing": CLOSING, "rows": rows}))
    c = [r for r in rows if r["closed"]]
    print(f"{len(rows)} questions, {len(c)} closed, {sum(r['s'] > T for r in rows)} over the limit,",
          f"closing {statistics.median(r['close_s'] for r in c):.3f} s, at most {max(r['close_s'] for r in c):.3f} s," if c else "",
          f"longest {max(r['s'] for r in rows):.3f} s, GPU memory peak {torch.cuda.max_memory_reserved() / 1e9:.2f} GB")


def judge():
    from bench.h3_judge import compare
    stored = {r["i"]: r for r in json.loads((RES / "h3_test_3b_V.json").read_text())["rows"]}
    new = {r["i"]: r for r in json.loads((RES / "h3_close_vote_test.json").read_text())["rows"]}
    ids, late = list(SETS["test"]), late_questions()
    if set(new) != set(late):
        sys.exit(f"not finished: {len(new)} of {len(late)}")
    a = dict(stored)
    for i in late:
        r = new[i]
        a[i] = {"gold": r["gold"], "answer": r["answer"] if r["s"] <= T else majority(r["finished"]), "s": T}
    b = {r["i"]: dict(r) for r in json.loads((RES / "protocol3_test.json").read_text())["S"]}
    for r in json.loads((RES / "h3_close_test.json").read_text())["rows"]:
        if r["limit"] == T:
            b[r["i"]].update(answer=r["letter"], s=T)
    res = compare(a, b, ids, T)
    ahead = "the voting 3B" if res["only_A_right"] > res["only_B_right"] else "the 7B"
    res["verdict"] = f"{ahead} is ahead at 5 s" if res["sign_test_p"] < 0.05 else "not told apart at 5 s"
    gold = {i: new[i]["gold"] for i in late}
    res["late_questions"] = {
        "n": len(late), "right_when_cut": sum(majority([x for s, x in stored[i]["finishes"] if s <= T]) == gold[i] for i in late),
        "right_now": sum(a[i]["answer"] == gold[i] for i in late), "right_7b": sum(b[i]["answer"] == gold[i] for i in late),
        "ended_in_time": sum(not new[i]["closed"] for i in late), "over_the_limit": sum(new[i]["s"] > T for i in late),
        "right_finished_answers_only": sum(majority(new[i]["finished"]) == gold[i] for i in late)}
    print(json.dumps(res, indent=1))
    (RES / "h3_close_vote_verdict.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=tuple(SETS))
    ap.add_argument("--reserve", type=float, default=RESERVE)
    ap.add_argument("--judge", action="store_true")
    args = ap.parse_args()
    if args.judge:
        judge()
    elif args.set:
        run(args.set, args.reserve)
    else:
        ap.error("--set or --judge is needed")
