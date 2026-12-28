"""Runs the two arms of docs/PROTOCOL3.md: Qwen2.5-7B Q4_K_M in llama-server on MMLU-Pro.

  arm S  one greedy answer, 0.5B draft model, 4 guesses per round, one slot
  arm V  8 answers at temperature 0.7, one request each, sampled on the GPU (F42); really
         stopped when 3 agree: the other requests are closed

One server at a time. The arms take turns in blocks of 25 questions, and the arm that goes
first changes from block to block. Results are saved after every block and a rerun
continues where the last one ended. For the test questions the script prints counts and
times, never accuracy: that is read once, by bench/protocol3_judge.py.

The driver can drop the memory clock from 9251 to 5001 MHz under llama-server, which nearly
doubles the times (F43). The clocks are left to the driver. The memory clock is read twice a
second, and the lowest and highest values seen are stored with each question, next to the
mean clock of the cores.
--check only runs one used question four times per arm and reports speed and clock.

Usage: python bench/protocol3.py --check
       python bench/protocol3.py --set rehearsal|test [--minutes 20]
Writes results/protocol3_check.json, or results/protocol3_{set}.json; full answer texts go to .cache/protocol3_{set}.jsonl.
"""

from __future__ import annotations

import argparse
import atexit
import http.client
import json
import queue
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.arc_test import SUFFIX  # noqa: E402
from bench.pilot_vote_7b import extract_option, majority, mmlu_pro  # noqa: E402
from bench.speed_7b import DRAFT, PORT, URL, server  # noqa: E402
from engine.models import ROOT, model_dir  # noqa: E402

N, AGREE, CAP, BLOCK = 8, 3, 1024, 25
SETS = {"rehearsal": range(0, 25), "test": range(88, 588)}  # positions in mmlu_pro(); 0-87 were used by F41
FULL, REDUCED = 9000, 6000  # MHz of the memory; 9251 under full load, 5001 when the driver holds it down
SERVER = {"S": ["-c", str(2 * CAP), "-np", "1", "--spec-type", "draft-simple", "-md", str(DRAFT), "-ngld", "99",
                "--spec-draft-n-max", "4"],
          "V": ["-c", str(N * 2 * CAP), "-np", str(N), "--backend-sampling"]}
SAMPLING = {"S": {"temperature": 0}, "V": {"temperature": 0.7, "top_k": 0, "top_p": 1.0, "min_p": 0.0}}


def ask(conn, body, out, j):
    """One request on its own connection; puts (j, reply or None if closed or failed) in out."""
    try:
        conn.request("POST", "/completion", json.dumps(body), {"Content-Type": "application/json"})
        r = conn.getresponse()
        data = r.read()
        out.put((j, json.loads(data) if r.status == 200 else None))
    except (OSError, http.client.HTTPException, ValueError, AttributeError):
        out.put((j, None))


class Clock:
    """Memory and core clocks of the GPU, read every 0.5 s by one nvidia-smi process."""

    def __init__(self):
        self.seen = []
        self.proc = subprocess.Popen(["nvidia-smi", "--query-gpu=clocks.mem,clocks.gr", "--format=csv,noheader,nounits", "-lms", "500"],
                                     stdout=subprocess.PIPE, text=True)
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        for line in self.proc.stdout:
            self.seen.append((time.perf_counter(), *map(int, line.split(","))))

    def span(self, t0, t1):
        """[lowest, highest] memory clock and mean core clock between t0 and t1, leaving out the first 0.5 s."""
        seen = [(m, g) for t, m, g in list(self.seen) if t0 + 0.5 <= t <= t1]
        if not seen:
            return None, None
        mem, core = zip(*seen)
        return [min(mem), max(mem)], round(statistics.mean(core))


def clock_state(mhz):
    """"full" or "reduced" if the clock stayed there for the whole question, otherwise None."""
    if mhz and mhz[0] >= FULL:
        return "full"
    if mhz and 4000 <= mhz[0] and mhz[1] <= REDUCED:
        return "reduced"
    return None


def idle():
    with urllib.request.urlopen(URL + "/slots", timeout=10) as r:
        return not any(s["is_processing"] for s in json.loads(r.read()))


def answer(prompt, arm, seed, clock):
    n = N if arm == "V" else 1
    out, counts, got, fired = queue.Queue(), Counter(), [], False
    t0 = time.perf_counter()
    conns = [http.client.HTTPConnection("127.0.0.1", PORT, timeout=300) for _ in range(n)]
    for j, c in enumerate(conns):
        c.connect()
        body = {"prompt": prompt, "n_predict": CAP, "cache_prompt": False, "seed": seed + j, **SAMPLING[arm]}
        threading.Thread(target=ask, args=(c, body, out, j), daemon=True).start()
    for _ in range(n):
        j, r = out.get()
        if r is None:
            raise RuntimeError(f"request {j} of arm {arm} failed")
        got.append((extract_option(r["content"]), r))
        a = got[-1][0]
        counts[a] += 1
        if n > 1 and a is not None and counts[a] == AGREE:
            fired = True
            break
    result = majority([a for a, _ in got])
    s = time.perf_counter() - t0
    mhz, core = clock.span(t0, t0 + s)
    if len(got) < n:
        for c in conns:
            if c.sock:
                c.sock.shutdown(socket.SHUT_RDWR)
    while not idle():  # stopped answers must be gone before the next question starts
        time.sleep(0.01)
    t = [r["timings"] for _, r in got]
    return ({"answer": result, "s": round(s, 4), "answers": [a for a, _ in got], "fired": fired,
             "tokens": [x["predicted_n"] for x in t], "ms_per_token": round(t[-1]["predicted_ms"] / t[-1]["predicted_n"], 2),
             "mem_mhz": mhz, "core_mhz": core, "drain_s": round(time.perf_counter() - t0 - s, 3)}, [r["content"] for _, r in got])


def check(prompt, clock):
    out = {}
    for name, arm, config in (("S", "S", SERVER["S"]), ("S without draft", "S", ["-c", str(2 * CAP), "-np", "1"]), ("V", "V", SERVER["V"])):
        with server("protocol3_check", *config):
            rows = [answer(prompt, arm, s, clock)[0] for s in range(4)]
        out[name] = {k: [r[k] for r in rows] for k in ("ms_per_token", "mem_mhz", "core_mhz")}
        print(name, out[name], flush=True)
    (ROOT / "results" / "protocol3_check.json").write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=tuple(SETS))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--minutes", type=float, default=20.0)
    args = ap.parse_args()
    if not (args.check or args.set):
        ap.error("--check or --set is needed")
    data = mmlu_pro()
    tok = AutoTokenizer.from_pretrained(model_dir("Qwen2.5-3B-Instruct"))  # same template and vocabulary

    def encode(i):
        return tok.apply_chat_template([{"role": "user", "content": data[i][0] + SUFFIX}], add_generation_prompt=True,
                                       tokenize=False)
    clock = Clock()
    atexit.register(clock.proc.terminate)
    if args.check:
        return check(encode(2), clock)
    f = ROOT / "results" / f"protocol3_{args.set}.json"
    out = json.loads(f.read_text()) if f.exists() else {"S": [], "V": []}
    todo = list(SETS[args.set])
    t_end = time.perf_counter() + 60 * args.minutes
    for b in range(0, len(todo), BLOCK):
        block = todo[b:b + BLOCK]
        for arm in ("SV", "VS")[b // BLOCK % 2]:
            have = {r["i"] for r in out[arm]}
            left = [i for i in block if i not in have]
            if not left or time.perf_counter() > t_end:
                continue
            texts = []
            with server(f"protocol3_{arm}", *SERVER[arm]):
                for w in range(3):  # cold start and clock ramp-up, on a used question
                    answer(encode(2), arm, w, clock)
                for i in left:
                    r, text = answer(encode(i), arm, 1000 * (i + 1), clock)
                    out[arm].append({"i": i, "gold": data[i][1], **r})
                    texts.append(json.dumps({"i": i, "arm": arm, "texts": text}))
            f.write_text(json.dumps(out))
            with open(ROOT / ".cache" / f"protocol3_{args.set}.jsonl", "a", encoding="utf-8") as g:
                g.write("\n".join(texts) + "\n")
            new = out[arm][-len(left):]
            states = Counter(clock_state(r["mem_mhz"]) or "mixed" for r in new)
            print(f"{arm} {block[0]}-{block[-1]}: mean {statistics.mean(r['s'] for r in new):.2f} s, "
                  f"{statistics.median(r['ms_per_token'] for r in new):.1f} ms per token, clock {dict(states)}", flush=True)
    print({arm: f"{len(out[arm])}/{len(todo)}" for arm in "SV"})


if __name__ == "__main__":
    main()
