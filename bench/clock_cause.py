"""Why does a card busy with llama-server count as idle (F51), when artificial loads never do (bench/idle_map.py)?

Each part starts a server with the drafted 7B and repeats one request:
  name    llama-server.exe against a copy of the same file under another name (the driver keeps settings by file name)
  beside  the server is loaded but silent, and this Python process runs a load that keeps full clocks when alone

Usage: python bench/clock_cause.py --part name|beside [--seconds 24]
Writes results/clock_cause_{part}.json.
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.clock_states import SERVER, Log, watch  # noqa: E402
from bench.speed_7b import GGUF, LL, PORT, URL  # noqa: E402
from engine.models import ROOT  # noqa: E402

COPY = "text-host.exe"


@contextmanager
def started(exe, extra=()):
    with open(ROOT / ".cache" / "clock_cause.log", "w") as log:
        p = subprocess.Popen([str(LL / exe), "-m", str(GGUF), "-ngl", "99", "-fa", "on", "-fit", "off", "--cache-ram", "0", "--port", str(PORT),
                              "--no-webui", *SERVER["draft"], *extra], stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(600):
                assert p.poll() is None, "the server ended"
                try:
                    urllib.request.urlopen(URL + "/health", timeout=2)
                    break
                except OSError:
                    time.sleep(0.5)
            yield
        finally:
            p.terminate()
            p.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("name", "beside"), required=True)
    ap.add_argument("--seconds", type=float, default=24)
    args = ap.parse_args()
    log, out = Log(), []
    try:
        if args.part == "name":
            shutil.copyfile(LL / "llama-server.exe", LL / COPY)
            try:
                for exe in ("llama-server.exe", COPY, COPY, "llama-server.exe"):
                    print(exe, flush=True)
                    with started(exe):
                        rows = watch("draft", log, args.seconds)
                    out.append({"exe": exe, "rows": rows})
            finally:
                (LL / COPY).unlink()
        else:
            import torch
            from bench.idle_map import point
            x = torch.randint(-2**31, 2**31 - 1, (110 << 18,), dtype=torch.int32, device="cuda")
            for where in ("alone", "beside a silent server"):
                def load():
                    for duty in (100, 50):
                        out.append({"where": where, **point(x, 0.2, duty, args.seconds, log)})
                        print(out[-1], flush=True)
                if where == "alone":
                    load()
                else:
                    with started("llama-server.exe"):
                        load()
    finally:
        log.proc.terminate()
    (ROOT / "results" / f"clock_cause_{args.part}.json").write_text(json.dumps(out, indent=1))
    if args.part == "name":
        for r in out:
            print(r["exe"], [x["ms"] for x in r["rows"]], "memory clock", [x.get("mem") for x in r["rows"]],
                  "median of the second half", statistics.median(x["ms"] for x in r["rows"][len(r["rows"]) // 2:]))


if __name__ == "__main__":
    main()
