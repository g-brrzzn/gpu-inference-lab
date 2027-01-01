"""Do the findings about the memory compression of this card hold on other days? (docs/PROTOCOL8.md)

One run per day, about 2 minutes of GPU. Random data are new every day, except in the third part.
  writing  zeros, a constant and 8-bit numbers, written by a GPU copy and by a kernel (F49)
  limits   pairs of data on both sides of each limit of the model (F57)
  kinds    the 26 kinds of data of protocol 7, against the same stored predictions
  use      scans and sparse matrices with unchanged kernels (F53)
  clocks   24 seconds of a drafted 7B under llama-server (F51); recorded only, decides nothing

Usage: python bench/card_repeat.py          runs and appends one day
       python bench/card_repeat.py --judge  applies the rules to the stored days, no GPU
Writes results/card_repeat.json.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "card_repeat.json"
DAYS, FRESH_HOURS = 3, 2


def state():
    """Driver, hours since start and clocks; nothing that identifies the PC."""
    ctypes.windll.kernel32.GetTickCount64.restype = ctypes.c_uint64
    awake = ctypes.c_uint64()
    ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(awake))
    q = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,temperature.gpu,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.strip().split(", ")
    return {"when": time.strftime("%Y-%m-%d %H:%M"), "hours_since_start": round(ctypes.windll.kernel32.GetTickCount64() / 3.6e6, 1),
            "hours_awake": round(awake.value / 3.6e10, 1), "driver": q[0], "temp": int(q[1]), "used_MiB": int(q[2]), "use_%": int(q[3])}


def compression(seed):
    import torch

    from bench.compress_explore import measure, setup
    from bench.compress_predict import new_data, predict
    from bench.compress_probe import read_ms, release, write
    n, comp, plain, sink, noise = setup()
    g = torch.Generator("cuda").manual_seed(seed)

    def rand(size, bits):
        return torch.randint(0, 1 << bits, (size,), dtype=torch.int32, device="cuda", generator=g)
    fresh = torch.randint(-2**31, 2**31, (n,), dtype=torch.int32, device="cuda", generator=g)
    writing = {}
    for name, x in (("zeros", torch.zeros_like(fresh)), ("constant", torch.full_like(fresh, 0x01010101)), ("8-bit numbers", rand(n, 8))):
        copied = measure(comp, plain, sink, noise, x)[0]
        write("kernel", noise, comp, None)
        write("kernel", x, comp, None)
        a, b = zip(*((read_ms(comp, sink), read_ms(plain, sink)) for _ in range(10)))
        writing[name] = {"copy": copied, "kernel": round(statistics.median(b) / statistics.median(a), 3)}
    order = torch.rand(n // 32, 32, device="cuda", generator=g).argsort(1)

    def words(m):
        return torch.where((order < m).view(-1), fresh, 0)
    some = torch.randint(1, 256, (4 * n,), dtype=torch.uint8, device="cuda", generator=g)

    def some_bytes(m):
        place = torch.rand(n // 32, 128, device="cuda", generator=g).argsort(1)
        return torch.where((place < m).view(-1), some, 0)

    def lanes(*bits):
        return torch.stack([rand(n, b).to(torch.uint8) if b else torch.zeros(n, dtype=torch.uint8, device="cuda") for b in bits], 1)
    limits = {}
    for name, inside, outside in (("nonzero words, 6 and 7", lambda: words(6), lambda: words(7)), ("nonzero words, 14 and 15", lambda: words(14), lambda: words(15)),
                                  ("nonzero bytes, 15 and 16", lambda: some_bytes(15), lambda: some_bytes(16)),
                                  ("nonzero bytes, 47 and 48", lambda: some_bytes(47), lambda: some_bytes(48)),
                                  ("lane bits, 6 and 7", lambda: lanes(5, 0, 0, 0), lambda: lanes(6, 0, 0, 0)),
                                  ("lane bits, 14 and 15", lambda: lanes(8, 5, 0, 0), lambda: lanes(8, 6, 0, 0))):
        limits[name] = [measure(comp, plain, sink, noise, f())[0] for f in (inside, outside)]
    del some, order, fresh
    torch.cuda.empty_cache()
    kinds = []
    for (name, _, d), r in zip(new_data(n), json.loads((ROOT / "results" / "compress_predictions.json").read_text()), strict=True):
        assert name == r["data"] and predict(d)[0] == r["predicted"], name
        kinds.append({"data": name, "predicted": r["predicted"], "measured": measure(comp, plain, sink, noise, d)[0]})
        del d
    del comp, plain, noise
    release()
    torch.cuda.empty_cache()
    return {"writing": writing, "limits": limits, "kinds": kinds}


def use():
    from bench.compress_use import main as run
    return [{k: r.get(k) for k in ("program", "mean_gap", "window", "values", "uneven_rows")} | {"gain": r["gain"]["compressible"], "ms": r["ms"]["normal"]} for r in run()]


def clocks():
    subprocess.run([sys.executable, str(ROOT / "bench" / "clock_states.py"), "--conditions", "draft", "--seconds", "24"], check=True, stdout=subprocess.DEVNULL)
    rows = json.loads((ROOT / "results" / "clock_states.json").read_text())[-1]["rows"]
    return {"ms": [r["ms"] for r in rows], "mem": [r.get("mem") for r in rows], "core": [r.get("core") for r in rows]}


def checks(day):
    """The rules of docs/PROTOCOL8.md for one day."""
    w, kinds = day["writing"], day["kinds"]
    out = {"writing": w["zeros"]["copy"] >= 4.5 and w["constant"]["copy"] >= 2.2 and w["8-bit numbers"]["copy"] >= 1.45 and all(x["kernel"] <= 1.1 for x in w.values())}
    out["limits"] = all((a >= 2.2 and 1.45 <= b <= 1.9) if name.endswith((" 7", " 16")) else (a >= 1.45 and b <= 1.1) for name, (a, b) in day["limits"].items())
    errors = [abs(k["predicted"] / k["measured"] - 1) for k in kinds]
    out["kinds"] = sum(e <= 0.15 for e in errors) >= 21 and statistics.mean(errors) <= 0.10
    gain = {(r["program"], r["mean_gap"], r["window"], r["values"]): r["gain"] for r in day["use"] if not r["uneven_rows"]}
    out["use"] = (gain["scan", 2, None, None] >= 1.9 and gain["scan", 120, None, None] >= 1.4 and gain["rows", None, 1000, "random"] >= 1.1
                  and gain["rows", None, 1000, "ones"] >= 1.8)
    return out


def judge():
    days = json.loads(OUT.read_text())
    table = [{"when": d["state"]["when"], "hours_since_start": d["state"]["hours_since_start"], **checks(d)} for d in days]
    for t in table:
        print(t)
    dates = {t["when"][:10] for t in table}
    if len(dates) < DAYS or not any(t["hours_since_start"] <= FRESH_HOURS for t in table):
        print(f"not finished: {len(dates)} of {DAYS} days, started less than {FRESH_HOURS} hours before one of them: {any(t['hours_since_start'] <= FRESH_HOURS for t in table)}")
        return
    for part in ("writing", "limits", "kinds", "use"):
        print(part, "holds" if all(t[part] for t in table) else "does not hold on every day")


def main():
    day = {"state": state()}
    day.update(compression(seed=int(time.strftime("%Y%m%d"))))
    day["use"] = use()
    day["clocks"] = clocks()
    days = json.loads(OUT.read_text()) if OUT.exists() else []
    OUT.write_text(json.dumps([*days, day], indent=1))
    print(json.dumps({"state": day["state"], "writing": day["writing"], "limits": day["limits"], "clocks": day["clocks"]}, indent=1))
    print("worst kinds:", sorted(((round(100 * (k["predicted"] / k["measured"] - 1), 1), k["data"]) for k in day["kinds"]), key=lambda x: -abs(x[0]))[:4])
    print("use:", [(r["program"], r["mean_gap"] or r["window"], r["values"], r["gain"]) for r in day["use"]])
    judge()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", action="store_true")
    judge() if ap.parse_args().judge else main()
