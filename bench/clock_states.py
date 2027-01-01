"""When does the driver hold the GPU at reduced clocks under llama-server (F43), and what prevents it?

Runs the same greedy request of the 7B again and again and logs the clocks, the P-state, the power, the use and the
reasons the driver gives, every 0.2 s. Conditions, each in its own server:
  plain   one slot, no draft model
  draft   one slot, 0.5B draft model, 4 guesses
  vote    8 requests at once

--remedies switches one thing at a time off and on, twice, beside one server that keeps answering:
  context  a second process that only holds a CUDA context
  light    that process runs one tiny kernel about every 5 ms
  tight    that process always has tiny kernels queued
  window   that process redraws a small window 60 times a second, no CUDA work
  renew    that process creates a CUDA context and destroys it at once, every 4 s
  tool     scripts/keep_clocks.py runs beside the server (a process of its own, no PyTorch)
  qos      Windows is told not to throttle the server process (SetProcessInformation, no administrator rights)

--after-idle waits until nobody has used the keyboard or mouse for that many seconds (one hour at most), then starts.

Usage: python bench/clock_states.py [--conditions draft,plain,vote] [--seconds 20] [--after-idle 180]
       python bench/clock_states.py --remedies context,light,tight,window,qos --conditions draft --seconds 8
Writes results/clock_states.json (appends one entry per run).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.speed_7b import DRAFT, post, server  # noqa: E402
from engine.models import ROOT  # noqa: E402

FIELDS = "pstate,clocks.mem,clocks.gr,power.draw,utilization.gpu,utilization.memory,temperature.gpu,clocks_event_reasons.active,utilization.decoder"
SERVER = {"plain": ["-c", "2048", "-np", "1"],
          "draft": ["-c", "2048", "-np", "1", "--spec-type", "draft-simple", "-md", str(DRAFT), "-ngld", "99", "--spec-draft-n-max", "4"],
          "vote": ["-c", "16384", "-np", "8", "--backend-sampling"]}
PROMPT = ("<|im_start|>user\nExplain in detail how a refrigerator works, step by step, with the physics of each part."
          "<|im_end|>\n<|im_start|>assistant\n")
OUT = ROOT / "results" / "clock_states.json"


def seconds_without_input():
    """Seconds since the keyboard or mouse was last used."""
    class Info(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint), ("tick", ctypes.c_uint)]
    i = Info(8, 0)
    ctypes.windll.user32.GetLastInputInfo(ctypes.byref(i))
    return ((ctypes.windll.kernel32.GetTickCount() - i.tick) & 0xFFFFFFFF) / 1000


class Log:
    def __init__(self):
        self.rows = []
        self.proc = subprocess.Popen(["nvidia-smi", f"--query-gpu={FIELDS}", "--format=csv,noheader,nounits", "-lms", "200"],
                                     stdout=subprocess.PIPE, text=True)
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        for line in self.proc.stdout:
            p, mem, core, power, use, use_mem, temp, why, video = (x.strip() for x in line.split(","))
            self.rows.append((time.perf_counter(), p, int(mem), int(core), float(power), int(use), int(use_mem), int(temp), why, int(video), seconds_without_input()))

    def span(self, t0, t1):
        r = [x for x in list(self.rows) if t0 + 0.3 <= x[0] <= t1]
        if not r:
            return {}
        mid = [round(statistics.median(x[j] for x in r)) for j in range(2, 8)]
        return {**dict(zip(("mem", "core", "power", "use", "use_mem", "temp"), mid)), "pstates": sorted({x[1] for x in r}), "reasons": sorted({x[8] for x in r}),
                "video_decoder": max(x[9] for x in r), "no_input_s": round(r[-1][10])}


def request(condition, n=200):
    """ms per token (per step for the vote) of one request."""
    if condition == "vote":
        with ThreadPoolExecutor(8) as ex:
            got = list(ex.map(lambda j: post(prompt=PROMPT, n_predict=n, temperature=0.7, seed=j, ignore_eos=True)[0], range(8)))
        return statistics.median(d["timings"]["predicted_per_token_ms"] for d in got)
    return post(prompt=PROMPT, n_predict=n, temperature=0, ignore_eos=True)[0]["timings"]["predicted_per_token_ms"]


def watch(condition, log, seconds):
    rows, end = [], time.perf_counter() + seconds
    while time.perf_counter() < end:
        t0 = time.perf_counter()
        ms = request(condition)
        rows.append({"ms": round(ms, 2), **log.span(t0, time.perf_counter())})
        print(f"  {condition}: {rows[-1]}", flush=True)
    return rows


def helper():
    """Second process: reads the name of a load from stdin and keeps it up until the next line."""
    import torch
    mode = ["none"]

    def listen():
        for line in sys.stdin:
            mode[0] = line.strip()
        mode[0] = "quit"
    threading.Thread(target=listen, daemon=True).start()
    x = torch.zeros(1, device="cuda")
    torch.cuda.synchronize()
    root, cu, last, took = None, ctypes.WinDLL("nvcuda.dll"), 0.0, []
    print("ready", flush=True)
    while mode[0] != "quit":
        if mode[0] == "window":
            import tkinter
            if root is None:
                root = tkinter.Tk()
                root.geometry("220x60+40+40")
                root.title("clock test")
            root.configure(bg=f"#{int(time.time() * 400) % 256:02x}60a0")
            root.update()
            time.sleep(1 / 60)
            continue
        if root is not None:
            root.destroy()
            root = None
        if mode[0] == "renew":
            if time.perf_counter() - last > 4:
                last, ctx = time.perf_counter(), ctypes.c_void_p()
                assert cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, 0) == 0 and cu.cuCtxDestroy_v2(ctx) == 0
                took.append(time.perf_counter() - last)
            time.sleep(0.05)
        elif mode[0] == "tight":
            for _ in range(64):
                x.add_(1)
            torch.cuda.synchronize()
        elif mode[0] == "light":
            x.add_(1)
            time.sleep(0.005)
        else:
            time.sleep(0.05)
    if took:
        print(f"creating and destroying a context took {statistics.median(took) * 1000:.0f} ms, {len(took)} times", flush=True)


def server_qos(full_speed):
    """Ask Windows not to throttle llama-server (True), or hand the choice back to it (False)."""
    class State(ctypes.Structure):
        _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.restype = ctypes.c_void_p
    out = subprocess.run(["tasklist", "/fi", "imagename eq llama-server.exe", "/fo", "csv", "/nh"], capture_output=True, text=True).stdout
    handle = ctypes.c_void_p(k.OpenProcess(0x0200, False, int(out.split('","')[1])))
    st = State(1, int(full_speed), 0)
    assert k.SetProcessInformation(handle, 4, ctypes.byref(st), ctypes.sizeof(st)), ctypes.get_last_error()
    k.CloseHandle(handle)


def remedies(names, condition, log, seconds):
    with server(f"clock_{condition}", *SERVER[condition]):
        print("before the second process", flush=True)
        save({"test": "remedy", "condition": condition, "remedy": "none", "on": False, "rows": watch(condition, log, 2 * seconds)})
        child = subprocess.Popen([sys.executable, __file__, "--helper"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        assert child.stdout.readline().strip() == "ready"

        def tell(mode):
            child.stdin.write(mode + "\n")
            child.stdin.flush()
        try:
            for name in names:
                for on in (False, True, False, True):
                    print(name, "on" if on else "off", flush=True)
                    if name == "qos":
                        server_qos(on)
                    elif name == "tool":
                        tool = subprocess.Popen([sys.executable, str(ROOT / "scripts" / "keep_clocks.py")]) if on else None
                    else:
                        tell(name if on else "none")
                    save({"test": "remedy", "condition": condition, "remedy": name, "on": on, "rows": watch(condition, log, seconds)})
                    if name == "tool" and on:
                        tool.terminate()
                        tool.wait()
                tell("none")
                if name == "qos":
                    server_qos(False)
        finally:
            child.stdin.close()
            print(child.stdout.read().strip())
            child.wait(20)


def save(entry):
    old = json.loads(OUT.read_text()) if OUT.exists() else []
    OUT.write_text(json.dumps(old + [{"when": time.strftime("%Y-%m-%d %H:%M"), **entry}], indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", default="draft,plain,vote")
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--remedies")
    ap.add_argument("--after-idle", type=float, default=0)
    ap.add_argument("--helper", action="store_true")
    args = ap.parse_args()
    if args.helper:
        return helper()
    give_up = time.perf_counter() + 3600
    while seconds_without_input() < args.after_idle:
        if time.perf_counter() > give_up:
            sys.exit("the PC was in use for an hour; nothing was measured")
        time.sleep(5)
    log = Log()
    try:
        if args.remedies:
            for c in args.conditions.split(","):
                remedies(args.remedies.split(","), c, log, args.seconds)
            return
        for c in args.conditions.split(","):
            with server(f"clock_{c}", *SERVER[c]):
                save({"test": "baseline", "condition": c, "rows": watch(c, log, args.seconds)})
    finally:
        log.proc.terminate()


if __name__ == "__main__":
    main()
