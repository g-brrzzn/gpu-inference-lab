"""Keeps an NVIDIA GPU at full clocks while it works, without administrator rights (Windows, see F51 in docs/FINDINGS.md).

At times, for reasons not known, the driver drops a GPU that is busy with llama-server to P3 (memory at 5001 instead of
9251 MHz on an RTX 3070 Ti), which makes answers 1.5x slower. Creating a CUDA context brings the full clocks back for about 10 s. This
program looks at the GPU twice a second and, when it is in use and its memory clock has dropped, creates a context and
destroys it at once. An idle card can still rest, and a card at full clocks is left alone (each context costs
the running program about 0.1 s). At full clocks the card draws more power and gets hotter. It needs only Python and
the NVIDIA driver.

Usage: python scripts/keep_clocks.py [--busy 30] [--low 0.8]      (stop with Ctrl+C)
"""

from __future__ import annotations

import argparse
import ctypes
import time


class Utilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--low", type=float, default=0.8, help="share of the highest memory clock below which it counts as dropped")
    ap.add_argument("--busy", type=int, default=30, help="use of the GPU, in percent, from which it counts as working")
    args = ap.parse_args()
    cuda, nvml = ctypes.WinDLL("nvcuda.dll"), ctypes.WinDLL("nvml.dll")
    gpu, use = ctypes.c_void_p(), Utilization()
    if cuda.cuInit(0) or nvml.nvmlInit_v2() or nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(gpu)):
        raise SystemExit("no NVIDIA GPU or driver found")
    highest, clock, memory = ctypes.c_uint(), ctypes.c_uint(), 2  # 2: NVML_CLOCK_MEM
    nvml.nvmlDeviceGetMaxClockInfo(gpu, memory, ctypes.byref(highest))
    print("keeping the clocks up while the GPU works; stop with Ctrl+C", flush=True)
    last = 0.0
    try:
        while True:
            nvml.nvmlDeviceGetUtilizationRates(gpu, ctypes.byref(use))
            nvml.nvmlDeviceGetClockInfo(gpu, memory, ctypes.byref(clock))
            if use.gpu >= args.busy and clock.value < args.low * highest.value and time.monotonic() - last >= 2:
                ctx = ctypes.c_void_p()
                if cuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, 0) == 0:
                    cuda.cuCtxDestroy_v2(ctx)
                last = time.monotonic()
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
