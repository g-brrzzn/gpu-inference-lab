"""How does the memory compression of F49 work? Block size, which values fit, and what undoes it.

All data reach compressible memory by a GPU copy (see bench/compress_probe.py), and the speed of reading shows how
much was compressed.
  run     zero and random data alternate in runs of 32 bytes to 4 KB: below the block size nothing is compressed
  values  32-bit words = one base per word group + a random offset of k bits: how many bits still compress
  place   the same k random bits at the bottom or at the top of each word
  touch   zeros, then a kernel overwrites one word in every run: how much loses its compression

Usage: python bench/compress_rules.py     (about 30 s of GPU). Writes results/compress_rules.json.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.compress_probe import buffer, read_ms, write  # noqa: E402
from engine.models import ROOT  # noqa: E402

MIB = 256


def main():
    torch.zeros(1, device="cuda")
    n = (MIB << 20) // 4
    comp = buffer(4 * n, True)
    sink, host = torch.zeros(64, dtype=torch.int32, device="cuda"), None
    noise = torch.randint(-2**31, 2**31 - 1, (n,), dtype=torch.int32, device="cuda")
    at = torch.arange(n, dtype=torch.int32, device="cuda")
    for _ in range(900):
        read_ms(comp, sink)
    out = []

    def speed():
        return round(4 * n / statistics.median(read_ms(comp, sink) for _ in range(10)) / 1e6)

    def test(kind, x, data, after=None):
        write("kernel", noise, comp, host)
        write("gpu copy", data, comp, host)
        if after is not None:
            comp[after] = 1
            torch.cuda.synchronize()
        out.append({"test": kind, "x": x, "GBps": speed()})
        print(out[-1], flush=True)
    test("random", 0, noise)
    zeros = torch.zeros_like(noise)
    test("zeros", 0, zeros)
    for run in (32, 64, 128, 256, 512, 1024, 4096):
        test("run", run, torch.where((at // (run // 4)) % 2 == 0, 0, noise))
    for group in (8, 32, 64):  # words that share a base: 32, 128, 256 bytes
        base = noise[at.long() // group]
        for k in (4, 8, 12, 16, 20):
            test(f"values, one base per {4 * group} bytes", k, base + (noise & ((1 << k) - 1)))
    for k in (4, 8, 12, 16):
        test("place, bottom bits", k, noise & ((1 << k) - 1))
        test("place, top bits", k, noise << (32 - k))
    for run in (128, 256, 512, 1024, 4096, 65536):
        test("touch", run, zeros, slice(None, None, run // 4))
    (ROOT / "results" / "compress_rules.json").write_text(json.dumps({"gpu": torch.cuda.get_device_name(0), "rows": out}, indent=1))


if __name__ == "__main__":
    main()
