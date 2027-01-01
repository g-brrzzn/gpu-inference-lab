"""What does the compressor of F52 look at? Finer probes, used to build the model in bench/compress_predict.py.

Everything reaches compressible memory by a GPU copy; the speed of reading shows how far it was compressed. Blocks are 128 bytes.
  offset   32-bit words: a random base per block plus k random bits, k = 1 to 16
  outlier  the same with k = 4 or 8, and 1, 2 or 4 of the 32 words replaced by random ones
  stride   words that count up in steps of 2^j: small differences between neighbours, a large range in the block
  signed   offsets on both sides of the base; the base as the smallest or as a middle value
  width    bases of 8, 16 and 64 bits plus k random bits
  top      k random bits at the top of 32-bit words, zeros below
  mix      a share of the blocks is zero, or 4-bit, or 8-bit; the others are random; single blocks or pairs of blocks
  lanes    b random bits in some of the 4 bytes of each word, no carries: which sums of widths still fit
  step     one byte alternates at random between 0 and d: where the width of a difference changes
  period   words that repeat every p words: is the word before the only reference
  sparse   m random words in a block of zeros, or in a block of equal words; m random bytes in a block of zeros
  extra    8 random bits at the top of the word plus one more random bit at position p
  place    one random word at place p of a block of equal words; two of them at places p and q
  bytes    exactly m nonzero bytes anywhere in a block of zeros
  two      every word is one of v random words of its block
  ramp     one byte counts up by d from word to word, modulo 256
  copy     speed of a GPU copy between normal and compressible memory, for three kinds of data

Usage: python bench/compress_explore.py     (about 1 min of GPU). Writes results/compress_explore.json.
"""

from __future__ import annotations

import ctypes as C
import json
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.compress_probe import buffer, read_ms, write  # noqa: E402
from engine.models import ROOT  # noqa: E402

MIB = 256


def probes(n):
    """(test, x, data of n 32-bit words)"""
    g = torch.Generator("cuda").manual_seed(3)

    def rand(size, bits, dtype=torch.int32):
        """Random integers of `bits` bits."""
        if bits == 64:
            return torch.randint(-2**63, 2**63 - 1, (size,), dtype=torch.int64, device="cuda", generator=g)
        lo, hi = (-2**31, 2**31) if bits == 32 else (0, 1 << bits)
        return torch.randint(lo, hi, (size,), dtype=torch.int64 if dtype == torch.int64 else torch.int32, device="cuda", generator=g)
    noise = rand(n, 32)
    block = torch.arange(n, device="cuda") // 32
    yield "random", 0, noise
    yield "zeros", 0, torch.zeros_like(noise)
    base = rand(n // 32, 32)[block]
    yield "equal words in a block", 0, base
    for k in (*range(1, 13), 13, 14, 15, 16):
        yield "offset", k, base + rand(n, k)
    for k in (4, 8):
        for many in (1, 2, 4):
            x = (base + rand(n, k)).view(-1, 32)
            x[:, [5, 11, 20, 29][:many]] = noise.view(-1, 32)[:, :many]
            yield f"outlier, {k}-bit offsets", many, x
    at = torch.arange(n, device="cuda", dtype=torch.int32)
    for j in (0, 2, 4, 6, 8, 10, 12, 16, 20):
        yield "stride", j, at << j
    for k in (4, 8, 12):
        yield "signed offset", k, base + rand(n, k) - (1 << (k - 1))
        x = (base + rand(n, k)).view(-1, 32).sort(1).values
        yield "sorted in the block", k, x
        yield "sorted down in the block", k, x.flip(1)
    for k in (1, 2, 4, 6):
        b8 = rand(n // 32, 8).repeat_interleave(128)
        yield "width 8", k, ((b8 + rand(4 * n, k)) & 255).to(torch.uint8)
    del b8
    for k in (2, 4, 6, 8):
        yield "width 16", k, ((rand(n // 32, 16).repeat_interleave(64) + rand(2 * n, k)) & 65535).to(torch.uint16)
    for k in (4, 8, 12, 16, 20, 24, 28, 32):
        yield "width 64", k, rand(n // 32, 64).repeat_interleave(16) + (rand(n // 2, k, torch.int64) if k < 32 else noise[:n // 2].long())
    for k in (4, 6, 8, 9, 10, 11, 12):
        yield "top", k, noise << (32 - k)
    def lanes(bits):
        """Byte i of each word gets bits[i] random bits."""
        return torch.stack([rand(n, b).to(torch.uint8) if b else torch.zeros(n, dtype=torch.uint8, device="cuda") for b in bits], 1)
    for bits in ((5, 0, 0, 0), (6, 0, 0, 0), (0, 5, 0, 0), (0, 0, 5, 0), (0, 0, 0, 5), (1, 1, 1, 0), (1, 1, 1, 1), (3, 1, 0, 0), (4, 1, 0, 0), (2, 2, 1, 0),
                 (3, 3, 3, 0), (3, 3, 3, 1), (3, 3, 2, 2), (3, 3, 3, 2), (3, 3, 3, 3), (6, 6, 0, 0), (7, 5, 0, 0), (7, 6, 0, 0), (8, 5, 0, 0), (8, 6, 0, 0), (5, 0, 0, 8), (6, 0, 0, 8),
                 (8, 2, 2, 0), (8, 2, 1, 0), (8, 1, 1, 0), (8, 1, 1, 1)):
        yield "lanes", "+".join(map(str, bits)), lanes(bits)
    for d in (1, 2, 3, 4, 8, 15, 16, 17, 31, 32, 33, 64, 127, 128, 129, 255):
        yield "step", d, rand(n, 1) * d
    for p in (2, 4, 8, 16):
        yield "period", p, rand(n // 32 * p, 32).view(-1, p).repeat(1, 32 // p)
    order = torch.rand(n // 32, 32, device="cuda", generator=g).argsort(1)  # a random order of the words in each block
    for m in (1, 2, 4, 5, 6, 7, 8, 12, 13, 14, 15, 16):
        hit = (order < m).view(-1)
        yield "sparse, zeros", m, torch.where(hit, noise, 0)
        yield "sparse, equal words", m, torch.where(hit, noise, base)
        yield "sparse, random bytes", m, torch.where(hit, noise & 255, 0)
    for p in (16, 18, 20, 22, 23):
        yield "extra", p, (noise & ~0xFFFFFF) | (rand(n, 1) << p)
    for b in (1, 2, 3, 4, 5):
        yield "lanes", f"0+0+0+{b}", lanes((0, 0, 0, b))
        yield "lanes", f"0+0+{b}+1", lanes((0, 0, b, 1))
    for lane in (0, 3):
        for d in (1, 2, 4, 8, 16, 31, 32, 33, 64, 128):
            x = torch.zeros(n, 4, dtype=torch.uint8, device="cuda")
            x[:, lane] = (torch.arange(n, device="cuda") * d % 256).to(torch.uint8)
            yield f"ramp, byte {lane}", d, x
    places = torch.arange(n, device="cuda") % 32
    for p in (0, 1, 2, 3, 4, 5, 7, 8, 12, 15, 16, 20, 24, 27, 28, 30, 31):
        yield "place", p, torch.where(places == p, noise, base)
    for p, q in ((0, 1), (1, 2), (4, 5), (8, 12), (8, 16), (8, 24), (15, 16), (30, 31)):
        yield "place", f"{p} and {q}", torch.where((places == p) | (places == q), noise, base)
    order = torch.rand(n // 32, 128, device="cuda", generator=g).argsort(1)
    some = torch.randint(1, 256, (4 * n,), dtype=torch.uint8, device="cuda", generator=g)
    for m in (8, 14, 15, 16, 17, 24, 32, 40, 46, 47, 48, 49, 56):
        yield "bytes", m, torch.where((order < m).view(-1), some, 0)
    del order, some
    for v in (2, 3, 4, 8):
        yield "two", v, rand(n // 32 * v, 32).view(-1, v).gather(1, (rand(n, 20) % v).long().view(-1, 32))
    for name, good in (("zero", torch.zeros_like(noise)), ("4-bit", base + rand(n, 4)), ("8-bit", base + rand(n, 8))):
        for share in (25, 50, 75, 90):
            for size in (1, 2):
                pick = (rand(n // (32 * size), 20) % 100 < share).repeat_interleave(32 * size)
                yield f"mix {name}, runs of {size}", share, torch.where(pick, good, noise)


def measure(comp, plain, sink, noise, data, rounds=10):
    """Speed of compressible memory against normal memory, read in turns: (ratio, GB/s)."""
    write("kernel", noise, comp, None)
    write("gpu copy", data.contiguous().view(torch.int32), comp, None)
    a, b = zip(*((read_ms(comp, sink), read_ms(plain, sink)) for _ in range(rounds)))
    return round(statistics.median(b) / statistics.median(a), 3), round(4 * comp.numel() / statistics.median(a) / 1e6)


def setup():
    torch.zeros(1, device="cuda")
    n = (MIB << 20) // 4
    comp, plain = buffer(4 * n, True), buffer(4 * n, False)
    sink = torch.zeros(64, dtype=torch.int32, device="cuda")
    noise = torch.randint(-2**31, 2**31, (n,), dtype=torch.int32, device="cuda")
    plain.copy_(noise)
    for _ in range(900):  # clock ramp-up
        read_ms(comp, sink)
    return n, comp, plain, sink, noise


def main():
    n, comp, plain, sink, noise = setup()
    out, data = [], {}
    for kind, x, d in probes(n):
        ratio, speed = measure(comp, plain, sink, noise, d)
        out.append({"test": kind, "x": x, "ratio": ratio, "GBps": speed})
        print(kind, x, ratio, speed, flush=True)
        if (kind, x) == ("offset", 8):
            data[kind, x] = d.cpu()
    data = {k: v.cuda() for k, v in data.items()}
    for name, x0 in (("random", noise), ("8-bit offsets", data["offset", 8]), ("zeros", torch.zeros_like(noise))):
        cu, times = C.WinDLL("nvcuda.dll"), {}
        for src, dst in ((plain, plain), (plain, comp), (comp, plain)):
            write("gpu copy", x0, comp if src is comp else plain, None)
            x, y = (plain[: n // 2], plain[n // 2:]) if src is dst else (src, dst)
            size, ts = 4 * x.numel(), []
            for _ in range(8):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                assert cu.cuMemcpyDtoDAsync_v2(C.c_ulonglong(y.data_ptr()), C.c_ulonglong(x.data_ptr()), C.c_size_t(size),
                                               C.c_void_p(torch.cuda.current_stream().cuda_stream)) == 0
                b.record()
                b.synchronize()
                ts.append(a.elapsed_time(b))
            key = f"{'comp' if src is comp else 'normal'} to {'comp' if dst is comp else 'normal'}"
            times[key] = round(size / statistics.median(ts) / 1e6)
        out.append({"test": "copy", "x": name, **times})
        print(out[-1], flush=True)
    (ROOT / "results" / "compress_explore.json").write_text(json.dumps({"gpu": torch.cuda.get_device_name(0), "rows": out}, indent=1))


if __name__ == "__main__":
    main()
