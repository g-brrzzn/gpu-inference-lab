"""Is the memory compression of F49 and F52 of use to programs that do not know about it?

Three programs read the same data from normal and from compressible memory, taking turns:
  scan     counts the values of a sorted list of 32-bit ids that lie in a range (a Triton kernel)
  library  sparse matrix times vector with torch.mv, which calls NVIDIA's cuSPARSE, unchanged
  rows     the same product for rows of exactly 32 entries (a Triton kernel)
The rival for scan and rows packs the ids in software: one 32-bit base per 32 ids and offsets of
8 bits where they fit, otherwise 16, in normal memory.

Matrices: 2 million rows, about 32 entries each, columns within a window around the diagonal. Values are random, or
all equal to one as in an unweighted graph. "uneven" rows have 16 to 48 entries.

Usage: python bench/compress_use.py     (about 1 minute of GPU). Writes results/compress_use.json.
"""

from __future__ import annotations

import json
import statistics
import sys
import warnings
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.compress_probe import buffer, release, write  # noqa: E402
from engine.models import ROOT  # noqa: E402

ROWS, K, ROUNDS, B = 1 << 21, 32, 14, 4096
warnings.filterwarnings("ignore", message="Sparse CSR")


@triton.jit
def _count(X, OUT, lo, hi, B: tl.constexpr):
    x = tl.load(X + tl.program_id(0) * B + tl.arange(0, B))
    tl.store(OUT + tl.program_id(0), tl.sum(((x >= lo) & (x < hi)).to(tl.int32), axis=0))


@triton.jit
def _count_packed(BASE, OFF, OUT, lo, hi, B: tl.constexpr, K: tl.constexpr):
    i = tl.program_id(0) * B
    base = tl.load(BASE + i // K + tl.arange(0, B // K))[:, None]
    x = base + tl.load(OFF + i + tl.arange(0, B // K)[:, None] * K + tl.arange(0, K)[None, :]).to(tl.int32)
    tl.store(OUT + tl.program_id(0), tl.sum(((x >= lo) & (x < hi)).to(tl.int32)))


@triton.jit
def _rows(COL, VAL, X, Y, R: tl.constexpr, K: tl.constexpr):
    r = tl.program_id(0) * R + tl.arange(0, R)
    i = r[:, None] * K + tl.arange(0, K)[None, :]
    tl.store(Y + r, tl.sum(tl.load(VAL + i) * tl.load(X + tl.load(COL + i)), axis=1))


@triton.jit
def _rows_packed(BASE, OFF, VAL, X, Y, R: tl.constexpr, K: tl.constexpr):
    r = tl.program_id(0) * R + tl.arange(0, R)
    i = r[:, None] * K + tl.arange(0, K)[None, :]
    c = tl.load(BASE + r)[:, None] + tl.load(OFF + i).to(tl.int32)
    tl.store(Y + r, tl.sum(tl.load(VAL + i) * tl.load(X + c), axis=1))


def ms(fn):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    fn()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)


def race(ways):
    """Median ms of each way, taking turns; the first 4 rounds do not count."""
    t = {k: [] for k in ways}
    for _ in range(ROUNDS):
        for k, fn in ways.items():
            t[k].append(ms(fn))
    return {k: statistics.median(v[4:]) for k, v in t.items()}


def pair(x):
    """The data in normal and in compressible memory, both written by a GPU copy."""
    out = []
    w = x.contiguous().view(-1).view(torch.int32)
    size = -(-4 * w.numel() // (2 << 20)) * (2 << 20)
    for compressible in (False, True):
        b = buffer(size, compressible)[: w.numel()]
        write("gpu copy", w, b, None)
        out.append(b.view(x.dtype))
    return out


def pack(blocks):
    """(bits, bases, offsets) with the narrowest of 8 and 16 bits that fits, or None."""
    d = blocks - blocks[:, :1]
    for bits, kind in ((8, torch.uint8), (16, torch.int16)):
        if int(d.min()) >= 0 and int(d.max()) < (256 if bits == 8 else 1 << 15):
            return bits, blocks[:, 0].clone(), d.to(kind).view(-1)
    return None


def main():
    torch.zeros(1, device="cuda")
    g = torch.Generator("cuda").manual_seed(0)
    n, rows = ROWS * K, []
    warm = torch.zeros(1 << 28, dtype=torch.int8, device="cuda")
    for _ in range(300):
        warm.sum()
    del warm

    def report(row, t, base):
        rows.append({**row, "ms": {k: round(v, 3) for k, v in t.items()}, "gain": {k: round(t[base] / v, 2) for k, v in t.items() if k != base}})
        print(rows[-1], flush=True)
    for gap in (2, 32, 120, 1000):
        ids = torch.randint(0, 2 * gap + 1, (n // 2**20, 2**20), device="cuda", generator=g)  # many sorted lists of 1M ids
        ids = torch.cumsum(ids, 1).to(torch.int32).view(-1)
        torch.cuda.empty_cache()
        normal, comp = pair(ids)
        out, lo, hi = torch.empty(n // B, dtype=torch.int32, device="cuda"), 1000, 2**30
        ways = {"normal": lambda: _count[(n // B,)](normal, out, lo, hi, B=B), "compressible": lambda: _count[(n // B,)](comp, out, lo, hi, B=B)}
        check = {}
        bits = 0
        if (packed := pack(ids.view(-1, K))) is not None:
            bits, base, off = packed
            ways["packed in software"] = lambda: _count_packed[(n // B,)](base, off, out, lo, hi, B=B, K=K)
        for k, fn in ways.items():
            fn()
            check[k] = int(out.sum())
        assert len(set(check.values())) == 1, check
        report({"program": "scan", "mean_gap": gap, "packed_bits": bits}, race(ways), "normal")
        ways = packed = base = off = ids = normal = comp = None
        release()
        torch.cuda.empty_cache()
    x = torch.rand(ROWS, device="cuda", generator=g)
    for window, kind, uneven in ((1000, "random", False), (3000, "random", False), (20000, "random", False), (1000, "ones", False),
                                 (3000, "ones", False), (3000, "ones", True)):
        size = torch.randint(16, 49, (ROWS,), device="cuda", generator=g) if uneven else torch.full((ROWS,), K, device="cuda")
        crow = torch.zeros(ROWS + 1, dtype=torch.int64, device="cuda")
        crow[1:] = torch.cumsum(size, 0)
        nnz = int(crow[-1])
        # sorted, distinct columns: gaps of at least 1 within each row, starting near the diagonal
        gaps = torch.randint(1, max(2, 2 * window // 33), (nnz,), device="cuda", generator=g)
        run = torch.cumsum(gaps, 0)
        row = torch.repeat_interleave(torch.arange(ROWS, device="cuda"), size)
        col = run - run[crow[row]] + torch.clamp(row - window // 2, min=0)
        over = torch.clamp(col[crow[1:] - 1] - (ROWS - 1), min=0)  # shift rows that stick out at the end
        col = (col - over[row]).to(torch.int32)
        del gaps, run, row, over
        val = torch.ones(nnz, device="cuda") if kind == "ones" else torch.rand(nnz, device="cuda", generator=g)
        torch.cuda.empty_cache()
        (c0, c1), (v0, v1), crow = pair(col), pair(val), crow.to(torch.int32)
        m = [torch.sparse_csr_tensor(crow, c, v, (ROWS, ROWS), check_invariants=False) for c, v in ((c0, v0), (c1, v1))]
        a, b = torch.mv(m[0], x), torch.mv(m[1], x)
        assert torch.equal(a, b) or torch.allclose(a, b, rtol=1e-4)
        row = {"window": window, "values": kind, "uneven_rows": uneven, "entries": nnz}
        report({"program": "library", **row}, race({"normal": lambda: torch.mv(m[0], x), "compressible": lambda: torch.mv(m[1], x)}), "normal")
        if not uneven:
            y, grid = torch.empty(ROWS, device="cuda"), (ROWS // 64,)
            ways = {"normal": lambda: _rows[grid](c0, v0, x, y, R=64, K=K), "compressible": lambda: _rows[grid](c1, v1, x, y, R=64, K=K)}
            bits = 0
            if (packed := pack(col.view(-1, K))) is not None:
                bits, base, off = packed
                ways["packed in software"] = lambda: _rows_packed[grid](base, off, v0, x, y, R=64, K=K)
            for fn in ways.values():
                fn()
                assert torch.allclose(y, a, rtol=1e-4)
            report({"program": "rows", "packed_bits": bits, **row}, race(ways), "normal")
            ways = packed = base = off = None
        col = val = m = a = b = c0 = c1 = v0 = v1 = None
        release()
        torch.cuda.empty_cache()
        assert torch.cuda.mem_get_info()[0] > 4e9, "memory was not freed"
    return rows


if __name__ == "__main__":
    (ROOT / "results" / "compress_use.json").write_text(json.dumps({"gpu": torch.cuda.get_device_name(0), "rows": main()}, indent=1))
