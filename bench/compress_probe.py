"""Does compute data compression (compressible CUDA memory) read faster on this GPU, and for which data?

The driver compresses a block when its data allow it. The size in memory stays the same; only the traffic can
shrink. Decoding at batch 1 is bound by reading the weights, so any gain on weights would be a gain in speed.

The same data are read from a normal buffer and from a compressible one. The compressible one is written in three ways:
by a kernel, by a copy on the GPU (cuMemcpyDtoD) and by a copy from the host (cuMemcpyHtoD). Before each way random
data are written over it. Patterns: constants, zeros in blocks or words, small integers, and real weights of
Qwen2.5-0.5B in several layouts.

Usage: python bench/compress_probe.py     (about 30 s of GPU). Writes results/compress_probe.json.
"""

from __future__ import annotations

import ctypes as C
import json
import statistics
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.models import ROOT, model_dir  # noqa: E402

MIB, ROUNDS, BLOCK = 256, 12, 8192


class Prop(C.Structure):  # CUmemAllocationProp
    _fields_ = [("type", C.c_int), ("handle_types", C.c_int), ("loc_type", C.c_int), ("loc_id", C.c_int), ("win32", C.c_void_p),
                ("compression", C.c_ubyte), ("rdma", C.c_ubyte), ("usage", C.c_ushort), ("reserved", C.c_ubyte * 4)]


def release():
    """Frees every buffer made so far; no tensor over them may be used afterwards."""
    cu = C.WinDLL("nvcuda.dll")
    torch.cuda.synchronize()
    for _, _, ptr, h, size in KEEP:
        assert cu.cuMemUnmap(ptr, size) == 0 and cu.cuMemAddressFree(ptr, size) == 0 and cu.cuMemRelease(h) == 0
    KEEP.clear()


class Access(C.Structure):  # CUmemAccessDesc
    _fields_ = [("loc_type", C.c_int), ("loc_id", C.c_int), ("flags", C.c_int)]


class DLTensor(C.Structure):
    _fields_ = [("data", C.c_void_p), ("device_type", C.c_int), ("device_id", C.c_int), ("ndim", C.c_int), ("code", C.c_uint8),
                ("bits", C.c_uint8), ("lanes", C.c_uint16), ("shape", C.POINTER(C.c_int64)), ("strides", C.POINTER(C.c_int64)),
                ("offset", C.c_uint64)]


class DLManaged(C.Structure):
    _fields_ = [("t", DLTensor), ("ctx", C.c_void_p), ("deleter", C.c_void_p)]


KEEP = []


def buffer(n_bytes: int, compressible: bool) -> torch.Tensor:
    """An int32 tensor over its own mapping of virtual memory; lives until release() or the end of the process."""
    cu = C.WinDLL("nvcuda.dll")

    def call(name, *a):
        r = getattr(cu, name)(*a)
        assert r == 0, f"{name} returned {r}"
    p, h, ptr, size = Prop(1, 0, 1, 0, None, int(compressible)), C.c_ulonglong(), C.c_ulonglong(), C.c_size_t(n_bytes)
    call("cuMemCreate", C.byref(h), size, C.byref(p), C.c_ulonglong(0))
    got = Prop()
    call("cuMemGetAllocationPropertiesFromHandle", C.byref(got), h)
    assert got.compression == int(compressible), "compression not granted"
    call("cuMemAddressReserve", C.byref(ptr), size, C.c_size_t(0), C.c_ulonglong(0), C.c_ulonglong(0))
    call("cuMemMap", ptr, size, C.c_size_t(0), h, C.c_ulonglong(0))
    call("cuMemSetAccess", ptr, size, C.byref(Access(1, 0, 3)), C.c_size_t(1))
    shape = (C.c_int64 * 1)(n_bytes // 4)
    m = DLManaged(DLTensor(ptr.value, 2, 0, 1, 0, 32, 1, shape, None, 0), None, None)
    KEEP.append((shape, m, ptr, h, size))
    new = C.pythonapi.PyCapsule_New
    new.restype, new.argtypes = C.py_object, [C.c_void_p, C.c_char_p, C.c_void_p]
    return torch.utils.dlpack.from_dlpack(new(C.addressof(m), b"dltensor", None))


@triton.jit
def _read_kernel(X, OUT, B: tl.constexpr):
    i = tl.program_id(0) * B
    s = tl.zeros([B // 8], tl.int32)
    for k in range(8):
        s += tl.load(X + i + k * (B // 8) + tl.arange(0, B // 8))
    tl.store(OUT + tl.program_id(0) % 64, tl.sum(s, axis=0))


@triton.jit
def _write_kernel(X, Y, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    tl.store(Y + i, tl.load(X + i))


def read_ms(x, out):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    _read_kernel[(x.numel() // BLOCK,)](x, out, B=BLOCK)
    b.record()
    b.synchronize()
    return a.elapsed_time(b)


def write(way, x, y, host):
    cu = C.WinDLL("nvcuda.dll")
    size = C.c_size_t(4 * x.numel())
    if way == "kernel":
        _write_kernel[(x.numel() // 1024,)](x, y, B=1024)
    elif way == "gpu copy":
        assert cu.cuMemcpyDtoD_v2(C.c_ulonglong(y.data_ptr()), C.c_ulonglong(x.data_ptr()), size) == 0
    else:
        host.copy_(x)
        assert cu.cuMemcpyHtoD_v2(C.c_ulonglong(y.data_ptr()), C.c_void_p(host.data_ptr()), size) == 0
    torch.cuda.synchronize()


def fill(raw: torch.Tensor, n: int) -> torch.Tensor:
    """Bytes of raw repeated to n int32 words."""
    w = raw.contiguous().view(-1).view(torch.uint8)
    w = w[: w.numel() // 4 * 4].view(torch.int32)
    return w.repeat(n // w.numel() + 1)[:n]


def patterns(n):
    g = torch.Generator("cuda").manual_seed(0)

    def words(lo, hi):
        return torch.randint(lo, hi, (n,), dtype=torch.int32, device="cuda", generator=g)

    def small_bytes(bits):
        half = 1 << (bits - 1)
        return torch.randint(-half, half, (n * 4,), dtype=torch.int8, device="cuda", generator=g).view(torch.int32)
    yield "zeros", torch.zeros(n, dtype=torch.int32, device="cuda")
    yield "one constant", torch.full((n,), 0x01010101, dtype=torch.int32, device="cuda")
    at = torch.arange(n, dtype=torch.int32, device="cuda")
    yield "counting up, 32-bit", at
    yield "zero and random blocks of 256 bytes", torch.where((at // 64) % 2 == 0, 0, words(-2**31, 2**31 - 1))
    yield "random words", words(-2**31, 2**31 - 1)
    for share in (50, 75, 90):
        yield f"{share}% zero words", words(-2**31, 2**31 - 1) * (words(0, 100) >= share)
    for bits in (16, 8):
        yield f"{bits}-bit integers in 32-bit words", words(0, 1 << bits)
    for bits in (6, 4, 2):
        yield f"{bits}-bit integers in bytes", small_bytes(bits)
    with safe_open(model_dir("Qwen2.5-0.5B-Instruct") / "model.safetensors", "pt", device="cuda") as f:
        w = torch.cat([f.get_tensor(f"model.layers.{i}.mlp.down_proj.weight").view(-1) for i in range(24)])
    yield "real weights, BF16", fill(w, n)
    yield "real weights, FP16", fill(w.half(), n)
    b = w.view(torch.uint8).view(-1, 2)
    block = b[: b.shape[0] // 256 * 256].view(-1, 256, 2).transpose(1, 2)  # 256 low bytes, then 256 high bytes
    yield "real weights, BF16, high and low bytes apart", fill(block, n)
    group = w.float()[: w.numel() // 128 * 128].view(-1, 128)
    for bits in (8, 4):
        top = (1 << (bits - 1)) - 1
        q = torch.round(group / group.abs().amax(1, keepdim=True) * top).to(torch.int8)
        yield f"real weights, INT{bits} in bytes", fill(q, n)
    lo = q.view(-1, 2)
    yield "real weights, INT4 packed", fill(((lo[:, 0] & 15) | (lo[:, 1] << 4)).to(torch.int8), n)


def main():
    torch.zeros(1, device="cuda")  # creates the CUDA context that the driver calls below use
    n_bytes = MIB << 20
    plain, comp = buffer(n_bytes, False), buffer(n_bytes, True)
    n = n_bytes // 4
    out, host = torch.zeros(64, dtype=torch.int32, device="cuda"), torch.empty(n, dtype=torch.int32).pin_memory()
    noise = torch.randint(-2**31, 2**31 - 1, (n,), dtype=torch.int32, device="cuda")
    for _ in range(900):  # clock ramp-up
        read_ms(plain, out)

    def speed(y):
        return round(n_bytes / statistics.median(read_ms(y, out) for _ in range(ROUNDS)) / 1e6)
    rows = []
    for name, x in patterns(n):
        write("kernel", x, plain, host)
        row = {"data": name, "normal": speed(plain)}
        for way in ("kernel", "gpu copy", "host copy"):
            write("kernel", noise, comp, host)
            write(way, x, comp, host)
            assert torch.equal(comp[::4099], x[::4099])
            row[way] = speed(comp)
        rows.append(row)
        print(f"{name:46s}" + "".join(f"{row[k]:>11}" for k in ("normal", "kernel", "gpu copy", "host copy")), flush=True)
        del x
    (ROOT / "results" / "compress_probe.json").write_text(json.dumps({"gpu": torch.cuda.get_device_name(0), "buffer_MiB": MIB, "unit": "GB/s", "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
