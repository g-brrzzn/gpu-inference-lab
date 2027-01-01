"""A model of the memory compression of F52, and its test on kinds of data it has not seen (docs/PROTOCOL7.md).

Every block of 128 bytes is 32 words of 4 bytes, seen as rows of 4 words. Each byte is compared with the same byte 4 words
before (first row: 1 word before), modulo 256. A block falls into the best class that one of these allows:
  widths   the bits that the largest difference of each byte lane needs, summed over the 4 lanes:   up to 6 -> 4:1, up to 14 -> 2:1
           (4:1 only up to 5 if the top byte varies)
  words    nonzero words of the data:                                                                up to 6 -> 4:1, up to 14 -> 2:1
  bytes    nonzero bytes of the data:                                                                up to 15 -> 4:1, up to 47 -> 2:1
  repeats  words that differ from the one 4 before, plus the nonzero words 1 to 3:                    up to 6 -> 4:1, up to 9 -> 2:1
           (for 4:1 a word inside a 4 x 4 square, not on its edge, counts 3 times)
  zeros    both blocks of a pair of 256 bytes are zero -> 8:1
The speed follows from the shares of the classes: time = sum of share / speed of the class.

Usage: python bench/compress_predict.py --known      (GPU, classifies the probes of compress_explore.py and compares)
       python bench/compress_predict.py --predict    (classifies the new data, measures nothing)
       python bench/compress_predict.py --test       (GPU, measures the new data and judges)
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import wave
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.compress_explore import MIB, measure, probes, setup  # noqa: E402
from bench.compress_probe import fill  # noqa: E402
from engine.models import ROOT, model_dir  # noqa: E402

RES = ROOT / "results"
INSIDE = [r * 4 + c - 4 for r in (1, 2, 5, 6) for c in (1, 2)]  # of the words 4 to 31
SPEED = {1: 1.0, 2: 1.69, 4: 2.56, 8: 5.2}  # against normal memory, fitted by --known


def width(d):
    """Bits of a signed number that holds every value in d (last axis), 0 if all are zero. d: int16 in -128..127."""
    top = torch.where(d < 0, -d - 1, d).amax(-1)
    bits = torch.zeros_like(top)
    for b in range(8):
        bits += top >= (1 << b)
    return torch.where((d != 0).any(-1), bits + 1, 0)


def classes(x):
    """Class (1, 2, 4 or 8) of every 128-byte block of x."""
    w = x.contiguous().view(torch.int32).view(-1, 32)
    by = w.view(torch.uint8).view(-1, 32, 4).to(torch.int16)
    d = torch.cat([by[:, 1:4] - by[:, :3], by[:, 4:] - by[:, :-4]], 1)
    lanes = width(((d + 128) % 256 - 128).transpose(1, 2))  # [blocks, 4]
    bits, words, n_bytes = lanes.sum(1), (w != 0).sum(1), (by != 0).sum((1, 2))
    changed = w[:, 4:] != w[:, :-4]
    repeats = changed.sum(1) + (w[:, 1:4] != 0).sum(1)
    inside = changed[:, INSIDE].sum(1)
    four = (bits <= torch.where(lanes[:, 3] > 0, 5, 6)) | (words <= 6) | (n_bytes <= 15) | (repeats + 2 * inside <= 6)
    two = (bits <= 14) | (words <= 14) | (n_bytes <= 47) | (repeats <= 9)
    out = torch.where(four, 4, torch.where(two, 2, 1))
    zero = (words == 0).view(-1, 2).all(1).repeat_interleave(2)
    return torch.where(zero, 8, out)


def predict(x):
    """(speed against normal memory, share of each class)"""
    c = torch.cat([classes(part) for part in x.contiguous().view(torch.int32).split(1 << 23)])
    share = {k: (c == k).double().mean().item() for k in SPEED}
    return round(1 / sum(s / SPEED[k] for k, s in share.items()), 3), {k: round(s, 3) for k, s in share.items()}


def known():
    seen = {(r["test"], str(r["x"])): r["ratio"] for r in json.loads((RES / "compress_explore.json").read_text())["rows"] if "ratio" in r}
    err, rows = [], []
    for kind, x, d in probes((MIB << 20) // 4):
        p, share = predict(d)
        got = seen[kind, str(x)]
        err.append(abs(p / got - 1))
        rows.append(([share[k] for k in SPEED], 1 / got))
        print(f"{kind:28s} {x!s:10s} measured {got:5.2f} predicted {p:5.2f} {100 * (p / got - 1):+6.1f}% {'  <---' if err[-1] > 0.12 else ''} {share if err[-1] > 0.12 else ''}", flush=True)
    print(f"{len(err)} probes: mean error {100 * statistics.mean(err):.1f}%, {sum(e > 0.12 for e in err)} above 12%")
    a, b = (torch.tensor(x, dtype=torch.float64) for x in zip(*rows))  # best speed of each class, by relative error
    fit = torch.linalg.lstsq(a / b[:, None], torch.ones_like(b)[:, None]).solution.view(-1)
    print("speeds that fit best:", {k: round(1 / v, 3) for k, v in zip(SPEED, fit.tolist())})


def old_rule(x):
    """What F52 alone predicts: 32-bit words within 2^5 of each other in a block -> 4:1, within 2^13 -> 2:1, zeros -> 8:1."""
    time = n = 0
    for part in x.contiguous().view(torch.int32).split(1 << 23):
        w = part.view(-1, 32).long()
        span = w.amax(1) - w.amin(1)
        c = torch.where((w == 0).all(1), 8, torch.where(span < 32, 4, torch.where(span < 8192, 2, 1)))
        time += sum((c == k).sum().item() / v for k, v in SPEED.items())
        n += c.numel()
    return round(n / time, 3)


def new_data(n):
    """(name, real or made, n words) of data that no probe has used. Real data are repeated to fill the buffer."""
    g = torch.Generator("cuda").manual_seed(77)
    windows = Path("C:/Windows")

    def whole(t):
        """Cut to pairs of blocks, so that every repetition starts at a new pair."""
        b = t.contiguous().view(-1).view(torch.uint8)
        return fill(b[: b.numel() // 256 * 256], n)

    def rand(size):
        return torch.rand(size, device="cuda", generator=g)

    def gaps(size, mean):
        return (-torch.log1p(-rand(size).double()) * mean).long() + 1
    raw = (ROOT / ".cache" / "data" / "wiki.test.raw").read_text(encoding="utf-8")
    ids = torch.tensor(AutoTokenizer.from_pretrained(model_dir("Qwen2.5-0.5B-Instruct"))(raw).input_ids, device="cuda")
    for name, code in (("text, UTF-8", "utf-8"), ("text, UTF-16", "utf-16-le"), ("text, UTF-32", "utf-32-le")):
        yield name, "real", whole(torch.frombuffer(bytearray(raw.encode(code)), dtype=torch.uint8).cuda())
    yield "token ids, int32", "real", whole(ids.int())
    yield "token ids, int64", "real", whole(ids)
    batch = ids[: ids.numel() // 512 * 512].view(-1, 512).clone()
    batch[torch.arange(512, device="cuda") >= (rand(batch.shape[0]) * 512).view(-1, 1)] = 0
    yield "token ids, int64, padded with zeros", "real", whole(batch)
    with wave.open(str(windows / "Media" / "Ring05.wav")) as f:
        assert f.getsampwidth() == 2 and f.getnchannels() == 2
        sound = torch.frombuffer(bytearray(f.readframes(f.getnframes())), dtype=torch.int16).cuda()
    yield "sound, 16-bit stereo", "real", whole(sound)
    yield "sound, float32 stereo", "real", whole(sound.float() / 32768)
    photo = Image.open(windows / "Web" / "Wallpaper" / "Windows" / "img0.jpg")
    for name, mode in (("photo, RGBA", "RGBA"), ("photo, RGB", "RGB"), ("photo, grey", "L")):
        yield name, "real", whole(torch.from_numpy(np.array(photo.convert(mode))).cuda())
    yield "photo, float32 grey", "real", whole(torch.from_numpy(np.array(photo.convert("L"))).cuda().float() / 255)
    with safe_open(model_dir("Qwen2.5-0.5B-Instruct") / "model.safetensors", "pt", device="cuda") as f:
        w = f.get_tensor("model.layers.3.mlp.down_proj.weight")
    yield "model weights, FP16 stored as FP32", "real", whole(w.half().float())
    yield "model weights, 90% set to zero, FP16", "real", whole(torch.where(w.float().abs() < w.float().abs().view(-1)[:1000000].quantile(0.9), 0, w.float()).half())
    yield "sorted ids, int64, mean gap 50", "made", gaps(n // 2, 50).cumsum(0).view(torch.int32)
    yield "times in ms, int64, mean gap 1000", "made", (gaps(n // 2, 1000).cumsum(0) + 1_790_000_000_000).view(torch.int32)
    yield "row starts of a sparse matrix, int32, 20 per row", "made", gaps(n, 20).cumsum(0).int()
    yield "positions 0, 1, 2, ..., int64", "made", torch.arange(n // 2, device="cuda").view(torch.int32)
    src = (torch.arange(n // 2, device="cuda") // 15).int()
    yield "edges of a graph, pairs of int32", "made", torch.stack([src, (rand(n // 2) * 1_000_000).int()], 1)
    yield "mask in bytes, 3% set", "made", (rand(4 * n) < 0.03).to(torch.uint8).view(torch.int32)
    yield "mask in bytes, 10% set", "made", (rand(4 * n) < 0.10).to(torch.uint8).view(torch.int32)
    yield "mask in bytes, 50% set", "made", (rand(4 * n) < 0.50).to(torch.uint8).view(torch.int32)
    yield "labels 0 to 9, int64", "made", (rand(n // 2) * 10).long().view(torch.int32)
    yield "labels 0 to 9, float32", "made", (rand(n) * 10).floor()
    yield "positive part of normal numbers, FP16", "made", torch.randn(2 * n, device="cuda", generator=g).half().clamp_min(0).view(torch.int32)
    yield "slow sine, float32", "made", torch.sin(torch.arange(n, device="cuda").double() * 1e-4).float()


def foresee():
    rows = []
    for name, kind, d in new_data((MIB << 20) // 4):
        p, share = predict(d)
        rows.append({"data": name, "kind": kind, "predicted": p, "old_rule": old_rule(d), "share": share})
        print(f"{name:50s} {p:5.2f}  old rule {rows[-1]['old_rule']:5.2f}  {share}", flush=True)
    return rows


def test():
    frozen = json.loads((RES / "compress_predictions.json").read_text())
    n, comp, plain, sink, noise = setup()
    rows = []
    for (name, _, d), r in zip(new_data(n), frozen, strict=True):
        assert name == r["data"] and predict(d)[0] == r["predicted"], f"{name}: not the data of the prediction"
        ratio, speed = measure(comp, plain, sink, noise, d, 20)
        rows.append({**r, "measured": ratio, "GBps": speed, "error_%": round(100 * (r["predicted"] / ratio - 1), 1),
                     "old_error_%": round(100 * (r["old_rule"] / ratio - 1), 1)})
        print(f"{name:50s} measured {ratio:5.2f} predicted {r['predicted']:5.2f} ({rows[-1]['error_%']:+.1f}%)  old rule {r['old_rule']:5.2f}", flush=True)
    new, old = ([abs(r[k]) for r in rows] for k in ("error_%", "old_error_%"))
    near = sum(e <= 15 for e in new)
    out = {"gpu": torch.cuda.get_device_name(0), "sets": len(rows), "within_15%": near, "old_within_15%": sum(e <= 15 for e in old),
           "mean_error_%": round(statistics.mean(new), 1), "old_mean_error_%": round(statistics.mean(old), 1)}
    out["verdict"] = "the model holds" if near >= 0.8 * len(rows) and statistics.mean(new) <= statistics.mean(old) / 2 else "the model fails"
    print(json.dumps(out, indent=1))
    (RES / "compress_predict_test.json").write_text(json.dumps({**out, "rows": rows}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for way in ("known", "predict", "test"):
        ap.add_argument(f"--{way}", action="store_true")
    args = ap.parse_args()
    if args.known:
        known()
    elif args.predict:
        (RES / "compress_predictions.json").write_text(json.dumps(foresee(), indent=1))
    elif args.test:
        test()
    else:
        ap.error("--known, --predict or --test is needed")
