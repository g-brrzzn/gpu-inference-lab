# gpu-inference-lab

**What is confirmed, exploratory or rejected:** [docs/CLAIMS.md](docs/CLAIMS.md).
**What comes next and why:** [docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md).

**Reports:**

- [docs/STUDY.md](docs/STUDY.md): where the time of one token goes, and a small engine that is faster than llama.cpp on three small models
  (figures: `bench/plots.py`; the same text as a page: `docs/study_page/index.html`, served beside `docs/figures/` as `figures/`).
- [docs/PAPER.md](docs/PAPER.md): a larger model, a draft model or a vote within a time limit, in five tests with rules fixed beforehand.
- [docs/CARD.md](docs/CARD.md): memory compression on an RTX 3070 Ti, and a remedy for clocks that drop under llama-server
  ([scripts/keep_clocks.py](scripts/keep_clocks.py)).

How close can batch-1 LLM decoding get to the hardware limit on a consumer GPU?

Generating one token at a time is bound by how fast the weights stream out of VRAM, so
there is a hard ceiling: `tokens/s <= bandwidth / bytes read per token`. This project
measures how far existing runtimes are from that ceiling on an RTX 3070 Ti (8 GB) and
builds a small, model-specific engine to close the gap.

## Current results

Qwen2.5-0.5B-Instruct, RTX 3070 Ti, Windows 11. Details in [docs/FINDINGS.md](docs/FINDINGS.md).

| Runtime | Weights | tok/s | Roofline tok/s | % of roofline | WikiText-2 PPL |
|---|---|---|---|---|---|
| transformers (eager, SDPA) | FP16 | 50.5 | 569 | 8.9 | 13.787 |
| llama.cpp b13554, flash attn | FP16 | 333-335 | 569 | 59 | 13.789 |
| this engine, PyTorch ops + CUDA graph | FP16 | 291-311 | 569 | 51-55 | 13.786 |
| this engine, torch.compile | FP16 | 321-353 | 569 | 56-62 | - |
| **this engine, Triton kernels** | FP16 | **497-502** | 569 | **87-88** | 13.785 |
| ExLlamaV3 1.7.5 | EXL3 8.0 bpw | 408-414 | ~1120 | 36-37 | 13.785 |
| ExLlamaV3 1.7.5 | EXL3 4.0 bpw | 450-452 | - | - | 14.080 |
| llama.cpp b13554, flash attn | Q8_0 | 555-559 | 1070 | 52 | 13.835 |
| llama.cpp b13554, flash attn | Q4_K_M | 575-584 | ~1430 | 40-41 | 14.063 |
| **this engine, Triton kernels** | INT8, group 128 | **787-790** | ~1120 | **70** | **13.785** |

llama.cpp, ExLlamaV3 and Triton-engine ranges span the rounds of one back-to-back run
(`scripts/compare_quant.ps1`, FINDINGS F21, rerun in F23; the PyTorch-ops, torch.compile and
transformers rows are earlier runs, F4/F12/F14); GPU clocks drift between runs on this
machine, so only numbers from the same run are compared. Head to head: **Triton engine
FP16 1.49-1.50x llama.cpp FP16** with the same greedy tokens as transformers (up to an
exact FP16 tie), and **engine INT8 1.41-1.42x llama.cpp Q8_0, 1.35-1.37x Q4_K_M and
1.9x ExLlamaV3 8.0 bpw**, at FP16 quality. These ratios hold for this 0.5B model on
this GPU; docs/RELATED_WORK.md explains why they should not be expected to carry over
unchanged to larger models or faster GPUs.

Perplexity: WikiText-2 test, llama-perplexity protocol, lower is better (F16, F20, F21).

### Second model: Qwen2.5-1.5B-Instruct (F23)

Same engine, no code change (`--model`), GEMV configs swept for the new shapes; one
back-to-back run of 3 rounds (rerun after the memory fixes of F25):

| Runtime | Weights | tok/s | % of roofline | WikiText-2 PPL |
|---|---|---|---|---|
| llama.cpp b13554, flash attn | FP16 | 138-139 | 76 | 9.026 |
| **this engine, Triton kernels** | FP16 | **172.6-172.7** | **95** | 9.022 |
| ExLlamaV3 1.7.5 | EXL3 8.0 bpw | 137-172 | - | 9.017 |
| ExLlamaV3 1.7.5 | EXL3 4.0 bpw | 237-261 | - | 9.143 |
| llama.cpp b13554, flash attn | Q8_0 | 215-249 | 63-73 | 9.034 |
| llama.cpp b13554, flash attn | Q4_K_M | 344-347 | ~60 | 9.482 |
| **this engine, Triton kernels** | INT8, group 128 | **311.6-311.8** | **87** | **9.028** |

Engine INT8 1.25-1.45x llama.cpp Q8_0; FP16 1.24-1.25x llama.cpp F16 (smaller than at
0.5B, as expected); Q4_K_M is ~10% faster than engine INT8 at clearly worse
perplexity, so an INT4 path is the next step for speed.

### Long context (F25)

Decode after D tokens already in the KV cache, engine / llama.cpp:

| D | 0.5B FP16 | 0.5B INT8 vs Q8_0 | 1.5B FP16 | 1.5B INT8 vs Q8_0 |
|---|---|---|---|---|
| 512 | 1.48x | 1.47x | 1.35x | 1.57x |
| 8192 | 1.45x | 1.43x | 1.33x | 1.19x |
| 32768 | 1.37x | 1.26x | 1.81x | 1.28x |

Before F25's attention fix the lead was gone past ~8k tokens (0.43x at 32k, INT8
0.5B): the decode attention merged one partial state per 64 positions serially.

### Second family: Llama-3.2-1B-Instruct (F26)

| Runtime | Weights | tok/s | % of roofline | WikiText-2 PPL |
|---|---|---|---|---|
| llama.cpp b13554, flash attn | FP16 | 169-197 | 75-87 | 14.172 |
| **this engine, Triton kernels** | FP16 | **200-211** | **88-92** | 14.162 |
| llama.cpp b13554, flash attn | Q8_0 | 328-339 | 77-80 | 14.177 |
| llama.cpp b13554, flash attn | Q4_K_M | 456-481 | ~66-69 | 14.674 |
| **this engine, Triton kernels** | INT8, group 128 | **386-405** | **86-90** | 14.187 |

A smaller lead than on Qwen: llama.cpp's kernels are efficient at hidden size 2048.

### Speculative decoding on the GPU (F27-F29)

At batch 1, checking 8-16 tokens costs about one weight read (F27). Qwen2.5-0.5B drafts
4 tokens, Qwen2.5-1.5B checks them in one pass, and the whole round is one CUDA graph:

| Qwen2.5-1.5B, 8 chat prompts, INT8 | tok/s |
|---|---|
| llama.cpp (llama-server), no speculation | 202 |
| llama.cpp, same draft model | 113-139 |
| engine, plain decode | 310 |
| **engine, speculative (k = 4)** | **400** (code, math, rewrite: 415-481) |

Same output as plain decoding up to near-tie flips. `bench/spec_decode.py`.

### Parallel answers at batch-1 cost (F30)

Sixteen sampled answers decode together for 1.5x the step time of one; majority vote on
GSM8K (300 problems):

| Model | 1 answer | vote of 4 | vote of 16 |
|---|---|---|---|
| Qwen2.5-1.5B INT8 | 72.7% (1.1 s) | 80.0% (1.4 s) | 85.3% (1.9-2.2 s) |
| Qwen2.5-3B INT8 | 87.0% (2.1-2.3 s) | 91.0% (2.7 s) | 93.0% (3.7-3.8 s) |

![Accuracy vs time](docs/figures/votes.svg)

Stopping as soon as 3 of 8 answers agree, on problems not used to choose the rule (F31):
Qwen2.5-1.5B 75.2% -> 80.8% for 1.30x the time of one answer, Qwen2.5-3B 84.8% -> 89.2%
for 1.20x (standard errors about 2 points).

With the answers also drafting for each other (n-gram lookup in the other answers, no
draft model; F32), the same stopped vote of 8 takes about the time of one plain answer:

| Model | 1 answer, plain decoding | stopped vote of 8 |
|---|---|---|
| Qwen2.5-1.5B INT8 (500 problems) | 75.2%, 1.07 s | **82.2%, 1.10 s** |
| Qwen2.5-3B INT8 (250 problems) | 84.8%, 2.08 s | **89.2%, 1.93 s** |

**Those times are against plain decoding.** In a test with rules fixed in advance on 250
unused problems ([docs/PROTOCOL.md](docs/PROTOCOL.md), F35), against one answer sped up
by a 0.5B draft model, the 1.5B vote is more accurate (79.2% vs 71.6%, p = 0.0009) and
takes 1.43x the time (1.11 s vs 0.78 s).

A second test with rules fixed in advance ([docs/PROTOCOL2.md](docs/PROTOCOL2.md), F37), on
ARC-Challenge: voting lifts the 1.5B from 69.8% to 76.0%, but a 3B with a draft model gets
83.7% against 77.1% for the voting 1.5B, for 1.40x the time.

Against Qwen2.5-7B Q4_K_M answering once in llama.cpp, on 100 of these problems (F34): 7B
93% in 3.0-4.2 s, 3B vote 90% in 1.9 s, 1.5B vote 88% in 1.1 s; the accuracy differences
are within the sampling error.

### Why the engine is faster, and how fair the comparison is (F26)

llama.cpp's quantized matvec kernels are as fast as the engine's on large matrices.
The difference is everything around them: llama.cpp copies the logits to the host and
samples on the CPU every token (144-283 us of idle GPU), and runs norm, activation
quantization, RoPE and KV write as separate kernels (206-345 us); the engine samples
on the GPU and fuses those into its GEMVs. All llama.cpp numbers here are llama-bench,
which does no sampling: real generation with `llama-completion` is 5-15% slower than
llama-bench on the same GGUF, with or without its experimental backend sampling.

Phase 4 measurements (F22, F24): on this GPU a grid barrier costs 0.57 us and a
CUDA-graph kernel boundary 0.68 us, so a persistent megakernel gains little from
removing launches; prefetching the next weights across the barrier is worth
~0.4-0.7 us per op, about what per-op tuned tilings are worth.

Q4_K_M reads 25% fewer bytes than Q8_0 yet is only ~3% faster in llama.cpp: about
1.1-1.6 ms per token is not explained by memory traffic.

## Where the time goes (phase 1)

Nsight Systems on llama.cpp, Q4_K_M, one token = 365 kernels in 2 CUDA graphs, ~1.86 ms:

| Part | Share | Note |
|---|---|---|
| Weight matvecs | 66% | 57% of bandwidth overall; ideal would be 698 us |
| Small kernels (attention, norm, quantize, RoPE, KV write) | 25% | ~1.3-3.6 us each, 220 per token |
| Gaps inside the token | 4% | CUDA graphs already hide most launch cost |
| GPU idle between tokens | 11% | logits copied to host, CPU sampling |

Matvec efficiency depends on matrix size: the 151936-row LM head reaches 100% of
bandwidth, 896-row matrices 20%, 128-row matrices 7%. Small matrices do not launch
enough blocks to fill 48 SMs. Fixing small matvecs, fusing the small kernels and
keeping sampling on the GPU are the targets; see [docs/FINDINGS.md](docs/FINDINGS.md) F6-F9.

## Layout

```
engine/      the custom inference engine (qwen2.py)
bench/       measurement scripts, one per question (each writes results/*.json)
docs/        FINDINGS.md (numbered results), ROADMAP.md (phases, decisions), SETUP.md
results/     JSON outputs of bench/, committed so numbers are traceable
scripts/     setup.ps1 (environment + downloads), run_baselines.ps1 (all of phase 0)
third_party/ llama.cpp binaries and source (git-ignored, fetched by setup.ps1)
models/      model weights and locally converted GGUFs (git-ignored, setup.ps1)
```

## Reproduce

Windows, NVIDIA driver with CUDA 13.0+, [uv](https://docs.astral.sh/uv/), git:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
powershell -ExecutionPolicy Bypass -File scripts\run_baselines.ps1
```

About 13.5 GB on disk: Python env with PyTorch (3.3 GB), llama.cpp binaries and
source (1.6 GB), models incl. locally converted GGUFs (5.0 GB), uv / Hugging Face /
Triton caches and data (~3.5 GB, safe to delete).
See [docs/SETUP.md](docs/SETUP.md) for details.

## The engine (phase 2)

[`engine/qwen2.py`](engine/qwen2.py): Qwen2 built for batch-1 decode. Static KV
cache and on-GPU position, so one CUDA graph replays every token; greedy argmax on
the GPU, so the host never waits between tokens; concatenated Q/K/V and gate/up
weights. It reproduces transformers' greedy output (up to an exact FP16 tie).

Three interchangeable decode backends:

- `torch`: PyTorch ops (cuBLAS, cuDNN attention), 540 kernels/token, ties llama.cpp.
- `compile`: the same code through torch.compile.
- `triton`: hand-written kernels in [`engine/triton_kernels.py`](engine/triton_kernels.py),
  125 kernels/token: a GEMV with RMSNorm fused in front and bias / residual /
  SiLU*up or RoPE + KV-cache write fused behind (matches or beats cuBLAS on every
  weight shape), and split-KV decode attention whose last block merges the splits.
  Details: FINDINGS F10-F19.

Weights: FP16, or weight-only INT8 with one FP16 scale per 128 columns
(`Qwen2Engine(..., backend="triton", weights="int8")`, F16-F17). GEMV launch configs
come from an offline sweep (`bench/tune_gemv.py` -> `engine/gemv_configs.json`).

```powershell
.venv\Scripts\python.exe bench\engine_decode.py --backend triton   # correctness + tok/s
.venv\Scripts\python.exe bench\engine_decode.py --backend triton --weights int8
.venv\Scripts\python.exe bench\perplexity.py                       # WikiText-2 PPL, FP16 vs INT8
powershell -ExecutionPolicy Bypass -File scripts\compare_quant.ps1  # vs llama.cpp F16/Q8_0/Q4_K_M
.venv\Scripts\python.exe -m pytest tests -q                         # kernel unit tests
powershell -ExecutionPolicy Bypass -File scripts\compare_fp16.ps1   # head to head
```

## Status and roadmap

The engine covers FP16 and INT8 weights, speculative decoding and parallel answers on the Qwen2.5 and Llama-3.2 models listed in the
reports. Five tests with fixed rules are finished. What comes next is in [docs/NEXT_STEPS.md](docs/NEXT_STEPS.md), and every measured result, including the
ones that failed, in [docs/FINDINGS.md](docs/FINDINGS.md).

Profiling: `scripts\profile_llama.ps1` and `scripts\profile_engine.ps1` (need Nsight
Systems, see docs/SETUP.md).
