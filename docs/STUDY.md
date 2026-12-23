# Batch-1 LLM decode on a consumer Ampere GPU: what actually matters

A measured account of single-stream token generation on an RTX 3070 Ti (8 GB, Ampere
sm_86, Windows 11): how close the common runtimes get to the hardware limit, where the
rest of the time goes, and how far a small hand-written engine (PyTorch + Triton, about
1,500 lines) can close the gap. Every number below comes from a script in `bench/` or
`scripts/` and a file in `results/`; the numbered findings (F1-F26) in
[FINDINGS.md](FINDINGS.md) hold the details.

**Nothing here is a new technique.** Kernel fusion, CUDA graphs, flash-decoding and
weight-only INT8 are all known ([RELATED_WORK.md](RELATED_WORK.md)). What this adds is
a careful measurement on consumer hardware: which of these matter at batch 1, which do
not, and which measurement traps make results on such a machine misleading.

## Summary

- The engine decodes **1.24-1.50x faster than llama.cpp in FP16** and **1.14-1.45x
  faster in INT8 than llama.cpp's Q8_0**, on Qwen2.5-0.5B, Qwen2.5-1.5B and
  Llama-3.2-1B, with the same perplexity as FP16 (Llama: +0.025, slightly more than
  Q8_0's +0.005). It reaches 87-95% of the memory-bandwidth roofline in FP16 and
  70-89% in INT8.
- The lead holds from 512 to 32k tokens of context, after fixing an attention merge
  that had made it collapse past 8k tokens.
- **llama.cpp's quantized matrix-vector kernels are not where it loses.** On large
  matrices they match the engine's bandwidth. The difference is around them: a host
  round trip every token (logits copied out, sampled on the CPU), small per-layer
  kernels the engine fuses, and launch gaps.
- **A persistent "megakernel" would gain little on this GPU.** A grid barrier costs
  0.57 us against 0.68 us for a kernel boundary inside a CUDA graph; loading the next
  weights before the barrier is worth about as much as giving each operation its own
  tuned tiling.
- llama.cpp's Q4_K_M is still faster than the engine's INT8 on the two larger models,
  at clearly worse perplexity. Speed at 4 bits is the open front.

## Setup

| | |
|---|---|
| GPU | RTX 3070 Ti 8 GB (GA104, 48 SMs), 608 GB/s datasheet, **562 GB/s measured** (F1) |
| Software | Windows 11, driver 610.88 (CUDA 13.3), PyTorch 2.14, triton-windows 3.8 |
| Baselines | llama.cpp b13554 (CUDA 12.4 build, flash attention on, `llama-bench`); ExLlamaV3 1.7.5 |
| Models | Qwen2.5-0.5B-Instruct, Qwen2.5-1.5B-Instruct, Llama-3.2-1B-Instruct |
| Weights | GGUF and EXL3 files converted locally from the same safetensors the engine loads |
| Quality | WikiText-2 test perplexity, llama-perplexity protocol (512-token chunks, second half scored) |

Speed is tokens per second decoding 128 tokens at batch 1 after a short prompt. All
runtimes of a comparison run back to back, alternating, in one script
(`scripts/compare_quant.ps1`), three rounds; ranges below span the rounds.

## Results

![Speed of the engine relative to llama.cpp, three models](figures/speedup.svg)

![Share of the bandwidth roofline reached by each runtime](figures/roofline.svg)

The roofline is the weight bytes read per token divided by 562 GB/s. At batch 1 every
weight is read once per token and the arithmetic is negligible, so this is the
ceiling for any runtime that does not read fewer bytes.

| Model | Engine FP16 / llama.cpp F16 | Engine INT8 / llama.cpp Q8_0 | Engine INT8 / ExLlamaV3 8 bpw |
|---|---|---|---|
| Qwen2.5-0.5B | 1.49-1.50x | 1.41-1.42x | ~1.9x |
| Qwen2.5-1.5B | 1.24-1.25x | 1.25-1.45x | 1.8-2.3x |
| Llama-3.2-1B | 1.02-1.21x | 1.14-1.23x | not measured |

The lead shrinks with model size in FP16, as expected: a larger model spends more of
each token streaming large matrices, which every runtime does well, and less on fixed
per-token costs. ExLlamaV3 is limited by its host-side Python loop at these sizes
(F20); its kernels matter more on 7B+ models, which do not fit this comparison.

## What the engine does

1. **The whole decode step is one CUDA graph, and it never leaves the GPU.** The
   position, the current token and greedy sampling (argmax) live on the GPU, so the
   host only replays the graph. There is no per-token logits copy.
2. **Fusion into the matrix-vector kernels (GEMVs).** RMSNorm runs as the GEMV's
   prologue; bias, residual add, SiLU x up, RoPE and the KV-cache write as its
   epilogue; Q/K/V and gate/up are each one matrix. A layer is 5 kernels; a token 85
   (Llama-3.2-1B) to 145 (Qwen2.5-1.5B), against 245-425 in llama.cpp.
3. **INT8 weights stored for streaming.** Rows of int8 are contiguous, with one fp16
   scale per 128 weights in a separate array; products are summed per group and
   scaled once per group (F21).
4. **Launch configurations tuned offline per matrix shape**, timed inside CUDA graphs
   with weights streamed from DRAM (F17). Run-time autotuning on this desktop GPU
   picked configurations up to 2.2x slower than the best.
5. **Flash-decoding attention with a bounded number of splits** (F25, below).

## Where llama.cpp's time goes

![Per-token time breakdown, llama.cpp Q8_0 vs engine INT8](figures/breakdown.svg)

Nsight Systems, per token (F26). On large matrices llama.cpp's Q8_0 kernels reach the
engine's bandwidth (LM head ~562 vs 564 GB/s, gate+up 484 vs 493, down 431 vs 443),
even though its 34-byte Q8_0 blocks force 2-byte loads. What differs:

| Per token, us | Qwen2.5-0.5B | Qwen2.5-1.5B | Llama-3.2-1B |
|---|---|---|---|
| llama.cpp: GPU idle while the host samples | 283 | 150 | 144 |
| llama.cpp: norm, activation quantization, RoPE, KV write | 286 | 345 | 206 |
| llama.cpp: launch gaps | 77 | 88 | 42 |
| engine: GPU idle / gaps | 3 / 44 | 3 / 36 | 3 / 15 |

The engine's advantage is structural, not a faster kernel. That also says what an
upstream change to llama.cpp would need to target: the per-token host round trip and
per-layer fusion, not the quantized matvec.

**How fair is the baseline?** `llama-bench` decodes without sampling. Real generation
with `llama-completion` (greedy, 1500 tokens) runs at 440-482 tok/s against
`llama-bench`'s 507-559 on the same 0.5B Q8_0 file, with or without llama.cpp's
experimental backend sampling. The comparisons above use `llama-bench`: llama.cpp's
best case.

## Long context

![Engine / llama.cpp ratio against context length](figures/long_context.svg)

The first long-context run showed the lead disappearing past 8k tokens (0.43x at 32k).
The decode attention split the cache into 64-token chunks and the last program to
finish merged all partial results serially: 512 merges per KV head at 32k. Now the
grid has at most 16 splits per KV head, each looping over its share of the cache with
an online softmax, with the split length computed from the position at run time so
one CUDA graph serves every position (flash-decoding). At 32k tokens this is 2.7x
faster, and the lead holds across 512-32k on both Qwen models (F25).

## What did not pay: a megakernel on Ampere

![Grid barrier vs kernel boundary, and a persistent GEMV chain](figures/persistent.svg)

Persistent megakernels (one launch per token) report large gains on H100/B200 and on an
RTX 3090. Two measurements say why that does not carry over here once CUDA graphs and
fusion are in place:

- **A grid barrier is barely cheaper than a kernel boundary**: 0.57 us vs 0.68 us
  (F22; an RTX 3090 measurement by MegaQwen gives 0.73 vs 0.83 us). Replacing the
  engine's 125 kernels with barriers would save ~1%.
- **Overlap is what a megakernel can add, and it is small.** In a chain of dependent
  GEMVs, a persistent kernel that loads the next weights before waiting on the barrier
  saves 0.4-0.7 us per step over the same code as separate kernels, but one persistent
  kernel has one tiling for every operation, and the separately tuned GEMV is as fast
  or faster (F24). Prefetching into L2 instead was bounded at < 1% (F20).

Upper bound for a hand-written megakernel here: 4-7% on the 0.5B INT8 engine, less on
larger models. Hopper's programmatic dependent launch, which overlaps separate kernels,
does not exist on sm_86.

## Using the idle compute: speculative decoding on the GPU

At batch 1 the arithmetic units idle: pushing 8 (0.5B) to 16 (1.5B) tokens through the
weights costs about the same as one (F27). Speculative decoding turns that into speed:
Qwen2.5-0.5B drafts k tokens and Qwen2.5-1.5B checks them in one pass. On this GPU,
llama.cpp's speculative mode with the same pair is 31-44% *slower* than without it (F28).
The engine keeps the whole round (draft, verify, accept) in one CUDA graph with no
host round trip, with a tensor-core kernel for INT8 weights x a few tokens: 400 tok/s
over 8 chat prompts against 310 for its plain decode, up to 481 on code (F29), with the
same output up to near-tie flips.

## Using the idle compute for quality: parallel answers

The same headroom can run several independent answers at once: 16 sampled answers per
decode step cost 1.5x one. Majority vote on GSM8K lifts Qwen2.5-1.5B from 72.7% to 85.3%
at about twice the time per problem, close to Qwen2.5-3B answering once (87.0% in the
same time); Qwen2.5-3B itself goes from 87.0% to 91.0% for 1.25x the time (F30). The time
cost is mostly waiting for the longest answer, not the extra answers.

![GSM8K accuracy against time per problem](figures/votes.svg)

Stopping once 3 of 8 answers agree removes most of that wait. On fresh problems it takes
21-22% less time than the full vote with accuracy within 1 point: Qwen2.5-1.5B goes from
75.2% to 80.8% for 1.30x the time of one answer, Qwen2.5-3B from 84.8% to 89.2% for 1.20x
(F31; standard errors about 2 points).

The answers can also draft for each other: they repeat each other's phrases, so the token
that followed the same few tokens in another answer is a free guess (a known idea, Li et
al., arXiv 2503.05330). One guess per answer fits the rows the kernels already process
and decodes 1.28-1.31x faster. The stopped vote of 8 then takes about the time of one
plainly decoded answer: Qwen2.5-1.5B 82.2% in 1.10 s against 75.2% in 1.07 s, Qwen2.5-3B
89.2% in 1.93 s against 84.8% in 2.08 s (F32). 

That baseline is generous to the vote, because a single answer can be sped up by a draft
model. A test with rules committed before the run ([PROTOCOL.md](PROTOCOL.md), F35) put
the two side by side on 250 unused problems: the 1.5B vote is more accurate (79.2% vs
71.6%, sign test p = 0.0009) and takes 1.43x the time (95% interval 1.39-1.47). Voting
buys accuracy with time; it is not free.

A second test with fixed rules ([PROTOCOL2.md](PROTOCOL2.md), F37) used 1172 multiple
choice questions (ARC-Challenge). Voting helped the 1.5B again (76.0% vs 69.8%), but
Qwen2.5-3B with a draft model was clearly better than the voting 1.5B: 83.7% vs 77.1%, for
1.40x the time. If the larger model fits, drafting for it is the better use of the idle
arithmetic.

## Measurement traps on a consumer GPU

Each of these changed a result in this project by 10% to 10x before it was caught.

| Trap | Effect | Guard |
|---|---|---|
| GPU clock ramp-up | A fast decode finishes 128 tokens before the clocks rise; results ~2x slow, profiles too | >= 1.5 s warm-up before timing or profiling (F17, F26) |
| Clock drift between runs | 10-20% between runs | Compare only within one back-to-back run (F13) |
| Run-time autotuning | Configs up to 2.2x slower chosen while clocks dropped during compilation | Offline sweep inside CUDA graphs (F17) |
| Different checkpoints | The official GGUF repo was an earlier revision than the safetensors | Convert baselines from the same safetensors (F16) |
| Silent spill to system RAM | Over 8 GB, the Windows driver moves allocations to RAM without an error; decode up to 10x slow | One engine per process; check peak memory against free memory (F25) |
| Load-time memory peaks | BF16 -> FP16 on the GPU held two copies; spilled the 1.5B engine, -10% | Convert on the CPU, quantize in slices (F25) |
| Benchmark without sampling | `llama-bench` is 5-15% faster than real generation | Treat it as llama.cpp's best case (F26) |
| Profiler inflation | Nsight lengthens short Triton kernels more than others | Profiles say where time goes; benchmarks say how much |

## Limitations

- One GPU, one OS (Windows, WDDM). Launch costs on Linux differ.
- Batch 1 and models of 0.5-1.5B only. Larger models make fixed costs a smaller share
  and should shrink the lead further.
- The engine supports Qwen2 and Llama architectures, greedy decoding and a static KV
  cache. It is a measurement tool, not a general runtime: llama.cpp runs thousands of
  models, CPU offload, sampling options and a server.
- INT8 with group 128 costs slightly more quality than Q8_0 (group 32) on Llama-3.2-1B.
- llama.cpp's Q4_K_M is 10-20% faster than the engine's INT8 on the 1.5B and 1B models.

## Reproduce

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
powershell -ExecutionPolicy Bypass -File scripts\compare_quant.ps1 -Rounds 3 -Model Qwen2.5-1.5B-Instruct
.venv\Scripts\python.exe bench\long_context.py --model Qwen2.5-1.5B-Instruct
.venv\Scripts\python.exe bench\plots.py
```

See [SETUP.md](SETUP.md) for the environment and the README for every script.
