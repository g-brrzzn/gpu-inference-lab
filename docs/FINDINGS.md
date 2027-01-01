# Findings

Measured results, newest last. Every number here comes from a file in `results/` and a
script in `bench/`; rerun with `scripts/run_baselines.ps1`. Each finding has an id (F1,
F2, ...) so other documents and code comments can cite it.

Setup for all phase-0 numbers: RTX 3070 Ti 8 GB (GA104, sm_86, 48 SMs, 4 MiB L2),
Ryzen 5 7600, Windows 11, driver 610.88 (WDDM), PyTorch 2.14.1+cu130, llama.cpp b13554
(CUDA 12.4 build). Model: Qwen2.5-0.5B-Instruct. Desktop apps were open during the
runs, so numbers carry a few % of noise.

## F1. Achievable bandwidth is 562 GB/s, 92% of the 608 GB/s datasheet

`bench/membw.py`, 1 GiB buffer: read 562.5 GB/s, copy 537.0 GB/s, write 539.5 GB/s.
With a 256 MiB buffer read drops to ~530 GB/s. **The roofline uses 562.5 GB/s.**

## F2. Rooflines for batch-1 decode (context 64, mean of a tg128 run)

`bench/roofline.py`. Bytes per token = all weights except the embedding gather, plus
the KV cache. Qwen2.5-0.5B ties the LM head to the embedding, so the 151936 x 896
embedding matrix *is* read in full every token (about 28% of the FP16 weights).

| Weights | MiB / token | Roofline tok/s | Roofline ms/token |
|---|---|---|---|
| FP16 (GGUF) | 944 | 569 | 1.76 |
| Q8_0 | 502 | 1070 | 0.93 |
| Q4_K_M | 375 | 1433 | 0.70 |

Q4_K_M is not 4x smaller than FP16 because this GGUF keeps the tied embedding/LM head
and some tensors at higher precision.

## F3. llama.cpp reaches 36-52% of the roofline

`bench/run_llama_bench.py` (`-ngl 99 -p 512 -n 128 -r 5`).

| Weights | Flash attn | tg128 tok/s | % roofline | ms/token | ms above roofline |
|---|---|---|---|---|---|
| FP16 | off | 275.9 | 48.5 | 3.62 | 1.86 |
| FP16 | on | 293.5 | 51.6 | 3.41 | 1.65 |
| Q8_0 | off | 471.1 | 44.0 | 2.12 | 1.19 |
| Q8_0 | on | 494.5 | 46.2 | 2.02 | 1.09 |
| Q4_K_M | off | 476.7 | 33.3 | 2.10 | 1.40 |
| Q4_K_M | on | 511.2 | 35.7 | 1.96 | 1.26 |

Prompt processing (pp512) runs at 20-32k tok/s; it is compute-bound and not the target.

**Key observation:** Q4_K_M reads 25% fewer bytes than Q8_0 but is only 3% faster.
Decode time is dominated by a cost of about **1.1-1.6 ms per token that does not
scale with bytes read**. The gap to the roofline is overhead, not bandwidth.

## F4. Eager PyTorch (transformers) reaches 8.9% of the roofline

`bench/hf_decode.py`, FP16, SDPA attention: 50.5 tok/s, 19.8 ms/token, of which 18.0 ms
is above the roofline. Output is coherent; this path is the correctness reference.

## F5. Kernel launch cost on Windows/WDDM: 8.3 us eager, 1.2 us in a CUDA graph

`bench/launch_overhead.py`, trivial kernels:

| Kernels | Eager us/kernel | CUDA graph us/kernel |
|---|---|---|
| 100 | 8.34 | 1.75 |
| 400 | 8.25 | 1.16 |
| 1000 | 8.65 | 1.31 |

A Qwen2.5-0.5B forward pass is a few hundred kernels (24 layers x roughly 10-20
kernels; exact count still to be measured with Nsight Systems). At ~1.2 us of gap per
kernel *even inside a CUDA graph*, 400-1000 kernels cost 0.5-1.3 ms per token, which
is the same order as the 1.1-1.6 ms gap in F3.

## Phase-0 hypothesis (superseded by F6-F9)

Phase 0 attributed the gap mostly to per-kernel launch cost. F6-F9 refine this: CUDA
graphs already hide most launch cost; the gap is inefficient small kernels and CPU
time between tokens.

---

Phase-1 setup: same machine, Nsight Systems 2026.6.1 (`third_party/nsys-2026.6.1`),
`scripts/profile_llama.ps1` (Q4_K_M, flash attention on, 64 generated tokens, CUDA
graph node tracing). Results in `results/nsys_llama_q4_k_m.json`. Profiled runs are
within ~10% of unprofiled ones (489-537 tok/s profiled vs 511-530 unprofiled);
the numbers below are from the committed run.

## F6. llama.cpp already uses CUDA graphs; disabling them costs ~1.4 ms/token

`GGML_CUDA_DISABLE_GRAPHS=1` with `llama-bench -p 0 -n 128 -r 5 -fa 1`:

| Weights | Graphs on tok/s | Graphs off tok/s | ms/token added |
|---|---|---|---|
| Q4_K_M | 529.6 | 302.1 | 1.42 |
| Q8_0 | 501.3 | 291.8 | 1.43 |
| FP16 | 303.8 | 223.4 | 1.18 |

So the launch overhead of F5 is real (~7 us x ~200 eager launches) but llama.cpp
already removes it. The remaining gap (F3) has other causes.

## F7. One token = 2 CUDA graphs, 365 kernels

llama.cpp b13554 splits the Qwen2.5-0.5B decode graph in two (226 kernels for layers
0-14, 139 for layers 15-23 plus the LM head), launched back to back. Per token: 145
matvecs, 48 flash-attention, 49 RMSNorm, 48 activation-quantize, 48 RoPE, 24 KV-cache
writes, 2 get_rows, 1 add. `bench/dump_graph_launches.py` prints the per-launch view.

## F8. Where the 1863 us of a token go

Median per token (period = first kernel of token N to first kernel of token N+1):

| Part | us | % | What it is |
|---|---|---|---|
| matvec kernels | 1233 | 66 | weight streaming; ideal at 562 GB/s is 698 us |
| small kernels | ~458 | 25 | attention 172, RMSNorm 123, quantize 66, RoPE 63, KV write 31 |
| gaps inside the token | 78 | 4 | between dependent kernels and between the two graphs |
| idle between tokens | 197 | 11 | logits to host (598 KiB, 32 us), CPU sampling, next launch |

(Kernel families are means and the other rows medians, so the parts do not sum
exactly to the period.)

All matvecs together run at 318 GB/s effective, 57% of achievable bandwidth.

## F9. Matvec efficiency collapses with matrix size

Bytes per weight kind from `bench/gguf_layers.py`; time from F8's capture. Rows are
grouped by the kernel's gridX, which identifies the weight shape:

| Weights (per token) | gridX | Kernels | MB | us | GB/s | % of 562 |
|---|---|---|---|---|---|---|
| LM head 151936 x 896 (Q8_0) | 37984 | 1 | 144.6 | 257.5 | 562 | 100 |
| ffn_down 896 x 4864 (Q4_K/Q6_K) | 896 | 24 | 72.3 | 205.9 | 351 | 62 |
| ffn_gate + ffn_up, fused (Q5_0) | 1216 | 24 | 143.8 | 428.3 | 336 | 60 |
| attn_q, attn_output 896 x 896 (Q5_0) | 224 | 48 | 26.5 | 236.2 | 112 | 20 |
| attn_k, attn_v 128 x 896 (Q5_0/Q8_0) | 32 | 48 | 4.3 | 105.2 | 41 | 7 |

The one large matrix runs at full bandwidth. The 896-row matrices launch 224 blocks
(under 5 per SM) and the 128-row ones 32 blocks on a 48-SM GPU: they cannot keep
enough loads in flight, and each kernel pays its ramp-up and tail. Matvecs on
attention weights move 8% of the bytes and take 28% of the matvec time.

Note: this Q4_K_M file stores `output.weight` separately (Q8_0) from `token_embd`
(Q5_0), so the LM head is a distinct 138 MiB read; F2 already counts it this way.

## Current hypothesis (phase 2-3 targets)

Per token, at Q4_K_M, recoverable time versus the 698 us roofline:

1. **Small matvecs, ~535 us:** fuse Q/K/V into one matvec (1152 rows), and split the
   reduction dimension (split-K) so every matvec launches enough blocks to fill 48 SMs.
2. **Small kernels, ~458 us:** fold RMSNorm and activation quantisation into the
   following matvec, RoPE and the KV-cache write into the QKV matvec epilogue, and
   use a decode-specific attention kernel. Ultimately one persistent kernel.
3. **Between tokens, ~197 us:** greedy argmax on the GPU (4 bytes to host instead of
   598 KiB) and launch token N+1 before the host reads token N.

Removing all three would give ~1400 tok/s (2.6x llama.cpp). A realistic first goal
for the custom engine is >700 tok/s (1.3x).

---

Phase-2 setup: custom engine `engine/qwen2.py` (plain PyTorch 2.14.1, FP16, static
512-token KV cache, Q/K/V and gate/up weights concatenated, greedy argmax on the GPU,
one decode step captured as one CUDA graph). `bench/engine_decode.py` (prompt of 13
tokens, 128 generated, median of 7), `scripts/profile_engine.ps1`.

## F10. The engine reproduces transformers' greedy output

- Prefill logits: max |diff| 0.031 vs transformers FP16/SDPA; same argmax.
- Generated tokens: identical for the first 54 of 128, in all three decode modes
  (eager, graph, graph with a per-token host read). At token 54 the reference's own
  top-2 logits are exactly tied in FP16 (gap 0.0000; median gap over the run 1.6),
  so the split is FP16 rounding order, not a bug.
- Pitfall: transformers' `generate(do_sample=False)` is *not* plain greedy for this
  model: it applies `repetition_penalty=1.1` from Qwen2.5's `generation_config.json`.
  With it as the reference only the first token matched. The reference is now an
  explicit argmax loop.

## F11. Decode attention: PyTorch's default SDPA pick is the slowest usable one

`bench/attn_decode_variants.py`: 1 query token, 14 query / 2 KV heads, head_dim 64,
masked static cache, CUDA-graph replayed:

| Variant | ctx 512 us | ctx 2048 us |
|---|---|---|
| SDPA mem-efficient (PyTorch's choice) | 43.1 | 144.4 |
| SDPA math | 59.9 | 146.6 |
| SDPA cuDNN | 16.4 | 12.6 |
| manual baddbmm + softmax + bmm | 17.2 | 34.2 |
| ideal (K+V bytes at 562 GB/s) | 0.47 | 1.87 |

The mem-efficient kernel launches one block per query head (grid 1x14) and walks the
whole cache serially. `sdpa_kernel([...])` only *allows* backends; PyTorch's own
priority still picks mem-efficient unless `set_priority=True` is passed. Even cuDNN
is 20-35x above the bandwidth ideal: a split-KV decode attention kernel is a target.

## F12. Engine matches llama.cpp FP16; its time is now spent differently

Back-to-back runs, FP16, tg128:

| Runtime | tok/s | % of 569 roofline |
|---|---|---|
| transformers eager (F4) | 50.5 | 8.9 |
| engine, eager step | 89.6 | 15.7 |
| engine, CUDA graph | 301.1 | 52.9 |
| engine, CUDA graph + per-token host read | 311.4 | 54.7 |
| llama.cpp b13554, flash attn (two runs) | 304.9 / 303.7 | 53.6 / 53.4 |

The engine ties llama.cpp FP16. The steps that got it there, CUDA-graph tok/s:
first version 228-240 (1050 kernels/token) -> fused RMSNorm, one-pass RoPE on Q+K,
one KV write, SDPA: 261 (588 kernels) -> cuDNN attention: 297-301 (540 kernels).

Per-token profile (`results/nsys_engine_fp16.json`, 3083 us/token under the profiler):

| Part | us | Note |
|---|---|---|
| gate+up matvec, 9728 x 896 (cuBLAS/CUTLASS) | 851 | 491 GB/s, 87% |
| o_proj + down_proj (cuBLAS gemv) | 599 | 413 GB/s, 74% |
| LM head 151936 x 896 (cuBLAS gemv) | 505 | 539 GB/s, 96% |
| QKV 1152 x 896 (cuBLAS gemv) | 157 | 315 GB/s, 56% |
| attention (cuDNN) | 232 | ~10 us per layer, ideal ~0.5 |
| ~406 other kernels (adds, norms, RoPE, copies, SiLU) | 695 | ~1.7 us each |
| gaps / idle between tokens | 131 / 3 | GPU argmax removed the inter-token idle of F8 |

All weight kernels together: 468 GB/s (83% of achievable). Unlike llama.cpp (F9),
cuBLAS FP16 handles the small matrices reasonably; the losses are the ~400 small
kernels (~23%) and attention (~8%).

FP16 targets for custom kernels, per token: small kernels 695 -> ~50 us by fusing them
into the matvec prologue/epilogue; attention 232 -> ~20 us; weights 2112 -> ~1760 us.
That is ~1.85 ms, ~540 tok/s FP16 (1.8x llama.cpp FP16).

---

Phase-2 kernel setup: `triton-windows` 3.8.0.post29 (the Triton line PyTorch 2.14.1
pins on Linux; bundles TinyCC and a minimal CUDA toolchain, so no CUDA Toolkit or
MSVC is needed). Compiler caches in `.cache/triton` and `.cache/inductor`.

## F13. Run-to-run variance on this machine is large; compare within one run

GPU clocks are not locked (needs admin), and the same cuBLAS GEMV on the LM head
measured 517, 459, 415 and 449 GB/s across four runs of `bench/gemv_shapes.py` within
an hour. Comparisons in this file from F14 on come from back-to-back runs in a single
invocation (`scripts/compare_fp16.ps1`) and are stated as ratios where possible.
Nsight Systems also inflates Triton kernel durations more than cuBLAS ones (graph node
tracing): use profiles for *where* time goes, the benchmarks for *how much*.

## F14. torch.compile: +10% over the PyTorch engine, but copies the KV cache

`--backend compile` (TorchInductor, `fullgraph=True`, `dynamic=False`, captured in
the engine's own CUDA graph): 318 kernels per token instead of 540, same tokens.

The profile shows kernels the eager engine does not have: one-per-step fused
copies with grids of 3072x128 and 6144x256 threads (0.4-1.6 M elements, the size of
whole KV-cache slices), 60-105 us each. Most likely the in-place `index_copy_` into a
view of the cache is functionalised into full-buffer copies. Not investigated further:
hand-written kernels do not have the problem.

## F15. Hand-written Triton decode: 1.37-1.42x llama.cpp FP16

`engine/triton_kernels.py`, `--backend triton`. Per layer 5 kernel types, 7 launches:
GEMV with RMSNorm prologue + bias (QKV), RoPE + KV-cache write, split-KV attention
(64-position chunks, only chunks <= pos run) + combine, GEMV + residual (o_proj),
GEMV with RMSNorm prologue + SiLU*up epilogue (gate/up), GEMV + residual (down). LM
head: GEMV with RMSNorm prologue, then `torch.argmax`. 173 kernels per token (540 in
the PyTorch engine, 365 in llama.cpp). Unit tests: `tests/test_triton_kernels.py`
(18 cases, each kernel against PyTorch).

Back-to-back, `scripts/compare_fp16.ps1`, 2 rounds, tg128 (`results/compare_fp16.json`):

| Runtime | Round 1 tok/s | Round 2 tok/s | vs llama.cpp | Tokens vs transformers |
|---|---|---|---|---|
| llama.cpp b13554 FP16, flash attn | 298.1 | 301.3 | 1.00x | - |
| engine, PyTorch ops | 291.7 | 291.2 | 0.97-0.98x | 54/128 (FP16 tie) |
| engine, torch.compile | 323.7 | 321.4 | 1.07-1.09x | 54/128 |
| **engine, Triton kernels** | **424.2** | **406.7** | **1.35-1.42x** | 54/128 |

A separate run of `bench/engine_decode.py --backend triton` measured 435.3 tok/s
(graph) and 443.8 (graph + per-token host read): 77-78% of the 569 tok/s roofline.

GEMV per weight shape, isolated, DRAM-streaming (L2 flushed by rotating weight copies),
CUDA-graph replayed, same run for both columns (`bench/gemv_shapes.py`):

| Shape | MB | Triton us | GB/s | cuBLAS us | GB/s |
|---|---|---|---|---|---|
| QKV 1152 x 896, + RMSNorm | 2.06 | 5.75 | 359 | 5.95 | 347 |
| o_proj 896 x 896 | 1.61 | 4.55 | 353 | 6.63 | 242 |
| gate+up 2 x 4864 x 896, + RMSNorm + SiLU*up | 17.43 | 33.95 | 514 | 33.88 | 515 |
| down 896 x 4864 | 8.72 | 17.23 | 506 | 19.37 | 450 |
| LM head 151936 x 896, + RMSNorm | 272.27 | 478.67 | 569 | 606.57 | 449 |

The Triton GEMV matches or beats cuBLAS on every shape while also doing the fused
norm/activation work (the cuBLAS column does the plain matvec only). Large matrices
reach 90-100% of achievable bandwidth; the two 896-row-scale matrices stay at ~63%.

Tried and rejected: a 2D fp32 accumulator reduced once after the K loop (instead of a
row reduction per K step). Slower relative to cuBLAS in the same run (gate+up 1.04x
cuBLAS time vs 0.74x), so reverted.

Where the remaining ~0.5 ms per token above the roofline goes (from the GEMV table,
summed per token): small matrices (QKV, o_proj) ~10.3 us per layer vs ~6.5 ideal,
attention + RoPE + combine ~7 us per layer, plus the per-kernel ramp/tail of 173
launches. Next levers, in order of expected gain:

1. Weight-only INT8 (halves bytes; roofline ~1100 tok/s; compare with llama.cpp Q8_0
   at ~495 tok/s, F3). The GEMV kernel is bandwidth-bound, so this should give most
   of the 2x.
2. Fewer launches: fuse RoPE/KV write into the QKV GEMV epilogue and the attention
   combine into the o_proj prologue; then a persistent kernel per layer.

## F16. Weight-only INT8 (group 128) costs no measurable quality; the official GGUFs are a different checkpoint

`bench/perplexity.py` (`results/perplexity.json`, now holding the F19 rerun): WikiText-2 raw test split, 40 chunks
of 512 tokens, scored exactly like `llama-perplexity -c 512 --chunks 40` (no BOS, as
the Qwen2 GGUF sets `add_bos_token = false`; each chunk from position 0; logits at
positions 256..510 count, 10200 tokens). Tokenization checked identical between
transformers and `llama-tokenize`. Every engine token goes through the decode path
(one token per step, teacher forced, in a CUDA graph), so this measures the kernels
generation uses.

| Runtime | Weights | PPL | vs FP16 | Top-1 = engine FP16 |
|---|---|---|---|---|
| transformers (reference script, SDPA) | FP16 | 13.7866 | - | - |
| transformers | BF16 | 13.8105 | +0.17% | - |
| engine, Triton | FP16 | 13.7869 | 0.00% | - |
| engine, PyTorch ops | FP16 | 13.7877 | +0.01% | 99.79% |
| **engine, Triton** | **INT8, g128** | **13.7864** | **0.00%** | **97.71%** |
| llama.cpp b13554 (local GGUF) | F16 | 13.7886 | +0.01% | - |
| llama.cpp b13554 (local GGUF) | Q8_0 | 13.8351 | +0.34% | - |
| llama.cpp b13554 (local GGUF) | Q4_K_M | 14.0625 | +1.99% | - |

Standard error of each PPL is about +-0.39, so differences below ~0.1% are noise
between formats but not within one: the engine FP16 and llama.cpp F16 agree to 0.01%.

INT8 format (`engine/triton_kernels.py`, `quantize_int8`): symmetric, one FP16 scale
per 128 consecutive input columns of each row, values in [-127, 127]; 8.125 bits per
weight (Q8_0: one scale per 32, 8.5 bits). Applied to every matmul weight including
the LM head; prefill keeps FP16. Greedy output diverges from FP16 at token 16 of the
128-token test prompt, at a top-2 logit gap of 0.109 (median gap 1.625): expected
for any quantization, and why quality is judged by perplexity, not token equality.

The official `Qwen/Qwen2.5-0.5B-Instruct-GGUF` files (repo revision of 2024-09-20)
score 14.13 (F16), 14.20 (Q8_0), 14.64 (Q4_K_M). Their weights differ from the
safetensors (repo revision of 2024-09-25): `blk.0.attn_norm` differs by 46% relative,
and they carry a separate `output.weight` where the safetensors tie the LM head to
the embedding. Hyperparameters, tokenizer, batch size and flash attention were ruled
out. Same-weights GGUFs are therefore built locally (`scripts/setup.ps1` step 4:
`convert_hf_to_gguf.py` from the b13554 source, then `llama-quantize`), and all
comparisons from F16 on use them. Speed is unaffected (same shapes; F3 stands).

## F17. INT8 engine: 1.11-1.15x llama.cpp Q8_0 and faster than its Q4_K_M; run-time autotune and clock ramp-up were hiding it

Back to back, `scripts/compare_quant.ps1 -Rounds 3`, tg128, same-weights GGUFs
(`results/compare_quant.json` now holds the later F18 run):

| Runtime | Weights | Round 1 | Round 2 | Round 3 | PPL (F16) |
|---|---|---|---|---|---|
| llama.cpp, flash attn | F16 | 328.7 | 331.9 | 328.2 | 13.789 |
| llama.cpp, flash attn | Q8_0 | 547.8 | 554.4 | 547.7 | 13.835 |
| llama.cpp, flash attn | Q4_K_M | 563.3 | 577.6 | 532.6 | 14.063 |
| engine, Triton | FP16 | 473.2 | 464.6 | 477.9 | 13.787 |
| **engine, Triton** | **INT8 g128** | **632.4** | **623.0** | **609.8** | **13.786** |

Engine INT8 vs llama.cpp Q8_0: 1.11-1.15x, at lower perplexity; vs Q4_K_M (25% fewer
bytes, +2% PPL): 1.08-1.15x. Engine FP16 vs llama.cpp F16: 1.40-1.46x. Greedy tokens vs
transformers: 128/128 with this run's configs, 54/128 with F18's; which one depends
on the GEMV reduction order, because the reference's top-2 logits tie exactly at
token 54 (F10).

INT8 weight bytes per token: ~502 MB, roofline ~1120 tok/s, so 54-56% of it in this
benchmark. A longer run (384 tokens, one capture, GPU at full clocks) reaches
705-731 tok/s, and Nsight Systems measures 1373 us of GPU time per token (728
tok/s, 173 kernels). Per-shape GEMV, isolated, DRAM-streaming, same run
(`bench/gemv_shapes.py`):

| Shape | FP16 us | INT8 us | INT8 GB/s | Speed-up |
|---|---|---|---|---|
| QKV 1152 x 896, + RMSNorm | 5.86 | 4.62 | 227 | 1.27x |
| o_proj 896 x 896 | 4.54 | 3.56 | 229 | 1.28x |
| gate+up 2 x 4864 x 896, + RMSNorm + SiLU*up | 33.38 | 19.55 | 453 | 1.71x |
| down 896 x 4864 | 16.92 | 11.36 | 390 | 1.49x |
| LM head 151936 x 896, + RMSNorm | 477.96 | 249.04 | 555 | 1.92x |

Large matrices get close to the 2x byte ratio; the small ones (1 MB) are latency
bound and gain ~1.3x, so they are now a larger share of the token.

Two measurement problems hid this. The first measured INT8 engine was *slower* than
FP16 (395 vs 420 tok/s):

1. **`triton.autotune` picked bad configs at run time.** It times each candidate a
   few times on first call. On this shared desktop GPU (browser, compositor, clock
   changes) that picked configs up to 2.2x slower than the best: the INT8 gate+up
   GEMV ran 35 us per call inside the engine vs 19 us isolated. Replaced by an
   offline sweep, `bench/tune_gemv.py`: every engine problem (shape, norm, GLU, FP16
   or INT8), 92 configs (BLOCK_N 1-32, BLOCK_K 128-1024, 4/8 warps, 2/3 stages), all
   compiled and graph-captured first, then timed back to back with no CPU gaps, in
   two passes (forward and reverse order), best of each. Result:
   `engine/gemv_configs.json`, read by `gemv()`. A first version that compiled
   between timings measured gate+up FP16 at 62 us instead of 34: the GPU drops its
   memory clock (P5, 810 MHz) during each compile.
2. **Clock ramp-up.** The GPU needs ~1 s of steady load to reach full clocks. A
   128-token INT8 run takes ~0.2 s, so consecutive short runs climbed from ~350 to
   ~680 tok/s; FP16 runs, longer, stayed flat at ~405. `bench/engine_decode.py` now
   runs >= 1.5 s of whole decode runs before timing (llama-bench also does a warm-up
   run). Remaining effect: `graph_sync` (timed after `graph`) still reads higher,
   704 vs 610 tok/s in the same INT8 run.

Next levers: the small matrices (QKV, o_proj: 227-229 GB/s), and fewer launches
(F15 list). INT4 halves bytes again but the small matrices would not follow.

## F18. Single-tile GEMV path: small matrices ~0.5 us faster each, end to end within noise

When a row tile covers all of K (K = 896: QKV, o_proj, gate+up, LM head), the GEMV now
issues every global load (weights, scales, x, norm weight, bias, residual) before any
arithmetic, so a program waits for one memory latency instead of three in series (x
for the RMSNorm sum, then the weights, then the epilogue). `ONE_TILE` constexpr in
`_gemv_kernel`; the K loop stays for `down` (K = 4864). Unit tests run both paths
(63 cases). The sweep (`bench/tune_gemv.py`) also gained a refinement round (8 best
configs, 4 more interleaved passes), after one sweep picked a gate+up INT8 config
10% slower than the previous one under desktop activity.

`bench/gemv_shapes.py`, same run:

| Shape | FP16 us before -> after | INT8 us before -> after |
|---|---|---|
| QKV 1152 x 896, + RMSNorm | 5.86 -> 5.31 | 4.62 -> 4.09 |
| o_proj 896 x 896 | 4.54 -> 4.30 | 3.56 -> 3.50 |
| gate+up, LM head, down | unchanged within 2% | unchanged within 2% |

Floor for comparison: a CUDA-graph `copy_` of 1 MB (1 MB read + 1 MB written) takes
3.49 us, an empty one 1.23 us. The small INT8 GEMVs (0.8-1.05 MB read) at 3.5-4.1 us
are therefore within ~1 us of a plain copy; the remaining loss is the fixed cost per
kernel, not the GEMV code.

End to end (`scripts/compare_quant.ps1`, 2 rounds): llama.cpp F16 328.0 / 327.8,
Q8_0 549.4 / 549.4, Q4_K_M 572.6 / 571.9; engine FP16 478.2 / 479.4, engine INT8
638.9 / 593.8 tok/s. Same as F17 within noise. Perplexity unchanged (F16 table).

Per-token budget of the INT8 engine (Nsight Systems, F17 profile: 1373 us vs ~893 us
for its bytes at 562 GB/s), excess over ideal: attention + RoPE + combine ~137 us,
gate+up ~90, down ~85, QKV ~65, o_proj ~50. With the small GEMVs near the per-kernel
floor, the next gains come from removing kernels (fusing RoPE/KV write into the QKV
GEMV, attention split + combine into one launch) and from the large GEMVs' last 15-20%
of bandwidth.

## F19. Two fusions, 173 -> 125 kernels per token: engine INT8 1.17-1.23x llama.cpp Q8_0, FP16 1.48x F16

1. **RoPE + KV-cache write in the QKV GEMV epilogue** (`gemv(..., rope=...)`). The
   decode copy of the QKV weight, bias and scales is stored in RoPE pair order
   (`rope_pair_order`: within each head, dims d and d + 32 on adjacent rows), so
   every GEMV program holds whole rotation pairs; its epilogue splits the output
   into pairs (`tl.reshape` + `tl.split`), rotates Q and K, and stores Q to the
   rotated-Q buffer and K/V straight into the cache at `pos`. Prefill keeps the
   original weights. The fused GEMV needs an even BLOCK_N (tuned as its own problem,
   `qkv_rope`): 6.40 us FP16 / 4.72 us INT8, vs 5.55 / 4.03 for the plain QKV GEMV
   plus a 1.4 us RoPE kernel.
2. **Attention split + combine in one launch** (`DecodeAttention(fused=True)`).
   Each active split program increments a per-KV-head counter (`tl.atomic_add`,
   acq_rel, GPU scope) after writing its partial softmax state; the last to arrive
   merges the partial states of its KV head's 7 query heads (online max/sum merge,
   loads with `.cg` because L1 is not coherent) and resets the counter. The split
   kernel goes from 2.80 to 3.70 us; the 1.41 us combine launch is gone.

Tests: `tests/test_triton_kernels.py`, 81 cases (fused QKV vs GEMV + `rope_kv_write`
for FP16/INT8 and three configs; fused vs split+combine attention, 3 calls in a row
with the counter checked back at 0).

Nsight Systems, INT8 (`profile_engine.ps1 -Weights int8`): 125 kernels per token
(was 173), 1318 us per token (was 1373), intra-token gaps 24.7 us (was 37.0).

Back to back, `scripts/compare_quant.ps1 -Rounds 3` (`results/compare_quant.json`):

| Runtime | Weights | Round 1 | Round 2 | Round 3 |
|---|---|---|---|---|
| llama.cpp, flash attn | F16 | 326.4 | 328.4 | 328.2 |
| llama.cpp, flash attn | Q8_0 | 545.5 | 550.3 | 549.4 |
| llama.cpp, flash attn | Q4_K_M | 568.7 | 574.0 | 572.8 |
| engine, Triton | FP16 | 483.3 | 487.0 | 486.3 |
| **engine, Triton** | **INT8 g128** | **636.8** | **677.9** | **662.4** |

Engine FP16 / llama.cpp F16: 1.48x (85-86% of the 569 tok/s roofline). Engine INT8 /
Q8_0: 1.17-1.23x; / Q4_K_M: 1.12-1.18x. A separate `engine_decode.py` run: FP16 494.5
tok/s (86.9% of roofline), INT8 694.5 (62.0% of ~1120).

Perplexity (F16 protocol) after the fusions: engine Triton FP16 13.7854, PyTorch
FP16 13.7880 (top-1 99.76% equal), INT8 13.7856 (top-1 97.87% equal). Greedy tokens
vs transformers: FP16 54/128 (the exact tie of F10), INT8 16/128.

What is left per token in INT8 (profile above): gate+up 20.4 us x 24, down 11.5 x 24,
LM head 261, QKV+RoPE 4.9 x 24, o_proj 3.5 x 24, attention 3.7 x 24. Next: the large
GEMVs at 390-450 GB/s in INT8 vs 555 for the LM head (gate+up, down), and a
persistent kernel to remove the remaining per-launch cost (phase 4).


## F20. ExLlamaV3 on this model is host-bound (380-450 tok/s); an L2 prefetch would not help the small GEMVs

**ExLlamaV3 baseline.** Official exllamav3 1.7.5 Windows wheel (cu132, torch 2.13) in
a separate venv (`.venv-exl3`, docs/SETUP.md); the model converted with its own
`convert_model` at 8.0 bpw (head 8 bits) and 4.0 bpw (head 6 bits).
`bench/exl3_bench.py`: ExLlamaV3's `Generator`, greedy, 128 new tokens, decode time
= t(128) - t(1), after a 1.5 s warm-up. Perplexity with the F16 protocol (one forward
per 512-token chunk; EXL3 has no separate decode format). Tokenization matches
transformers (298938 tokens).

| Runtime | Weights | tok/s (3 rounds, back to back) | PPL |
|---|---|---|---|
| ExLlamaV3 1.7.5 | EXL3 8.0 bpw | 403.9 / 404.9 / 379.3 | 13.7852 |
| ExLlamaV3 1.7.5 | EXL3 4.0 bpw | 443.8 / 452.0 / 416.0 | 14.0798 |
| llama.cpp b13554 | Q8_0 | 540.8 / 544.1 / 553.3 | 13.8351 |
| llama.cpp b13554 | Q4_K_M | 569.7 / 571.0 / 572.3 | 14.0625 |
| engine, Triton (F19 kernels) | INT8 g128 | 633.4 / 663.0 / 615.9 | 13.7856 |

(`scripts/compare_quant.ps1` now includes ExLlamaV3; this run's file was later
overwritten by F21's.) 4.0 bpw is only ~10% faster than 8.0 bpw while reading half
the weight bytes, so for a 0.5B model ExLlamaV3's time per token is dominated by fixed
per-token cost (host-side generator and launches), not by weight traffic. This is an
inference from the scaling, not a profile. ExLlamaV3's reputation (faster than
llama.cpp on NVIDIA, docs/RELATED_WORK.md) comes from 7B+ models, where weight traffic
dominates; it does not transfer to a 0.5B model. EXL3 quality at 8 bpw equals FP16,
like the engine's INT8; at 4 bpw it matches Q4_K_M.

A standalone first run of the 4.0 bpw model read 256 tok/s (`results/exl3_bench.json`
keeps it); inside the back-to-back runs it read 416-452. Unexplained; the back-to-back
numbers are the ones compared.

**L2 prefetch hypothesis, rejected.** docs/RELATED_WORK.md [4] attributes megakernel
gains to overlapping the next operation's loads. Upper bound measured here: the INT8
o_proj GEMV takes 3.32 us with its weights in DRAM and 2.96 us with them already in
L2 (down: 10.55 vs 10.18). An explicit `prefetch.global.L2` kernel before o_proj gives
the same ~3.0 us. Prefetching small-GEMV weights during attention would therefore save
at most ~0.36 us x 24 layers, under 1% of a token: the small GEMVs are bound by the
per-kernel fixed cost (an empty graph-launched kernel is 1.23 us, F18), not by DRAM.

## F21. Scaling INT8 products once per group: engine INT8 1.35x llama.cpp Q8_0, 1.8x ExLlamaV3

The INT8 GEMV multiplied every weight by its group scale (a gathered load and a
multiply per weight). Now, when BLOCK_K is a multiple of the group (128), the products
of each group are summed first and scaled once (`_group_dot`: reshape the tile to
[BLOCK_N, BLOCK_K/128, 128], sum, multiply by the [BLOCK_N, BLOCK_K/128] scales, sum).
One scale load and multiply per 128 weights instead of per weight; the GEMV becomes
closer to a pure stream of bytes. Tests: 81 pass (both paths, all configs).

`bench/gemv_shapes.py` after re-tuning, INT8 (before = F18 run):

| Shape | INT8 us before -> after | GB/s after | vs FP16 |
|---|---|---|---|
| QKV 1152 x 896, + RMSNorm | 4.09 -> 3.88 | 270 | 1.36x |
| o_proj 896 x 896 | 3.50 -> 3.17 | 257 | 1.36x |
| gate+up 2 x 4864 x 896, + RMSNorm + SiLU*up | 19.54 -> 17.97 | 493 | 1.82x |
| down 896 x 4864 | 11.47 -> 9.98 | 443 | 1.69x |
| LM head 151936 x 896, + RMSNorm | 249.04 -> 244.94 | 564 | 1.94x |

Nsight Systems, INT8 engine: 1318 -> 1224 us per token (817 tok/s at the median
period), 125 kernels.

Back to back, `scripts/compare_quant.ps1 -Rounds 3` (`results/compare_quant.json`):

| Runtime | Weights | Round 1 | Round 2 | Round 3 | PPL |
|---|---|---|---|---|---|
| llama.cpp b13554 | F16 | 328.9 | 335.5 | 335.4 | 13.789 |
| llama.cpp b13554 | Q8_0 | 554.4 | 562.4 | 561.0 | 13.835 |
| llama.cpp b13554 | Q4_K_M | 574.7 | 586.7 | 584.7 | 14.063 |
| ExLlamaV3 1.7.5 | EXL3 8.0 bpw | 418.1 | 418.8 | 417.5 | 13.785 |
| ExLlamaV3 1.7.5 | EXL3 4.0 bpw | 467.4 | 465.1 | 412.7 | 14.080 |
| engine, Triton | FP16 | 499.1 | 494.7 | 499.0 | 13.785 |
| **engine, Triton** | **INT8 g128** | **756.1** | **754.9** | **756.1** | **13.785** |

Engine INT8 vs llama.cpp Q8_0: 1.34-1.36x; vs Q4_K_M: 1.29-1.32x; vs ExLlamaV3 8.0
bpw: 1.80-1.81x; at the lowest perplexity of the quantized formats (equal to FP16).
Engine FP16 vs llama.cpp F16: 1.47-1.52x. INT8 at 67% of its ~1120 tok/s roofline.
Perplexity rerun after the change (`results/perplexity.json`): Triton FP16 13.7854,
PyTorch FP16 13.7858, INT8 13.7851 (top-1 97.85% equal to FP16).

The INT8 engine's speed in this comparison jumped more (616-663 -> 755) than the 94 us
saved per token predicts (~7%); part of the earlier spread was run-to-run variance
(F13), and this run's rounds agree within 0.2%.

Remaining per token (profile): gate+up 17.8 us x 24, LM head 244, down 10.0 x 24,
QKV+RoPE 4.5 x 24, attention 3.7 x 24, o_proj 3.2 x 24, ~25 us of gaps. Ideal for the
bytes at 562 GB/s: ~893 us. The gap (~330 us) is now spread over per-kernel fixed
costs (125 kernels) and the last 10-20% of bandwidth in gate+up and down.

## F22. A grid barrier costs 0.57 us, a CUDA-graph kernel boundary 0.68 us: a megakernel's barriers alone would save ~1%

Question for phase 4: a persistent megakernel replaces kernel boundaries with grid-wide
barriers. `bench/grid_sync.py` measures both with no work in between: a CUDA graph of N
empty Triton kernels vs one persistent Triton kernel crossing N barriers (atomic
counter, acquire/release; Triton has no cooperative `grid.sync`), N = 64-256, cost per
step from the slope (`results/grid_sync.json`):

| Blocks | Graph boundary us/step | Grid barrier us/step |
|---|---|---|
| 48 (one per SM) | 0.675-0.699 | 0.558-0.589 |
| 96 | 0.649-0.699 | 0.577-0.584 |

The empty-kernel boundary here (0.68 us) is below F5's 1.2 us, which used PyTorch
kernels with more blocks and arguments. A barrier saves ~0.11 us per step: replacing
the engine's 125 kernels per token with barriers would save ~14 us of ~1224 us (~1%).
An independent CUDA measurement on an RTX 3090 (MegaQwen, see RELATED_WORK) is
consistent: 0.73 us per cooperative `grid.sync()` vs 0.83 us per kernel in a CUDA graph.

Consequence: on Ampere, with CUDA graphs already in place, a megakernel pays only
through what the barrier lets it overlap (loading the next weights while waiting),
not through removing launches. F20 bounds prefetch into L2 at < 1%; prefetch into
registers/shared memory before the barrier is the remaining untested form.

## F23. Second model (Qwen2.5-1.5B): INT8 lead holds (1.32-1.49x Q8_0), FP16 lead shrinks (1.11-1.27x); Q4_K_M now ahead of INT8

Same architecture, 3x the weights (hidden 1536, 28 layers, head_dim 128, 3.1 GB FP16).
No engine change was needed: the scripts take `--model` (`engine/models.py`), the GEMV
sweep ran for the new shapes (`results/tune_gemv_qwen2.5-1.5b.json`; large matrices
550-574 GB/s, at the 562 GB/s of F1), GGUFs and EXL3 files were made from the same
safetensors. FP16 decode matches transformers 128/128 tokens.

Back to back, `scripts/compare_quant.ps1 -Rounds 3 -Model Qwen2.5-1.5B-Instruct`
(`results/compare_quant_qwen2.5-1.5b.json`), tok/s; perplexity from
`results/perplexity_qwen2.5-1.5b.json`, `results/llama_perplexity_qwen2.5-1.5b.json`,
`results/exl3_bench.json` (same protocol as F16):

| Runtime | Weights | Round 1 | Round 2 | Round 3 | Roofline | PPL |
|---|---|---|---|---|---|---|
| llama.cpp b13554 | F16 | 131.9 | 124.3 | 125.3 | 182 | 9.0263 |
| llama.cpp b13554 | Q8_0 | 215.6 | 198.5 | 196.8 | ~341 | 9.0343 |
| llama.cpp b13554 | Q4_K_M | 331.9 | 314.6 | 311.5 | ~570 | 9.4820 |
| ExLlamaV3 1.7.5 | EXL3 8.0 bpw | 178.1 | 178.0 | 117.6 | - | 9.0169 |
| ExLlamaV3 1.7.5 | EXL3 4.0 bpw | 224.0 | 231.1 | 258.3 | - | 9.1430 |
| engine, Triton | FP16 | 146.8 | 157.7 | 157.3 | 182 | 9.0218 |
| **engine, Triton** | **INT8 g128** | **284.5** | **285.5** | **293.0** | 359 | **9.0278** |

Per round: engine FP16 vs llama.cpp F16 1.11 / 1.27 / 1.26x (81-87% vs 68-73% of
roofline); engine INT8 vs Q8_0 1.32 / 1.44 / 1.49x (79-82% vs 58-63%); engine INT8 vs
Q4_K_M 0.86 / 0.91 / 0.94x. Rooflines are weight bytes (GGUF file size for llama.cpp)
at 562 GB/s. ExLlamaV3 is noisy here (round 3 of 8.0 bpw; 112 / 158 tok/s when run
alone in `exl3_bench.py`), still host-bound as at 0.5B (F20).

What this says:
- As RELATED_WORK predicted, the FP16 lead shrinks with model size (1.47-1.52x at
  0.5B, 1.11-1.27x here): llama.cpp's FP16 is already at ~70% of roofline at 1.5B and
  its fixed costs weigh less. The engine's INT8 share of roofline rises (67% at 0.5B
  -> 79-82%) and FP16 stays at 81-87% (87-88% at 0.5B): the fixed per-token costs
  are a similar number of kernels spread over 3x the bytes.
- The INT8 lead does not shrink: llama.cpp Q8_0 stays at ~60% of its roofline at both
  sizes, so its gap is in the Q8_0 kernels, not in fixed costs.
- At 1.5B, Q4_K_M (0.99 GB) is 6-14% faster than engine INT8 (1.78 GB with scales),
  at clearly worse perplexity (9.48 vs 9.03). An INT4 path is now the way to lead in
  speed at equal or better quality (ROADMAP phase 3).
- Engine INT8 costs +0.006 PPL over FP16 here (llama.cpp Q8_0: +0.008), top-1 98.1%
  equal to FP16. The perplexity run of INT8 took 946 s vs 128 s for FP16: it was the
  third engine in one process, the earlier ones were not freed and the driver spilled
  GPU memory to system RAM (see F25). Perplexity values are unaffected; decode timings
  above run one engine per process at 79-87% of roofline, so they did not spill.

**Rerun after F25's memory fixes** (the engine's load peak had exceeded the free GPU
memory for this model, so the engine rows above are low). `compare_quant.ps1 -Rounds 3
-Model Qwen2.5-1.5B-Instruct`, tok/s per round:

| Runtime | Weights | Round 1 | Round 2 | Round 3 |
|---|---|---|---|---|
| llama.cpp b13554 | F16 | 139.2 | 138.6 | 138.1 |
| llama.cpp b13554 | Q8_0 | 249.2 | 216.0 | 214.6 |
| llama.cpp b13554 | Q4_K_M | 346.8 | 344.6 | 344.2 |
| ExLlamaV3 1.7.5 | EXL3 8.0 bpw | 172.2 | 162.1 | 136.7 |
| ExLlamaV3 1.7.5 | EXL3 4.0 bpw | 236.6 | 260.5 | 239.3 |
| engine, Triton | FP16 | 172.7 | 172.6 | 172.6 |
| **engine, Triton** | **INT8 g128** | **311.8** | **311.6** | **311.7** |

Engine FP16 1.24-1.25x llama.cpp F16 at 95% of roofline; INT8 1.25-1.45x Q8_0 at 87%
of roofline; Q4_K_M 1.10-1.11x engine INT8. The conclusions above stand; the engine is
~10% faster than first measured. The same rerun for 0.5B (`results/compare_quant.json`):
engine FP16 1.49-1.50x llama.cpp F16, INT8 1.41-1.42x Q8_0 and 1.35-1.37x Q4_K_M.

## F24. Loading the next weights before the barrier: ~0.4-0.7 us per op over the same kernel unpersisted, ~0 over the tuned GEMV

F22 leaves overlap as the only way a persistent kernel can pay on sm_86 (no PDL).
`bench/persistent_chain.py` measures the known form of it (RELATED_WORK: ThunderKittens,
Cohere, AutoMegaKernel): a chain of 96 dependent square FP16 GEMVs (distinct weights,
streamed from DRAM), same tiling (BLOCK_N rows x all K in registers per block) three
ways: separate kernels in a CUDA graph; one persistent kernel with a grid barrier per
step; the same with the next step's weight tile loaded before the barrier. All three
match a reference chain (max rel. error 1.7e-3 / 3.4e-3). The tuned engine GEMV
(`tk.gemv`, separate kernels) is timed in the same run. Best BLOCK_N per variant,
us per step (`results/persistent_chain_n{896,1536}.json`; n=896 is o_proj of the 0.5B
model, 1536 that of the 1.5B):

| n | Graph, same code | Persistent | Persistent + prefetch | Engine GEMV (tuned) |
|---|---|---|---|---|
| 896 (1.6 MB) | 4.87 (BLOCK_N 8) | 4.57 | **4.14** | 4.27 |
| 1536 (4.7 MB) | 10.68 (16) | 11.05 | 10.27 | **9.75** |

- Over the same code as separate kernels, prefetching saves 0.73 us (896) and 0.41 us
  (1536) per op; without prefetch the persistent form saves 0.30 us at 896 and loses
  0.37 us at 1536 (BLOCK_N 16: 96 blocks, two per SM share the barrier).
- Against the tuned separate GEMV it gains 0.13 us at 896 and loses 0.52 us at 1536.
  One persistent kernel needs one block shape for every op; the tuned kernels each get
  their own (F17), and that is worth as much as the overlap.
- Residency limits the design: every block must be resident or the barrier deadlocks.
  BLOCK_N 8 at n=1536 (192 blocks, 166 registers/thread with prefetch, 3 blocks/SM)
  does; BLOCK_N 32 with prefetch spills registers (135 us/step). The script now checks
  residency from the compiled kernel before launching.

Upper bound for a hand-written megakernel on this GPU: ~0.4-0.7 us x ~125 ops =
50-90 us per token for the 0.5B INT8 engine (4-7% of 1224 us), less on larger models
where the same ops are longer, and only if each op keeps its tuned tiling. Phase 4
(CUDA C++ megakernel) is deprioritised against that cost.

## F25. Long context: the engine's lead had collapsed past 8k tokens (attention merge); fixed, it holds to 32k. Two memory traps fixed

Earlier comparisons decoded after a prompt of < 200 tokens. `bench/long_context.py`
fills the KV cache with D tokens of WikiText-2 and times 128 decoded tokens, engine
and `llama-bench -d D` alternating per depth (one engine per process, see below).

**Before** (`results/long_context_before_f25.json`, Qwen2.5-0.5B), engine / llama.cpp:

| D | FP16 | INT8 vs Q8_0 |
|---|---|---|
| 512 | 1.45x | 1.46x |
| 2048 | 1.38x | 1.33x |
| 8192 | 1.14x | 1.01x |
| 16384 | 0.88x | 0.79x |
| 32768 | 0.55x | 0.43x |

At 32k the engine spent ~5.8 ms more per token than at 512 to read ~0.4 GB of KV
cache (~7% of bandwidth). Cause: the decode attention (F15, F19) used one split per 64
cached positions, so at 32k each KV head had 512 partial states, merged serially by
the one program that arrived last.

**Fix** (`engine/triton_kernels.py`, flash-decoding with a run-time split length):
the grid stays fixed at `MAX_SPLITS` splits per KV head (one CUDA graph for every
position); each split loops over ceil(n_tiles / MAX_SPLITS) tiles of 64 positions with
an online softmax, so there are never more than MAX_SPLITS states to merge. Short
contexts (<= MAX_SPLITS tiles) run exactly as before. Split-cap sweep, FP16 0.5B,
tok/s (`results/attn_splits_sweep.json`):

| D | 8 | 16 | 24 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|
| 2048 | 470.9 | **472.7** | 464.0 | 464.3 | 444.1 | | |
| 8192 | 425.4 | **439.7** | 432.4 | 427.4 | 402.2 | 387.3 | 328.1 |
| 32768 | 286.4 | **348.8** | 343.2 | 338.8 | 312.0 | 271.2 | 238.6 |

MAX_SPLITS = 16 (tuned with 2 KV heads; models with more KV heads get more programs
per split count and may prefer fewer). Tests: 8 new long-context cases (online softmax
over several tiles, full cache, non-power-of-2 split count, fused and separate merge).

**After**, engine / llama.cpp, tok/s (`results/long_context.json`,
`results/long_context_qwen2.5-1.5b.json`):

| D | 0.5B FP16 | 0.5B INT8 vs Q8_0 | 1.5B FP16 | 1.5B INT8 vs Q8_0 |
|---|---|---|---|---|
| 512 | 472.8 / 320.3 = 1.48x | 805.8 / 546.9 = 1.47x | 171.9 / 127.4 = 1.35x | 271.1 / 172.7 = 1.57x |
| 2048 | 470.3 / 324.9 = 1.45x | 766.6 / 533.7 = 1.44x | 169.4 / 125.8 = 1.35x | 272.0 / 223.6 = 1.22x |
| 8192 | 439.8 / 303.7 = 1.45x | 687.3 / 480.9 = 1.43x | 160.2 / 120.9 = 1.33x | 245.7 / 205.9 = 1.19x |
| 16384 | 406.5 / 282.3 = 1.44x | 609.2 / 437.6 = 1.39x | 150.0 / 113.7 = 1.32x | 221.1 / 185.3 = 1.19x |
| 32768 | 348.1 / 254.9 = 1.37x | 468.3 / 373.0 = 1.26x | 134.0 / 74.1 = 1.81x | 181.8 / 142.5 = 1.28x |

The 1.5B INT8 rows are a second run (llama.cpp Q8_0 itself varied 173-224 tok/s
between depths there); compare within a row only. llama.cpp's memory use at 32k was
not checked; its 1.5B F16 drop at 32k (114 -> 74 tok/s) is unexplained.

**Memory trap 1: silent spill to system RAM.** The first long-context run created
engines one after another in one process; they were not freed (graphs and caches keep
them alive), allocations reached 13 GB on the 8 GB card, and the Windows driver's
sysmem fallback put the excess in system RAM with no error: decode ran up to 10x
slow. Every engine run now has its own process, reports its peak reservation and is
flagged `spilled` above the memory free at its start (~6.9 GB here; the desktop uses
~1 GB). The INT8 perplexity run of F23 (946 s) was the same effect.

**Memory trap 2: load and quantization peaks.** The engine loaded the BF16 checkpoint
to the GPU and converted it there (both copies at once: 6.2 GB for 1.5B), and the INT8
engine kept the FP16 weights for prefill (3.1 + 1.8 GB) and quantized each matrix in
one piece (the LM head's FP32 temporaries alone ~2 GB). Now: conversion on the CPU;
INT8 drops the FP16 matmul weights as it quantizes (prefill dequantizes one matrix at
a time, so the prompt's KV cache now comes from the INT8 weights too; exactness of
that path: `tests/test_engine_int8.py`); quantization in 64 MB row slices. Peak for
1.5B INT8: 7.66 -> 5.14 GB. The 1.5B engine numbers in F23 were measured with the
load peak above the free memory and were low: see F23's rerun below.

## F26. Where llama.cpp Q8_0 loses: not in its matvec kernels, but in the work around them; llama-bench is its best case

Hypothesis checked: Q8_0 blocks are 34 bytes (32 int8 + an fp16 scale), so llama.cpp's
MMVQ reads weights with 2-byte loads (`get_int_b2`), while the engine stores INT8 rows
contiguously with separate scales. Nsight Systems, `scripts/profile_llama.ps1 -Quant
q8_0 -Model ...` and `scripts/profile_engine.ps1 -Backend triton -Weights int8 -Model ...`
(now with a 1.5 s warm-up; without it the engine profile showed half its speed, F17),
`results/nsys_llama_q8_0_<model>.json`, `results/nsys_engine_int8_<model>.json`.

On large matrices llama.cpp's Q8_0 kernels are about as fast as the engine's (0.5B):
LM head 257 us for 145 MB (~562 GB/s; engine 564 GB/s), gate+up 19.1 us (~484 GB/s;
engine 493), down 10.8 us (~431 GB/s; engine 443). The 2-byte loads do not limit them.
The aggregate Q8_0 matvec bandwidth is 418 GB/s at 0.5B, 482 at 1.5B and 515 for
Llama-3.2-1B because small matrices weigh more at small hidden sizes.

Per token, llama.cpp Q8_0 (median, us):

| Model | Period | Matvec | Norm + act. quant + RoPE + KV write | Attention | Gaps | GPU idle (host) | Kernels |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | 2122 | 1255 | 286 | 174 | 77 | 283 | 365 |
| Qwen2.5-1.5B | 4214 | 3406 | 345 | 243 | 88 | 150 | 425 |
| Llama-3.2-1B | 3041 | 2548 | 206 | 107 | 42 | 144 | 245 |

Engine INT8 (same captures; Nsight inflates Triton kernels, F13 pitfalls): period
1431 / 3470 / 2602 us, 125 / 145 / 85 kernels, gaps 44 / 36 / 15 us, GPU idle 3 us;
norm, RoPE and KV write are inside the GEMVs and there is no activation quantization.

So the engine's lead is structural: (1) no host round trip per token (llama.cpp copies
~600 KB of logits and samples on the CPU: 144-283 us of idle GPU per token), (2) the
small per-layer kernels fused into the GEMVs (206-345 us), (3) fewer launch gaps. Its
matvec kernels are not the problem, so a faster Q8_0 kernel would not be the useful
upstream contribution.

Baseline fairness: llama-bench decodes without sampling. Real generation with
`llama-completion` (greedy, 1500 tokens) runs 440-482 tok/s vs llama-bench 507 (tg1500)
and 555-559 (tg128) on the same 0.5B Q8_0 GGUF; llama.cpp's backend sampling
(`--backend-sampling`, experimental since late 2025) made no difference here
(`results/llama_generation_sampling.json`). Comparisons against llama-bench are
therefore llama.cpp's best case.

Llama-3.2-1B (third model, second family; `--model Llama-3.2-1B-Instruct`: no QKV
bias, Llama 3 RoPE scaling, GQA 32/8, head_dim 64). FP16 decode matches transformers up
to token 25, where the reference's top-2 logits differ by 0.0156 (one FP16 step at
that magnitude; median gap 1.61). `compare_quant.ps1 -Rounds 3`, tok/s
(`results/compare_quant_llama-3.2-1b.json`), perplexity (`results/perplexity_llama-3.2-1b.json`,
`results/llama_perplexity_llama-3.2-1b.json`; `bench/perplexity.py` now puts BOS at each
chunk start like llama-perplexity when the tokenizer adds one):

| Runtime | Weights | Round 1 | Round 2 | Round 3 | Roofline | PPL |
|---|---|---|---|---|---|---|
| llama.cpp | F16 | 197.4 | 169.4 | 174.1 | 227 | 14.1717 |
| llama.cpp | Q8_0 | 328.5 | 335.1 | 339.0 | ~425 | 14.1768 |
| llama.cpp | Q4_K_M | 472.8 | 455.7 | 480.5 | ~696 | 14.6737 |
| engine | FP16 | 200.5 | 204.7 | 210.9 | 228 | 14.1617 |
| **engine** | **INT8 g128** | **404.5** | **398.8** | **386.4** | 448 | 14.1866 |

Engine FP16 1.02-1.21x llama.cpp F16, INT8 1.14-1.23x Q8_0 (86-90% of roofline vs
llama.cpp Q8_0's 77-80%). The lead is smaller than on Qwen: llama.cpp runs this model
as one graph per token with fewer kernels (245), and its matvecs are efficient at
hidden size 2048. Here INT8 g128 costs more perplexity than Q8_0 (+0.025 vs +0.005 over
each one's FP16): group 128 is coarser than Q8_0's 32. Open item: in the GEMV sweep the
fused-RoPE QKV problem in FP16 times at a flat ~45.5 us for every config (277 GB/s, vs
24.3 us without RoPE; INT8 with RoPE 15.1 us; `results/tune_gemv_llama-3.2-1b.json`).
A flat time across configs points at the sweep's setup rather than the kernel, and the
FP16 engine runs at 88-92% of roofline, which leaves no room for a 340 us/token loss;
not yet explained.

## F27. Up to 8-16 tokens cost the same weight read as one: the headroom for multi-token decoding

`bench/multi_token_cost.py`: every weight matrix of the model (real shapes, all layers +
LM head, random FP16 values) multiplied by k activation rows with cuBLAS inside one CUDA
graph, after a 1.5 s warm-up; time per step relative to k = 1
(`results/multi_token_cost.json`, `results/multi_token_cost_qwen2.5-1.5b.json`):

| k tokens | 1 | 2 | 4 | 8 | 12 | 16 | 24 | 32 | 64 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B (988 MB) | 1.00 | 1.02 | 1.02 | 1.04 | 1.18 | 1.18 | 1.29 | 1.21 | 1.41 |
| Qwen2.5-1.5B (3087 MB) | 1.00 | 1.06 | 0.99 | 1.00 | 1.01 | 1.02 | 1.09 | 1.23 | 1.16 |

At batch 1 the GPU can check 8 (0.5B) to 16 (1.5B) candidate tokens for the price of
one: a step stays bound by streaming the weights. Any scheme that proposes tokens which
are often right (speculative decoding with a draft model, n-gram lookup, Jacobi /
lookahead decoding) can convert this into tokens per second; the open question is
where the proposals come from and what they cost. cuBLAS reaches 446-481 GB/s here, so
the absolute times are above the engine's; the ratios are the result.

## F28. Speculative decoding: Qwen2.5-0.5B predicts Qwen2.5-1.5B well, but llama.cpp's speculative mode is slower here; the engine's costs leave a ~1.45x estimate

**Acceptance, offline** (`bench/spec_sim.py`, 8 chat prompts: explanation, advice, code
writing, code fixing, summary, rewrite, arithmetic, list; target Qwen2.5-1.5B INT8
greedy, up to 256 tokens each; `results/spec_sim_qwen2.5-1.5b.json`). Greedy speculative
decoding returns exactly the target's greedy text, so the simulation replays that text:
each step accepts the longest correct prefix of k proposed tokens plus the target's own
next token. Tokens per target pass, all prompts:

| Proposer | k = 2 | k = 4 | k = 6 | k = 8 |
|---|---|---|---|---|
| n-gram lookup in prompt + output (no model) | 1.31 | 1.38 | 1.40 | 1.41 |
| Qwen2.5-0.5B INT8 draft | 2.58 | 3.81 | 4.68 | 5.15 |
| n-gram if a >= 2-token match, else draft | 2.46 | 3.50 | 4.24 | 4.81 |

The 0.5B model agrees with the 1.5B on most tokens (k = 4: 2.8 of 4 drafts accepted).
n-gram lookup only pays on copy-heavy tasks (rewrite 4.1, summary 3.0 tokens per step
at k = 4; open chat 1.1).

**llama.cpp's speculative mode** (`bench/llama_spec.py`: llama-server, Q8_0 target and
draft, flash attention, greedy, one fresh server per prompt; `results/llama_spec_qwen2.5-1.5b.json`):

| llama.cpp b13554 | tok/s, all prompts |
|---|---|
| no speculation | 201.9 |
| draft 0.5B, `--spec-draft-n-max 4` | 139.2 |
| draft 0.5B, `--spec-draft-n-max 8` | 113.1 |
| `--spec-type ngram-simple` | 208.4 (rewrite prompt 354) |

With a draft model llama.cpp is 31-44% *slower* on this GPU: 56% of its drafts are
accepted (1096 of 1968 at n-max 4), each draft token costs ~40% of a target token, and
its multi-token verify is not free. Two outputs differ slightly from the non-speculative
run (231 and 128 tokens instead of 256 and 143).

**Estimate for the engine** (`results/spec_estimate_qwen2.5-1.5b.json`): target pass
3.21 ms (311.7 tok/s INT8), verify of k + 1 <= 9 tokens at 1.05x one token (F27 measured
~1.00x with cuBLAS), draft step 1.27 ms (788 tok/s): draft k = 4 gives ~451 tok/s, 1.45x
the engine and ~2.2x llama.cpp without speculation. The estimate holds only if a k-token
INT8 kernel keeps the GEMV's bandwidth and the whole loop (draft, verify, accept) stays on
the GPU without a host round trip per step, which is what this engine already does for one
token. Not built yet.

**Measurement trap:** one long-lived llama-server process fell from ~215 to ~120 tok/s
after a few requests, mid-generation, while a 40 s engine run on the same GPU held a steady
rate (power-capped at ~287 W, no thermal slowdown). Each prompt now gets a fresh server.

## F29. On-GPU speculative decoding: 1.29x the engine's own decode (up to 1.55x), ~2x llama.cpp on the same prompts

`engine/speculative.py`, `bench/spec_decode.py`; target Qwen2.5-1.5B INT8, draft
Qwen2.5-0.5B INT8, the 8 prompts of F28, 256 tokens each, decode only (prefill
excluded for every method), 1.5 s warm-up per method and prompt
(`results/spec_decode_qwen2.5-1.5b.json`).

What was built:

- `mm_int8`: INT8 group-128 weights x up to 16 activation rows on tensor cores (tl.dot;
  weights dequantized in registers), optional split-K and a residual-add epilogue.
  `bench/tune_mm_int8.py` sweeps its launch configs per shape (`engine/mm_int8_configs.json`):
  520-546 GB/s on the large matrices, 166-309 GB/s on the small ones
  (`results/tune_mm_int8*.json`).
- `forward_multi`: a T-token forward over the KV cache with `mm_int8`, a split-KV
  attention kernel for T query positions (each row masked to its own position), one
  kernel for bias + RoPE + KV write from the pair-ordered QKV rows, one for SiLU x up.
  Cost relative to the 1-token decode graph: 1.5B 3.9 / 4.0 / 4.3 ms for T = 2 / 5 / 9
  vs 3.2 ms; 0.5B 1.7 / 1.8 / 1.9 ms vs 1.2 ms. (First version, with PyTorch ops and
  fp32 attention over the whole cache: 4.6-5.4 ms for the 1.5B.)
- `SpecDecoder`: one CUDA graph per round. The draft runs a 2-token pass over the last
  two committed tokens (this also covers the KV entry of a fully accepted round's last
  draft), then k - 1 single steps; the target verifies [last token, k drafts] in one
  pass; the matching prefix and the target's next token are committed on the GPU. The
  host reads the position every 8 rounds.

| Prompt | Plain engine | Speculative, k = 4 | Speedup | Tokens per round |
|---|---|---|---|---|
| chat_explain | 311.8 | 340.2 | 1.09x | 3.19 |
| chat_advice | 310.8 | 360.2 | 1.16x | 3.39 |
| code_write | 310.6 | 481.4 | 1.55x | 4.55 |
| code_fix | 309.5 | 414.8 | 1.34x | 3.93 |
| summarize | 308.1 | 392.7 | 1.27x | 3.75 |
| rewrite | 308.2 | 461.0 | 1.50x | 4.42 |
| math | 309.3 | 462.5 | 1.50x | 4.42 |
| list | 309.4 | 342.6 | 1.11x | 3.25 |
| **all (time-weighted)** | **309.7** | **400.0** | **1.29x** | |

k = 3: 390.8, k = 5: 379.7, k = 6: 379.9 tok/s overall. Output: identical to the plain
engine except where the target's top-2 logits differ by <= 0.078 (3 prompts, the same
positions for every k): the k-token and 1-token kernels round differently, which flips
near-ties (same rule as F10). On the same prompts llama-server measured 201.9 tok/s
without speculation and 113-139 with this draft model (F28); its numbers are the server's
own decode timings, ours are timed around the decode, so the ~2x is indicative.

Remaining round cost, k = 4: draft 2-token pass 1.7 ms + 3 draft steps 3.6 ms + verify
4.0 ms = 9.3 ms for 3.2-4.5 tokens. The draft is now the largest share.

Bugs found on the way, both silent: Qwen2's QK biases overflowed fp16 attention scores
(NaN logits, every draft "accepted"); a split-K choice that cut the 0.5B's 38 scale
groups unevenly read past them (wrong KV, low acceptance). `tests/test_speculative.py`
covers both kernels, the multi-token forward and the loop's output.

## F30. Parallel answers at batch-1 cost: 16 answers per step cost 1.5x one; voting lifts Qwen2.5-1.5B from 72.7% to 85.3% on GSM8K, close to Qwen2.5-3B answering once

`engine/parallel.py` (ParallelSampler), `bench/parallel_votes.py`; first 300 GSM8K test
problems, Qwen chat template + "Please reason step by step, and put your final answer
within \boxed{}.", up to 512 new tokens, INT8 engines, answers sampled at temperature
0.7 on the GPU (Gumbel-max), majority vote over the first N of 16 samples
(`results/parallel_votes_qwen2.5-1.5b.json`, `results/parallel_votes_qwen2.5-3b.json`,
`results/parallel_votes_qwen2.5-3b_greedy.json`).

What was built: N sequences that share the prompt decode together, each with its own KV
cache (the prompt's KV is copied to every sequence after one prefill); one CUDA graph step
runs the batch through the F29 kernels (`mm_int8` with N activation rows; the attention
and QKV kernels gained a batch axis with a per-sequence cache stride and position).

Cost of one decode step (1.5B, ms): plain 1-token graph 3.20; N = 1 / 2 / 4 / 8 / 16
parallel: 3.85 / 3.91 / 4.11 / 4.41 / 4.82. Sixteen answers take 1.5x the time of one.
(An earlier timing of N = 16 at 7.1 ms included Triton compilation; repeat before
trusting a first measurement.)

| Model | Method | GSM8K accuracy | Seconds per problem |
|---|---|---|---|
| Qwen2.5-1.5B | 1 answer (greedy) | 72.7% | 1.14 (measured) |
| Qwen2.5-1.5B | vote of 4 | 80.0% | 1.42 |
| Qwen2.5-1.5B | vote of 8 | 83.3% | 1.62 |
| Qwen2.5-1.5B | vote of 16 | 85.3% | 1.88 (measured run: 2.20) |
| Qwen2.5-3B | 1 answer (greedy) | 87.0% | 2.14-2.25 (measured, two runs) |
| Qwen2.5-3B | vote of 4 | 91.0% | 2.69 |
| Qwen2.5-3B | vote of 8 | 91.3% | 2.95 |
| Qwen2.5-3B | vote of 16 | 93.0% | 3.82 (measured run: 3.74) |

Time for a vote of N < 16 = per-step cost at N x the longest of those N answers (one
must wait for the longest); greedy and the 16-sample runs are timed directly. The 3B
step costs were noisy (N = 1 timed slower than N = 4); its estimates carry that noise.

Reading: on this GPU the extra answers are almost free per step; the time cost comes
from waiting for the longest answer. Voting buys +12.6 points for the 1.5B at 1.9x
time and +4 points for the 3B at 1.25x (vote of 4). It does not beat a model twice the
size at the same time: 1.5B with 16 votes (85.3%, 2.2 s) is just below 3B answering
once (87.0%, 2.1-2.3 s), with half the weight memory (1.5B INT8 1.8 GB + 16 KV caches
0.5 GB vs 3B INT8 3.4 GB). Accuracy gains from voting (self-consistency) are known; the
measurement here is what they cost in time at batch 1 on a consumer GPU.

Engine change: checkpoints split in several safetensors files load, and INT8 engines
keep the FP16 matmul weights on the CPU until each one is quantized, so the 3B model
(6.2 GB in FP16) never sits whole on the 8 GB GPU.

Cascade, offline on the same data (`bench/cascade_sim.py`, `results/cascade_sim.json`):
1.5B votes over 4 or 8 answers, and the 3B (vote of 4) is called only when fewer than
`thr` of them agree. Best points: 87.7% at 2.16 s (23% escalated) and 89.3% at 2.51 s
(28%), against 3B alone at 87.0% / 2.14 s and 91.0% / 2.69 s. No better than the 3B by
itself, even with the threshold picked on the test problems, and it holds both models.

Precision of the F30 accuracies: with 300 problems the standard error is about 2 points
(85%) to 2.6 points (73%), so 85.3% vs 87.0% is not a resolved difference, nor are the
1-2 point steps between neighbouring vote sizes.

## F31. Stopping the vote when 3 of 8 answers agree: 21-22% less time than the full vote, accuracy within 1 point

F30's extra time is mostly waiting for the longest answer. `ParallelSampler.run` now
takes a `stop_when` callback that sees each answer as it finishes and can end the run.

Choosing the rule (`bench/early_vote_sim.py`, `results/early_vote_sim.json`; F30 samples,
GSM8K test problems 0-299): stopping only once the full vote can no longer change saves
12% at N = 8; stopping at the first 3 agreeing answers saves 20-22% and changed 2 of 300
votes for each model. With 16 answers, low thresholds do cost accuracy (3 agreeing:
-2.7 points on the 1.5B).

Measured on problems not used for the choice (`bench/early_vote.py`,
`results/early_vote_qwen2.5-{1.5b,3b}.json`; problems from 300 on; wall time including
prefill, a host check every 16 steps and answer extraction; early and full vote share
the same samples, the early time being the moment the rule fires):

| Model (problems) | Method | Accuracy (std. err.) | Seconds per problem |
|---|---|---|---|
| Qwen2.5-1.5B (500) | 1 answer (greedy) | 75.2% (1.9) | 1.06 |
| | **3 of 8 agree** | **80.8% (1.8)** | **1.38** |
| | full vote of 8 | 81.6% (1.7) | 1.77 |
| Qwen2.5-3B (250) | 1 answer (greedy) | 84.8% (2.3) | 2.10 |
| | **3 of 8 agree** | **89.2% (2.0)** | **2.52** |
| | full vote of 8 | 90.0% (1.9) | 3.18 |

- Against the full vote: -22% (1.5B) and -21% (3B) time. The early answer was right
  where the full vote was wrong on 2 and 1 problems, the reverse on 6 and 3: a small
  loss is likely, too small to resolve here.
- Against one answer: 1.30x the time for +5.6 points (1.5B; right-only 48 vs 20
  problems) and 1.20x for +4.4 points (3B; 19 vs 8, borderline at this sample size).
- On the 250 problems both models ran, the 1.5B with early voting scores 79.2% in 1.40 s
  and the 3B with one answer 84.8% in 2.10 s: a point between the two models, not a
  replacement for the larger one.

This works for tasks with a short comparable answer (a number); free text has no vote.
Stopping self-consistency early is a known idea; what is measured here is its wall time
when the answers run in parallel at batch-1 cost.

## F32. Parallel answers drafting for each other: a stopped vote of 8 takes 1.03x (1.5B) and 0.93x (3B) the time of one plainly decoded answer

Answers to one prompt repeat each other's phrases, so the text of the other answers can
serve as drafts with no draft model. Known idea: Li et al., "Speculative Decoding for
Multi-Sample Inference" (arXiv 2503.05330). Measured here: its wall time at batch 1 on a
consumer GPU, combined with the early stop of F31.

**Estimate first.** `bench/sibling_draft_sim.py` (`results/sibling_draft_sim.json`, 40
problems, 8 answers of the 1.5B) replays sampled answers with n-gram lookup (last 4, 3 or
2 tokens); `bench/mm_rows_cost.py` (`results/mm_rows_cost_qwen2.5-1.5b.json`) times the
matmuls of a step at the rows this needs:

| Guesses per answer (k) | Rows for 8 answers | Fewer steps, own text only | Fewer steps, all answers | Matmul time per step |
|---|---|---|---|---|
| 1 | 16 | 1.28x | 1.45x | 3.63 ms |
| 3 | 32 | 1.46x | 1.79x | 5.18 ms |
| 7 | 64 | 1.53x | 1.95x | 8.56 ms |

One guess fits the 16 rows the kernel already pads to, and wider passes give back what
they gain, so only k = 1 was measured in the engine.

**Built** (`engine/parallel.py`, `ParallelSampler(draft=...)`): the n-gram lookup over all
answers, the check and the per-answer advance run in the step's CUDA graph. Each position
is sampled from the model with fresh noise and a guess is kept only if it equals that
sample, so the distribution of the answers does not change. Finished answers are frozen
on the GPU.

Decode speed, 8 answers (`bench/sibling_draft.py`, `results/sibling_draft_*.json`):

| Model | ms per step, plain / drafted | Tokens per answer and step | ms per token of one answer | Gain |
|---|---|---|---|---|
| Qwen2.5-1.5B | 4.59 / 4.97 | 1.39 | 4.59 -> 3.59 | 1.28x |
| Qwen2.5-3B | 8.14 / 8.67 | 1.39 | 8.14 -> 6.22 | 1.31x |

End to end, same problems and method as F31 (`bench/early_vote.py --draft 1`,
`results/early_vote_qwen2.5-{1.5b,3b}_draft1.json`):

| Model (problems) | Method | Accuracy (std. err.) | Seconds per problem | F31, no drafting |
|---|---|---|---|---|
| Qwen2.5-1.5B (500) | 1 answer (greedy) | 75.2% (1.9) | 1.07 | 1.06 s |
| | **3 of 8 agree** | **82.2% (1.7)** | **1.10** | 80.8%, 1.38 s |
| | full vote of 8 | 82.0% (1.7) | 1.37 | 81.6%, 1.77 s |
| Qwen2.5-3B (250) | 1 answer (greedy) | 84.8% (2.3) | 2.08 | 2.10 s |
| | **3 of 8 agree** | **89.2% (2.0)** | **1.93** | 89.2%, 2.52 s |
| | full vote of 8 | 90.8% (1.8) | 2.40 | 90.0%, 3.18 s |

- Accuracy with and without drafting agrees within the sampling error, as it should.
- Against one answer: +7.0 points for 3% more time (1.5B; right-only 48 vs 13 problems),
  +4.4 points in 7% less time (3B; 18 vs 7, p about 0.04).
- **The one-answer baseline is plain decoding.** One answer can be sped up too: the 1.5B
  with a 0.5B draft model ran 1.50x faster on the math prompt of F29. Against that, the
  vote costs roughly 1.5x the time, not 1.03x. No such measurement exists for the 3B.
- Only for tasks whose answers can be compared (a number, a choice), and only one task
  was tested. Memory: 8 KV caches.

## F33. Models larger than VRAM: rejected on this machine. Passes of 32 rows made 11% faster; 3 guesses per answer now tie with 1

**Streaming a model that does not fit** (`bench/offload_probe.py`,
`results/offload_probe.json`). The idea: read the weights that stay in RAM over PCIe and
make each slow pass serve many drafted tokens of many answers. Set to go ahead only if it
promised 2x over llama.cpp running that part on the CPU.

- PCIe 4.0 x16 delivers 24.2 GB/s while the GPU multiplies. llama.cpp on the CPU alone
  reads about 18 GB/s of weights (Qwen2.5-1.5B Q8_0, 11.2 tok/s). That is 1.3x per pass.
- Drafting does not change the ratio for one answer: on the CPU 8 tokens already cost
  about as much as one (pp8 68-83 tok/s against 9-11 tok/s for single tokens).
- The machine has one 16 GB memory module with 1.8 GB free, so there is little room to
  hold such a model. The CPU figures are noisy for the same reason.
- With one answer the idea is also taken: SpecExec (arXiv 2406.02532), SubSpec (arXiv
  2509.18344).

A machine with more memory, or a comparison at 64 or more rows, where the CPU runs out of
arithmetic, could come out differently; neither was measured.

**Room left in VRAM.** The same probe reaches about 40 TFLOP/s in FP16 matmuls (cuBLAS)
and still reads weights at 317 GB/s with 128 rows. The engine's 8 answers with one guess
do about 10 TFLOP/s, 7 of them on tokens that are kept. The INT8 kernel was losing speed
above 16 rows, with launch configs tuned at 16:

| Change (1.5B) | Before | After |
|---|---|---|
| Matmuls of a 32-row step, configs tuned at 32 rows (`bench/tune_mm_rows.py`) | 5.76 ms | 4.34 ms |
| of which the LM head | 0.93 ms | 0.47 ms |
| Whole step, 8 answers, 3 guesses (32 rows) | 6.61 ms | 5.85 ms |
| Whole step, 8 answers, 1 guess (16 rows) | 5.07 ms | 4.86 ms |

The step also gains from sampling in one kernel (`gumbel_max`, Philox noise, checked
against softmax probabilities in the tests): PyTorch's version took 0.39 ms at 16 rows
and 0.75 ms at 32 (`bench/parallel_step_profile.py`).

ms per token of one answer (`results/sibling_draft_f33_qwen2.5-1.5b.json`): 1 guess 3.54,
3 guesses 3.52. Before the changes 3 guesses lost, 3.89 against 3.66. One guess stays the
default. F32's end-to-end times were not rerun with the faster step.

**Bug fixed:** with guesses, a sequence at the very end of the context could write past
the buffer (the bound allowed for one overrun of `draft` tokens, not two). F32's runs
stopped far from it. `test_drafting_stays_inside_the_context` covers it.

## F34. Against a 4-bit 7B answering once: the votes are 1.6-3.7x faster, the 7B is probably a little more accurate

The strongest objection to F30-F32: instead of voting with a small model, run a larger
one compressed to fit. Qwen2.5-7B-Instruct Q4_K_M (official GGUF, 4.7 GB) in llama.cpp,
one greedy answer, on 100 of the problems of F32 (GSM8K test 300-399), with the same
prompt, cap and answer extraction (`bench/llama_gsm8k.py`,
`results/llama_gsm8k_qwen2.5-7b_q4_k_m.json`). The votes are F32's stored runs.

| Method, same 100 problems | Accuracy | Seconds per problem | Only it right / only the 7B right |
|---|---|---|---|
| 7B Q4_K_M, 1 answer | 93% (std. err. 2.6) | 4.2 (3.0 at the fastest) | |
| 3B INT8, 1 answer | 85% | 2.12 | 4 / 12 |
| **3B INT8, 3 of 8 agree** | **90%** | **1.93** | 4 / 7 |
| **1.5B INT8, 3 of 8 agree** | **88%** | **1.12** | 4 / 9 |
| 1.5B INT8, 1 answer | 76% | 1.09 | 5 / 22 |

- **Time of the 7B.** 4.2 s uses llama-bench's 79 tok/s; as served the mean was 4.8 s,
  with requests between 24 and 101 tok/s (the slowdown of F28). 3.0 s is a floor: every
  token at the fastest request's speed and no prompt time. Against that floor the 3B
  vote is 1.6x and the 1.5B vote 2.7x faster; against 4.2 s, 2.2x and 3.7x.
- **Accuracy.** The 7B leads by 3 and 5 points. 100 problems do not resolve that (sign
  test p = 0.55 and 0.27), and it should not be read as a tie. It does beat one answer
  of the 1.5B (p = 0.002).
- The votes are therefore not replaced by the larger model: they are faster points below
  it. They do not replace it either when only accuracy counts.
- The runtimes differ: the engine has no 4-bit weights, so part of the time gap is the
  runtime, and the 7B with a draft model would be faster. Neither was measured.

## F35. Confirmatory test: the stopped vote is more accurate (+7.6 points) but takes 1.43x the time of a sped-up single answer, so "at the time of one answer" does not hold

Rules, data and expected outcome were committed before the run (docs/PROTOCOL.md, commit
db7673d). S is one greedy answer with speculative decoding (0.5B draft, k = 6, picked on
problems 0-14); V is F32's vote of 8, really stopped when 3 agree. Same engine, INT8
weights and problems: GSM8K test 800-1049, never run before (`bench/confirm_vote.py`,
`results/confirm_vote_qwen2.5-1.5b.json`).

| Qwen2.5-1.5B, 250 fresh problems | S, single | V, vote | Rule | Verdict |
|---|---|---|---|---|
| Accuracy | 71.6% | **79.2%** | sign test p < 0.05 | supported: 25 vs 6, p = 0.0009 |
| Seconds per problem | **0.78** | 1.11 | V / S <= 1.10 | not supported: 1.43 (95% 1.39-1.47) |

Without prefill the ratio is 1.53. F32's 1.03x and 0.93x stand as measured, but against
plain decoding; they are not the cost of voting against the best single answer.

**When voting helps.** 3 answers agreed on 222 of the 250 problems (V 86.5%, S 78.4%).
On the other 28 V was right 21% of the time and took 1.78 s: no agreement is a sign of a
wrong answer and is also where the time goes.

**Qwen2.5-3B, time only** (`results/confirm_vote_qwen2.5-3b.json`, problems 0-39, already
used): S 1.14 s, V 2.01 s, ratio 1.77 (1.66-1.86). The larger the model, the more a small
draft model gains.

**Consequence (exploratory).** One sped-up 3B answer takes about as long (1.14 s) as the
1.5B vote (1.11 s; different problem sets). On the 250 problems where both were run
before, 300-549, the 3B answering once got 84.8% and the 1.5B vote 82.8% (21 vs 16
problems, p = 0.51): not told apart. At equal time the vote is then no clear gain over a
model twice the size with a draft; what it saves is memory (1.8 GB of weights against 3.4
+ 0.6 GB). Spare arithmetic seems better spent on drafting for the largest model that
fits, with votes on top only when more time is acceptable. That is a hypothesis for a
next protocol, not a result.

## F36. How many problems a comparison needs: 100-270 cannot resolve 3 points, about 1200 can

`bench/power_sign_test.py` (CPU only, `results/power_sign_test.json`). In stored runs
exactly one of two compared methods is right on 11% (3B vote / 7B, 100 problems) to 15%
(1.5B vote / 3B, 250 problems) of the problems. With those shares, the chance that a sign
test at p < 0.05 detects a true gap:

| True gap | 100 problems | 250 | 500 | 1000 | 1172 | 1500 |
|---|---|---|---|---|---|---|
| 3 points | 0.07-0.09 | 0.17-0.22 | 0.37-0.47 | 0.66-0.80 | 0.74-0.87 | 0.84-0.94 |
| 5 points | 0.18-0.22 | 0.47-0.60 | 0.80-0.92 | 0.98-1.00 | 0.99-1.00 | 1.00 |
| 7 points | 0.35-0.47 | 0.79-0.91 | 0.98-1.00 | 1.00 | 1.00 | 1.00 |

So F34's "not resolved" says little about whether the 7B is better: with 100 problems a
real 3-point gap would be missed about nine times in ten. F35's 250 problems were enough
for the 7-point gap it was after. The next protocol (docs/PROTOCOL2.md) uses about 1170
questions.

## F37. Confirmatory test 2: a 3B with a draft model beats a voting 1.5B by 6.6 points for 1.40x the time; voting does help on a second task

Rules, settings and judge were committed before the run (docs/PROTOCOL2.md, commit
dcbe236). ARC-Challenge test split, multiple choice, never run before
(`bench/arc_test.py`, `bench/arc_judge.py`, `results/arc_test_{A,B,C}.json`,
`results/arc_verdict_test.json`).

| Arm | Questions | Accuracy | Seconds per question |
|---|---|---|---|
| A: 1.5B, vote of 8 stopped at 3 agreeing | 1172 | 77.1% | 1.05 |
| B: 3B, one answer, 0.5B draft | 1172 | **83.7%** | 1.47 |
| A on C's questions | 500 | **76.0%** | 1.08 |
| C: 1.5B, one answer, 0.5B draft | 500 | 69.8% | 0.84 |

- **A against B:** gap 6.6 points for B (4.3-9.0), 143 against 66 questions, p < 0.00001.
  A takes 0.71x the time (0.70-0.72).
- **A against C:** voting adds 6.2 points (2.8-9.6), p = 0.0005, for 1.28x the time. With
  F35 (7.6 points for 1.43x) voting is confirmed on two tasks.
- So the idle arithmetic is better spent on drafting for a larger model when accuracy
  matters and the model fits. Voting remains a way to buy accuracy when it does not fit:
  the 1.5B holds 1.8 GB of weights, the 3B and its draft 4.0 GB.
- F35's hint that the two were about even came from 250 arithmetic problems and does not
  hold here.
- 3 of 8 agreed on 1156 of 1172 questions, right 78% of the time. With four options that
  agreement says little, unlike on GSM8K. A stricter rule might do better, but on the
  validation split no other rule did.
- Answers with no letter count as wrong: 3 for A, 21 for B, 14 for C. This works against B
  and C.

## F38. By-products of fast decoding as signs of a wrong answer: weak, and already published

Exploratory, on stored runs, no GPU (`bench/free_signals.py`, `results/free_signals.json`).

**Draft acceptance.** If the small and the large model disagree while drafting, is the
answer more often wrong? Accepted tokens were not stored, so decode speed stands in for
them. AUC is the chance that a right answer scores above a wrong one (0.5 is useless):

| Speculative answers | Decode speed | Speed among answers of similar length | Shorter is better |
|---|---|---|---|
| 3B, ARC (1150) | 0.57 (0.53-0.62) | 0.58 (0.54-0.63) | 0.63 (0.58-0.67) |
| 1.5B, ARC (486) | 0.52 (0.47-0.58) | 0.53 (0.47-0.58) | 0.61 (0.55-0.66) |
| 1.5B, GSM8K (242) | 0.66 (0.58-0.74) | 0.69 (0.60-0.77) | 0.68 (0.60-0.75) |

There is a signal on arithmetic and next to none on ARC, and the length of the answer
does about as well. "Speculative Decoding Already Knows Where Your Model Is Unsure"
(arXiv 2612.35041) studies the same idea with real acceptance counts. Dropped.

**Split votes.** Dissent among the finished answers of a vote is a better sign: AUC 0.72
(0.69-0.76) on ARC. The 52% of votes with no dissent are right 89% of the time, the others
64%. Using it to call the drafted 3B only for split votes gives 83.1% in 1.78 s, worse
than the 3B alone (83.7% in 1.47 s). As in F30, the cascade does not pay.

What is left to look for is in docs/RESEARCH_PLAN.md.

## F39. Step times can be predicted from the model's shape and five constants of the GPU: 6% mean error on models left out of the fit, 2-6% on a blind prediction

Hypothesis H1 of docs/RESEARCH_PLAN.md (`bench/predict_time.py`,
`results/predict_time.json`). W is the GB of INT8 weights read per step, L the layers,
rows the tokens in the step:

- one-token step: W / 568.7 GB/s + 16.1 us x L
- step of up to 16 rows: W / 543.6 GB/s + 32.0 us x L + 45.8 us x rows x W

The constants are fitted on Qwen2.5-0.5B and 1.5B. The bandwidths come out near the 562
GB/s measured directly (F1), which was not used in the fit.

**Left out of the fit** (times already known when the model was written):

| Model | Configurations | Error |
|---|---|---|
| Llama-3.2-1B | one-token step | -1.7% |
| Qwen2.5-3B | one-token step | -6.5% |
| Qwen2.5-3B | 7 parallel-answer steps, 1-16 rows | -14.2% to +6.2% |
| Qwen2.5-3B | 40 votes end to end, decode time | +8.4% |

Mean 6.1%, worst 14.2%, under the 15% limit but not by much. The two worst cells are the
3B at 1 and 2 answers, which were measured as slower than 4 answers and are suspect.
Weight bytes over bandwidth alone is off by 28.5% on average.

**Blind** (prediction committed in cb16d16, measured afterwards with
`bench/predict_round.py`): one round of speculative decoding with the 0.5B draft.

| Target, k | Predicted | Measured | Error | First try, measured |
|---|---|---|---|---|
| 1.5B, 4 | 9.68 ms | 9.94 ms | -2.6% | 14.61 ms |
| 1.5B, 6 | 12.37 ms | 12.65 ms | -2.3% | 12.22 ms |
| 3B, 4 | 13.18 ms | 14.03 ms | -6.1% | 15.75 ms |
| 3B, 6 | 16.00 ms | 16.50 ms | -3.0% | 15.92 ms |

The first try missed k = 4 by 34% and 16%. It gave k = 4 a longer round than k = 6, which
does more work, so the measurement was at fault: k = 4 ran first, after too short a
warm-up. The repeat warms up for 5 s and takes the median of three passes in rotating
order. It was changed after seeing the miss, so both are kept
(`results/predict_round_first_try_*.json`).

**Consequence for F35 and F37.** `--tune` there always timed the smallest k first and may
have put it at a disadvantage. In the repeat k = 6 is still the fastest per answer for both
models on GSM8K. On ARC-Challenge k was not retested; a better k would make arms B and C
faster, not less accurate.

Limits: one GPU, one engine, INT8, up to 16 rows, contexts under 1024 tokens. Tokens
accepted per round must be measured for each pair of models and task (4.1-4.3 at k = 4,
5.2-5.7 at k = 6 here). Predicting latency from hardware figures is itself known (arXiv
2606.28565, 2607.02391); here it is a means to H3.

## F40. Pilot of H2: a vote of 8 from a 4-bit 7B fits in 8 GB and costs 1.7-1.8x one answer, but the two tasks used so far leave it almost nothing to gain

Exploratory, on questions already used (`bench/pilot_vote_7b.py`,
`results/pilot_vote_7b_{arc,gsm8k}.json`). Qwen2.5-7B-Instruct Q4_K_M in llama.cpp b13554,
8 slots of 1024 tokens, 512-token cap. One greedy answer, then 8 at temperature 0.7 from
one request; the stopped vote ends when 3 agree. No draft model in either arm.

| 100 questions each | One answer | Vote stopped at 3 | All 8 | Any of the 8 right |
|---|---|---|---|---|
| ARC-Challenge test 0-99 | 91%, 3.29 s | 89%, 5.86 s (1.78x) | 90%, 7.53 s | 93% |
| GSM8K test 300-399 | 93%, 3.10 s | 95%, 5.20 s (1.68x) | 95%, 6.74 s | 96% |

- **Memory is not the obstacle.** The whole card peaked at 5.6 GB, desktop included.
- **Accuracy is not resolved, and cannot be here.** The stopped vote alone was right on 0
  and 3 questions, the single answer alone on 2 and 1. All 8 answers were the same on 79 of
  100 questions in both tasks. Even a perfect choice among the 8 would add only 2-3 points
  to the single answer, so a gain of 3 points cannot be shown on these tasks.
- **Consequence for H2.** It needs a task on which one answer of the 7B is often wrong.
  Whether voting helps there is open: more errors leave more room, but also more votes won
  by a wrong answer.
- The single answers repeat those of F34 on all 100 problems. They were served at a steady
  96-100 tok/s, without the slowdown of F28, so 3.1 s replaces F34's 4.2 s estimate.
- Eight answers give 340-350 tok/s in total against 96-98 for one.
- Limits: 100 questions per task, one sampling seed per question, llama.cpp only.

## F41. Second pilot of H2, on MMLU-Pro: the 7B vote has room and leads by 10 points on 88 questions, not yet resolved; its time came out unstable

Exploratory (`bench/pilot_vote_7b.py --task mmlu_pro`, `results/pilot_vote_7b_mmlu_pro.json`).
Setup of F40, but answers of up to 1024 tokens. Questions come from the MMLU-Pro test split
in a fixed random order (28 of 12032 left out for length). 100 were planned; the 38-minute
limit ended the run at 88. Positions 88 onwards are unused.

| 88 questions | One answer | Vote stopped at 3 | All 8 | Any of the 8 right |
|---|---|---|---|---|
| Accuracy | 44.3% | 54.5% | 54.5% | 72.7% |
| Seconds per question | 5.95 | 17.08 | 19.99 | |

- **Gap 10.2 points** (95% bootstrap interval 1.1-19.3): only the vote right on 14
  questions, only the single answer on 5, sign test p = 0.064. A lead, not a result.
- A single sampled answer is right 48.9% of the time, more than the greedy one. About half
  of the gap is therefore greedy against sampling, and may be chance.
- 10 greedy answers gave no letter, all 10 cut at 1024 tokens. That explains 2 of the
  vote's 14 wins.
- Every stopping rule from 2 to 8 agreeing gives the same 54.5%. They pick different answers
  on 8 questions at most, and gains and losses cancel out.
- **Agreement carries information here:** with 7-8 equal answers the vote is right on 29 of
  37 questions, otherwise on 19 of 51.

**The time is not usable yet.** The measured ratio is 2.87x, but 8-answer steps ran at two
speeds, about 20 ms (24 questions, ratio 1.95x) and about 30 ms (64 questions, 3.14x), while
the single answers stayed at 97-100 tok/s. In F40 the steps took 19-20 ms throughout. At
19.5 ms the ratio would be about 1.9x (estimate). A short check with one question repeated 9
times gave 17-21 ms with slots of 2048 tokens as well as 1024, apart from the first three
runs after a cold start (27-45 ms), so the larger slots are not the cause. The cause
is the slot that received the request (F42).

**Sample size.** Exactly one side is right on 22% of the questions. With that share, 500
questions detect a true gap of 7 points with probability 0.90 and one of 5 with 0.63; 1000
questions give 1.00 and 0.92, and only 0.50 for 3 points.

## F42. The 7B vote's two speeds come from the llama-server slot its request lands in; sent as 8 requests and sampled on the GPU, a vote step costs 14 ms against 10 for one answer. A draft model speeds the single answer up by 1.19x

`bench/speed_7b.py`, `results/speed_7b_{slot,vote,sampler,draft}.json`; Qwen2.5-7B Q4_K_M,
llama.cpp b13554, 8 slots of 2048 tokens (one slot for the draft test).

**Slot.** One request for 8 answers (`n_cmpl`) is fast only if it lands in slot 0. Median
ms per step, 3 runs of 200 tokens per answer:

| 8 answers | Sampled on the CPU | Sampled on the GPU |
|---|---|---|
| One request, forced into slot 0 | 17.3 | 13.4 |
| One request, forced into slot 1 | 31.4 | 29.7 |
| One request, forced into slot 7 | 30.7 | 27.9 |
| 8 requests sent together | 17.9 | **14.0** |

The logs of the pilots agree. In F41 the votes in slot 0 took 17-24 ms per step and those
elsewhere 29-38 ms, with no overlap; in F40 every vote happened to land in slot 0. So
F40's times stand and F41's 2.87x is an artefact. Why the slot matters inside llama.cpp was
not looked into. F28's slowdown had a single slot and is not explained by this.

**Where sampling runs.** On the CPU, drawing from the whole vocabulary for 8 answers costs
about 4.4 ms per step (17.3 ms, against 12.9 with top-k 40), and 2.3 ms more with 6 busy CPU
processes. On the GPU (`--backend-sampling`) it costs about 1 ms, and 0.6 ms more.

**A trap.** With GPU sampling, the 8 answers of *one* request always began with the same
token (100% of pairs, 0.9% expected by chance), so they are not independent. With 8
requests, 1200 first tokens fit the model's probabilities (chi-square p = 0.77; CPU
sampling: 0.72) and are alike as often as chance (1.1%). Votes should therefore use 8
requests with GPU sampling.

**Draft model** (0.5B Q8_0, greedy, first 8 questions of F41, up to 512 tokens):

| Guesses per round | Tokens/s | Mean seconds | Guesses accepted |
|---|---|---|---|
| none | 101.4 | 4.20 | |
| 3 | 108.4 | 3.98 | 64% |
| 4 | **120.6** | **3.53** | 57% |
| 6 | 120.1 | 3.55 | 46% |

Unlike with the 1.5B (F28), drafting pays off here: 1.19x, on 8 questions. The text differs
from the plain run on 7 of the 8, so accuracy has to be measured on the drafted answers.

**Expected cost of a vote** (estimate, F41's lengths): about 8 s per question at 14 ms per
step, against about 5 s for a drafted answer, a ratio of about 1.6x.

## F43. Under llama-server the driver can hold the GPU at reduced clocks, which makes answers 1.5-1.8x slower

Seen while rehearsing protocol 3 (`bench/protocol3.py --check`,
`results/protocol3_check.json`): the same question four times per arm, 7B Q4_K_M.

| Arm | ms per token, four runs | Lowest memory clock, MHz |
|---|---|---|
| One answer with a draft model | 16.9, 15.9, 16.1, 15.9 | 5001 in all |
| One answer without draft | 19.1, 14.5, 11.2, 11.1 | 5001, 5001, 9251, 9251 |
| Vote of 8 | 20.4, 25.0, 23.9, 23.3 | 5001 in all |

- At full clocks one answer takes about 10 ms per token and a vote step 14 ms (F42).
- In the slow state the card reports P3, about 780 MHz for the cores instead of 1750-1850 and
  about 110 W instead of 280, at 60 degrees and 90% use, with no thermal or power limit
  active. So the driver chooses it; why is not known.
- It comes and goes: the runs of F42, about two hours earlier with the same settings, were at
  full speed.
- Second check, 2026-12-28, after "Prefer maximum performance" was reported as set for
  llama-server.exe: one answer with a draft 15.1-16.5 ms per token and the vote 17.4-25.0, still
  at 5001 MHz; without draft 9.9-10.5 at 9251 in all four runs. The results file now holds this
  check; the table above is the first one.
- The cores drop together with the memory (`results/protocol3_check_core.json`): about 780 MHz
  whenever the memory is at 5001, 1758-1815 when it is at 9251. A vote began at full clocks and
  fell to the reduced ones by its second run. In the rehearsal of protocol 3 all 50 answers ran
  at the reduced clock.
- It may also explain F28, where llama-server fell from about 215 to 120 tok/s: a factor of
  0.56, close to 5001 / 9251 = 0.54. The clock was not read then, so this is a guess.
- Timings with llama-server should store the memory clock next to each number. The engine's
  own timings (F29 and others) were not checked for this.

## F44. Confirmatory test 3: a vote of the 7B beats its own single answer by 5.0 points on MMLU-Pro for 2.2x the time; much of the gain is questions where the single answer gave no letter

Rules frozen first ([PROTOCOL3.md](PROTOCOL3.md)), 500 unused MMLU-Pro questions,
`bench/protocol3.py` and `bench/protocol3_judge.py`, `results/protocol3_test.json`,
`results/protocol3_verdict_test.json`. Qwen2.5-7B Q4_K_M in llama.cpp b13554, up to 1024 tokens.

| 500 questions | One greedy answer, 0.5B draft | Vote of 8, stopped at 3 |
|---|---|---|
| Accuracy | 55.6% | **60.6%** |
| Seconds per question, equal clocks (481 questions) | 5.34 | 11.89 |
| Answers without a letter | 45 | 10 |

- **Gap 5.0 points** (95% interval 1.6-8.4), only the vote right on 52 questions, only the single
  answer on 27, p = 0.0066. By the frozen rules H2 is supported, but a gain below 3 points is
  not excluded.
- **2.23x the time** (2.16-2.29) at equal clocks. The 1.6x estimated in F42 was too low.
- The 10 points of the pilot (F41) were too high, as is common for a small sample.

**Where the gain comes from** (counted after the verdict, so exploratory):

- On 14 of the vote's 52 wins the single answer gave no letter. 37 of its 45 answers without a
  letter were cut at 1024 tokens.
- On the 454 questions where both gave a letter the gap is 2.4 points, 38 wins against 27, sign
  test p = 0.21: not resolved. A longer limit for the single answer might therefore remove part
  of the gain. Not tested.
- When 3 answers agreed the vote was right on 291 of 447 questions (65%), otherwise on 12 of 53
  (23%). This has the same direction as F35 and F41.

Limits: one model, one task, one seed per answer. The test does not separate voting from sampling
instead of greedy decoding.

## F45. With a hard limit per question, a rule that looks only at times stays within 2.2 points of the best method on stored data; choosing by mean time loses up to 22

Exploratory, stored runs, no GPU (`bench/h3_map.py`, `results/h3_map.json`). A question without an
answer at the limit counts as wrong; a vote cut there gives the most common letter among the
answers already finished. ARC-Challenge: the 500 questions of F37 that all three arms answered.
MMLU-Pro: the 434 questions of F44 at full clocks in both arms.

Share right by the limit, in %:

| ARC-Challenge | 1.0 s | 1.25 s | 1.5 s | 1.75 s | 2.0 s | 4.0 s |
|---|---|---|---|---|---|---|
| 1.5B, one drafted answer | **59.4** | 68.6 | 69.4 | 69.8 | 69.8 | 69.8 |
| 1.5B, vote | 57.2 | **70.8** | **75.4** | **75.6** | 76.0 | 76.0 |
| 3B, one drafted answer | 4.8 | 26.0 | 53.4 | 73.2 | **79.6** | **83.2** |

| MMLU-Pro | 5 s | 8 s | 12 s | 15 s | 20 s |
|---|---|---|---|---|---|
| 7B, one drafted answer | **35.7** | **53.7** | **55.5** | 55.5 | 55.5 |
| 7B, vote | 10.1 | 33.4 | 53.2 | **57.6** | **60.4** |

- **A mean time is a poor guide to a hard limit.** The 3B takes 1.47 s on average on ARC, but at
  1.5 s it has 53.4% right, against 75.4% for the voting 1.5B.
- **Three rules, most points lost to the best arm over 10 limits (ARC) and 12 (MMLU-Pro):**

| Rule | ARC | MMLU-Pro |
|---|---|---|
| Largest model whose drafted answer fits on average | 22.0 | 4.9 |
| Same, fits on 90% of questions | 6.0 | 4.9 |
| Same, and it votes if its vote fits on 90% too | **2.2** | **2.1** |

Limits: the rules were compared on the data that suggested them; the losses are for the limits
looked at only; when each answer of the 7B vote ended is estimated from its length; MMLU-Pro has one
model only. [PROTOCOL4.md](PROTOCOL4.md) is the draft of a test.

## F46. Pilot on MMLU-Pro: the rule from times alone (F45) does not carry over; at 4-6 s a voting 3B looks at least as good as the 7B

Exploratory (`bench/h3_run.py`, `bench/h3_pilot.py`, `results/h3_pilot*.json`). The 1.5B and 3B ran on
40 used questions (0-39). The 7B's numbers are its answers of F44 on the 300 questions where neither
reduced clocks nor other programs slowed it. A hard limit per question, as in F45.

| Share right, % | Mean s | 90% done by | 2 s | 4 s | 5 s | 6 s | 8 s | 12 s | 20 s |
|---|---|---|---|---|---|---|---|---|---|
| 1.5B, drafted answer | 2.0 | 3.2 | 13 | 13 | 13 | 13 | 13 | 13 | 13 |
| 1.5B, vote | 3.4 | 5.5 | 15 | 28 | 30 | 30 | 30 | 30 | 30 |
| 3B, drafted answer | 2.7 | 4.2 | **20** | 30 | 30 | 33 | 33 | 33 | 33 |
| 3B, vote | 5.4 | 9.9 | 0 | **35** | **45** | **50** | 53 | 55 | 58 |
| 7B, drafted answer | 4.8 | 7.3 | 4 | 26 | 38 | **50** | **56** | **56** | 56 |
| 7B, vote | 11.2 | 18.1 | 0 | 2 | 7 | 11 | 26 | 48 | **61** |

- **The rule of F45 fails here.** At 6 s it picks one answer of the 3B (33%) where the 7B has 50%,
  because the 7B is done on only 75-80% of questions. On a hard task a larger model that is often late
  beats a smaller one that is on time.
- **The 3B's vote is the candidate** at 4-6 s: it can be cut at any moment and still has answers to
  count.
- With 40 questions the 3B's numbers carry an error of about 8 points, and the two sets of questions
  differ. The 3B's vote and the 7B are not told apart at any limit from 4 to 12 s.
- **Memory.** With its draft and the caches of a vote loaded together the 3B reserved 7.4 GB, and one
  answer took about twice as long as with the vote left out (4.4 against 1.8 s, one question). One arm
  per process avoids it.
- Expected decode times (F45) were 2.5 and 3.5 s for the 3B; 2.7 and 5.4 s were measured in all.
  Votes on this harder task take longer to reach 3 equal answers.

## F47. Confirmatory test 4: with a hard limit of 5 s per question a voting 3B beats the 7B by 9.3 points; from 6 s on the lead is gone

Rules frozen first ([PROTOCOL4.md](PROTOCOL4.md), commit 7f66443), 300 MMLU-Pro questions,
`bench/h3_run.py`, `bench/h3_judge.py`, `results/h3_verdict.json`. A question without an answer at the
limit counts as wrong. The 3B (INT8, engine) votes with 8 answers; the 7B (Q4_K_M, llama.cpp) answers
once with a 0.5B draft, from the stored answers of F44.

| Share right, % | 3 s | 4 s | **5 s (the test)** | 6 s | 7 s | 8-12 s |
|---|---|---|---|---|---|---|
| 3B, vote | 30.3 | 45.3 | **47.7** | 50.7 | 51.0 | 51.3 |
| 7B, one drafted answer | 14.0 | 26.0 | 38.3 | 50.0 | 53.7 | 55.7 |

- **At 5 s: 9.3 points** (95% interval 3.3-15.3), 59 questions against 31, p = 0.0042. The 7B fits that
  limit on average (4.8 s), so the rule "largest model that fits on average" picks the worse method.
- **Why:** the 7B is done within 5 s on 171 of 300 questions, the 3B's vote on 229, and a vote that
  is cut still has finished answers to count.
- **From 6 s on** the two are not told apart; the 7B leads by 4.3 points from 8 s (p = 0.19).

**It depends on speed** (exploratory, `bench/h3_robust.py`, `results/h3_robust.json`): with the 3B's times
1.2x longer the result stands (47.3 against 38.3, p = 0.006), at 1.35x, the speed of the pilot, it does not
(43.3, p = 0.12). If the 7B were 10% faster the two would tie (47.7 against 48.0). The advantage is
therefore confined to limits near or below the 7B's average time.

Limits: the 7B's answers were known when the limit was chosen; two runtimes and two precisions; one
task; asking for a final answer when time runs out was not tried, and could help the 7B.

## F48. Confirmatory test 5: a 7B that is asked for its letter just before the limit beats the voting 3B at 5 s by 9.0 points; the result of F47 holds only if late answers are thrown away

Rules frozen first ([PROTOCOL5.md](PROTOCOL5.md), commit 943de08), the 300 MMLU-Pro questions of F47,
`bench/h3_close.py`, `results/h3_close_verdict.json`. An answer of the 7B that is not done at the limit is stopped
0.1 s before it, "Time's up. Therefore, the final answer is" is added, and the 7B gives one letter.

| Share right, % | 3 s | 4 s | **5 s (the test)** | 6 s | 7 s | 8 s |
|---|---|---|---|---|---|---|
| 3B, vote, cut | 30.3 | 45.3 | 47.7 | 50.7 | 51.0 | 51.3 |
| 7B, cut (F47) | 14.0 | 26.0 | 38.3 | 50.0 | 53.7 | 55.7 |
| **7B, asked for its letter** | **51.3** | **53.7** | **56.7** | **58.3** | **57.3** | **57.0** |

- **At 5 s: 9.0 points for the 7B** (95% interval 3.7-14.7), 51 questions against 24, p = 0.0024. The same 7B was
  9.3 points behind when it was cut.
- **The question costs almost nothing:** 0.02 s, because the text so far is already in the cache.
- **Exploratory:** asked at 3 s the 7B has 51.3%, as much as the 3B's vote with no limit. At 5 s it has 56.7%,
  against 55.7% when it may finish (45 of its 500 full answers gave no letter, F44).
- So the simple rule, the largest model that fits in memory, is the better choice at every limit from 3 to 8 s
  looked at here, if the model is asked for its answer in time.

Limits: the 3B's unfinished answers were not asked for a letter, which might help it too (its texts were not stored);
the token reached at the cut is estimated; one closing phrase; multiple choice, where a guess is worth something. That
asking early beats cutting is known (Sun et al., EMNLP 2025).

## F49. The RTX 3070 Ti can read compressible memory up to 6x faster, but only data written by a copy, not by a kernel; quantized weights do not compress as they are

`bench/compress_probe.py`, `results/compress_probe.json`, 256 MiB, exploratory. CUDA can allocate compressible memory
(`CU_MEM_ALLOCATION_COMP_GENERIC`). The size in memory stays the same; only the traffic shrinks, and only for data that
the hardware can compress. The driver grants it on this GeForce card.

| Data, GB/s read | Normal memory | Compressible, written by a kernel | Written by a GPU copy | Written from the host |
|---|---|---|---|---|
| zeros | 544 | 543 | 3519 | 3339 |
| one constant | 553 | 549 | 1469 | 1483 |
| counting up, 32-bit | 557 | 550 | 1469 | 1469 |
| zero and random blocks of 256 bytes | 558 | 561 | 966 | 963 |
| 50% zero words | 548 | 552 | 627 | 631 |
| 75% zero words | 562 | 556 | 1053 | 1059 |
| 90% zero words | 561 | 554 | 1409 | 1478 |
| 8-bit integers in 32-bit words | 560 | 548 | 915 | 960 |
| 2-bit integers in bytes | 536 | 547 | 904 | 901 |
| 4-bit integers in bytes | 547 | 551 | 549 | 547 |
| real weights, INT8 in bytes | 555 | 553 | 553 | 556 |
| real weights, INT4 packed | 536 | 546 | 537 | 542 |
| real weights, BF16 | 555 | 551 | 551 | 552 |

- **The way of writing decides.** With the two kernels tried (PyTorch's and one in Triton with 1024-word blocks) nothing was
  compressed, zeros included. `cuMemcpyDtoD`, `cuMemcpyHtoD` and `cuMemsetD32` all work. Why is not known; other store
  patterns were not tried.
- **Weights as they are do not compress**, in any of the seven layouts tried. 2-bit values stored in bytes do, but reading
  them packed would be faster.
- **Zero blocks of 256 bytes are cheap** even between random ones: about 3700 GB/s for their share.
- **New, as far as found:** two threads on NVIDIA's forum report no gain on an A100 and one a gain on an RTX 4090; a third
  saw none with sparse solvers on an RTX 3090 and 4090. No source was found that shows a gain on a GeForce 30 card, compares
  ways of writing, or uses this for the weights of a language model (four pages and two searches).

**A possible use (an estimate, not measured).** Store 8-bit weights as two halves, the low 4 bits and the high 4 bits. Where
a block needs only 4 bits its high half is zero and costs little to read, yet every address stays fixed: precision can then vary
every 512 weights without an index. Reading would take 1.15x the time of packed 4-bit weights if no block uses 8 bits and 1.36x if a
quarter does, against 2x for plain 8-bit. It needs the memory of 8-bit weights. It pays only if choosing the precision by block gives
clearly better quality than choosing it by matrix, which needs no compression.

## F50. Precision chosen by block of 512 weights does not clearly beat precision chosen by matrix, so the use of F49 for weights is dropped

`bench/block_precision.py`, `results/block_precision{,_qwen2.5-1.5b}.json`. Simulated weights, WikiText-2 perplexity over 80 chunks
(20480 scored tokens). Base of 4 bits with one scale per 32 weights; a share of the weights gets 8 bits, the ones with the largest
estimated gain. Both ways are compared at the same reading time, with the cost of zero half-blocks from F49 included.

| Reading time against 4 bits | 0.5B, by block | 0.5B, by matrix | 1.5B, by block | 1.5B, by matrix |
|---|---|---|---|---|
| 1.15x | 18.14 | 16.81 | 11.95 | 11.32 |
| 1.25x | 16.56 | 16.64 | 10.75 | 10.55 |
| 1.35x | 16.23 | 16.35 | 10.49 | 10.29 |
| 1.5x | 15.80 | 15.96 | 10.24 | 10.16 |
| 1.7x | 15.27 | 15.43 | 10.04 | 10.02 |

All 4 bits: 18.53 and 11.97; all 8 bits: 14.88 and 9.90; FP16: 14.87 and 9.90.

- **On the 0.5B blocks are about 1% better from 1.35x on; on the 1.5B they are worse at every point.** Reading the zero halves costs 15% and
  eats what the finer choice gains. Blocks also need the memory of 8-bit weights.
- The estimate behind the choice is crude (mean input and gradient squares, 16 chunks). A better one could change the small
  differences, not the cost of the zero halves.
- **By-product:** 1% of the blocks hold 63% (0.5B) and 69% (1.5B) of the estimated gain. So few blocks need no compression: a short list would do.
  That a few weights matter much more than the rest is known.

## F51. At times the driver slows down a GPU that is busy with llama-server; creating a CUDA context brings full clocks back for about 10 s, and repeating that makes answers 1.5-1.7x faster

`bench/clock_states.py`, `results/clock_states.json`, `scripts/keep_clocks.py`. Qwen2.5-7B Q4_K_M, llama.cpp b13554, RTX 3070 Ti,
Windows 11, driver 610.88, 2027-01-01. The same request again and again, clocks read every 0.2 s.

**What happens.** At reduced clocks the driver gives the reason `GpuIdle` (0x1), while it reports 75-96% use. That does not explain the
slowdown: the same reason was later seen at full clocks too (below).
A server starts at full clocks (P2, 9251 MHz) and falls to P3 (5001 MHz) after one to five requests.

**What does not help**, each switched off and on twice beside the drafted answer:

| Beside the server | ms per token, off | on |
|---|---|---|
| a tiny kernel every 5 ms | 17.3 | 17.6 |
| tiny kernels always queued | 17.2 | 27.0 |
| a small window redrawn 60 times a second | 17.0 | 17.8 |
| Windows told not to throttle the server | 17.2 | 17.1 |

**What helps.** When the second process started, the clocks went up for about 10 s by themselves. Creating a CUDA context and
destroying it at once, every 4 s, kept them up in all 18 requests (two rounds): 11.6 ms per token against 16.9 without it, **1.46x**.
Without it the clocks fell again within 10 s each time.

**As a tool.** `scripts/keep_clocks.py` needs only Python, no administrator rights and no settings. Its first version renewed every 4 s:
the vote took 13.4 ms per step instead of about 23 (**1.7x**), but one plain answer that already ran at full clocks became about
10% slower. It now acts only when the memory clock has dropped:

| Mean over the requests of a phase, two rounds | Without, once reduced | With the tool |
|---|---|---|
| Drafted answer, ms per token | 14.6-18.0 | 10.4 and 11.3 |
| Vote of 8, ms per step | 23.0-24.4 | 14.1 and 14.1 |

- **Cost:** the card works harder. In the vote it drew about 270 W instead of 115 and reached 83 degrees instead of 60 with the first version,
  73 with the second in shorter runs.
- **Plain answers** moved between both states by themselves, for reasons not found.
- **Not known:** why the clocks fall, why a new context raises them, and whether other cards, drivers or systems
  behave the same. The results of F44-F48 are not affected: clocks were stored, and times compared at equal clocks.
- **New, as far as found:** the slowdown is a known complaint (llama.cpp issue 17880), with other workarounds. Neither the `GpuIdle` reason nor
  the effect of a new context was found in three searches.

**Added to F51 later on 2027-01-01: the slowdown belongs to a state of the machine, not to llama-server alone.** About 10 minutes after the
last slow run, with nothing changed on purpose, the same server stayed at full clocks (`bench/clock_cause.py`, `bench/idle_map.py`,
`results/clock_cause_*.json`, `results/idle_map.json`):

- Four servers of 24 s each, two of them from a copy of the file under another name: no drop, 8.7-9.6 ms per token. The name was not
  tested in the slow state.
- Artificial loads (kernels of 0.2, 2 and 10 ms, filling 100, 90, 75 or 50% of the time, 16 s each), alone or beside a silent server: no
  drop. These also ran in the good state, so they say nothing about the slow one.
- **The two states differ in the core clock too.** In the slow period the cores stayed at 1770 MHz or less in 126 of the 147 requests
  that ran at full memory clock (at most 1890 in the others). In the good state they reach 1905-1920 MHz. 1770 MHz is the boost clock in the card's data sheet.
- So answers are slower in the slow state even with the remedy: 11.6 ms per token against 8.7.
- **Not the cause, tested in the good state:** a 1080p video in a browser (decoder in use, two runs of 24 s) and a 3D drawing in a browser
  (one run). The clocks stayed full. The 3D drawing made answers slower (about 14-16 ms) by sharing the card. A PC that nobody had touched
  for almost 4 minutes (one run): full clocks as well, 10 ms per token.
- **The `GpuIdle` reason is no proof.** In that last run the driver gave it all through 11 of 12 requests, at 1920 MHz and about 70% use.
- What switches the state is not known. The power plan was "Balanced". `bench/clock_states.py` now also stores the
  time without keyboard or mouse input and the use of the video decoder, to compare when the state comes back.

## F52. Rules of the memory compression on the RTX 3070 Ti: blocks of 128 bytes, a base plus small offsets, and one kernel write undoes about 256 bytes

`bench/compress_rules.py`, `results/compress_rules.json`, 256 MiB, data written by a GPU copy, one run of 10 readings per row. Incompressible data
read at 558 GB/s, zeros at 3262.

- **Blocks of 128 bytes.** Zero and random data in turns read at normal speed in runs of 32 or 64 bytes (547 and 548), and faster from 128
  bytes on (768, then 872-955).
- **A base plus offsets.** Words of 32 bits that share a random base over 128 bytes compress if their offsets are small:

| Random bits per 32-bit word | 4 | 8 | 12 | 16 | 20 |
|---|---|---|---|---|---|
| GB/s, one base per 128 bytes | 1351 | 930 | 892 | 559 | 558 |
| GB/s, one base per 32 bytes | 892 | 554 | 552 | 554 | 555 |

- **Three speeds** appear: about 1.6-1.7x, 2.4-2.6x and, for zeros, 6x. The steps suggest fixed compressed sizes.
- **The position of the bits matters little:** 8 random bits at the top of each word compress like 8 at the bottom (938 and 946), 12 at the
  top do not (547).
- **A kernel write undoes it locally.** After one word in every 256 bytes is overwritten by a kernel the speed is 906, in every 128 bytes
  534, in every 64 KB 3409: a write costs the compression of about its 256 bytes, not of the buffer.

**What it means.** Data gain if they are written once and read often, and neighbouring 32-bit words are close in value: sorted
indices, counters, positions, sparse data in blocks. Quantized weights are none of these (F49). NVIDIA's documents say only that the hardware picks
"between several possible compression algorithms"; no source with these rules was found. Limits: one card, the rules are inferred from
speed alone, offsets near the limit (13-15 bits, 64-bit words) were not tried.

## F53. Programs that do not know about the compression gain 1.1-2.4x from it on sorted ids and sparse matrices, by changing only how the memory is allocated; NVIDIA's own sparse library gains little

`bench/compress_use.py`, `results/compress_use.json`, exploratory, one run with 10 counted rounds per case, normal and compressible memory taking turns.
67 million entries. The rival packs the ids in software: a 32-bit base per 32 ids and offsets of 8 or 16 bits. Gains against normal memory:

| Case | Compressible memory, same program | Packed in software, other program |
|---|---|---|
| Scan of sorted ids, mean gap 2 | 2.29x | **3.00x** (8 bits) |
| Scan, mean gap 32 | 1.63x | **1.75x** (16 bits) |
| Scan, mean gap 120 | 1.66x | **1.75x** |
| Scan, mean gap 1000 | 1.25x | did not fit 16 bits |
| Matrix times vector, random values, columns within 1000 | 1.23x | 1.19x |
| Same, within 3000 | 1.22x | 1.23x |
| Same, within 20000 | 1.09x | 0.97x |
| Same, all values one, within 1000 | **2.16x** | 1.17x |
| Same, all values one, within 3000 | **2.44x** | 1.25x |

- **The gain is free of code:** data of 32 bits, direct access and the program stay the same. It needs the copy of F49 and gives no memory back.
- **Software packing is at least as good on plain lists.** The hardware wins where the values compress too. A program that knew that all
  values are one would not read them at all, which was not measured.
- **`torch.mv`, which calls cuSPARSE, gained only 1.06-1.09x** in four of six cases. In the last two cases (1.41x and 1.29x) all times were about
  twice as long, so the card was probably at reduced clocks (not recorded); the last row of the table is from the same period.
- Limits: one card, made-up matrices, rows aligned to the blocks of 128 bytes in our kernels, one run.

## F54. Both defects of F42 are still in llama-server b13893 (2027-01-01), and the source shows where they come from

`bench/llama_defects.py` (needs only Python, a server and a model), `results/llama_defects_{b13554,b13893}.json`. Qwen2.5-7B Q4_K_M, 8 slots of 2048 tokens.

| b13893 | One request for 8 answers | 8 requests |
|---|---|---|
| Pairs of answers with the same first token, sampling on the CPU | 1.5% | 1.5% |
| Same, with `--backend-sampling` | **100%** | 1.4% |

| ms per step, b13893 | slot 0 | slot 1 | slot 7 | 8 requests |
|---|---|---|---|---|
| sampling on the CPU | 17.0 | **27.2** | **26.9** | 17.7 |
| `--backend-sampling` | 13.9 | **26.6** | **24.3** | 14.0 |
| `--kv-unified` | 17.2 | 17.2 | 17.4 | 17.5 |

- **Same first token.** When the prompt is done, `copy_state_to` in `tools/server/server-context.cpp` gives every further answer the output index
  of the first one (`other.i_batch = i_batch`). With sampling on the GPU one token has already been drawn for that output, and
  `common_sampler_sample` returns it to all of them. Read in the source; not confirmed by a change to it.
- **Slow outside slot 0.** `iterate` handles the slot that received the request first and its further answers after it, so the batch holds the sequences in
  the order 1, 0, 2, ... `split_equal` with `sequential` accepts only rising numbers in a row and makes two passes of it. With `--kv-unified`
  another split is used, and the slowdown disappeared as predicted.
- The lines of the server are the same in b13554 and b13893. `split_equal` was read in b13554 only. No issue about either was found in the tracker. Until they are fixed: 8 separate requests,
  or `--kv-unified` for the speed.

## F55. The gain of a vote comes from counting; stopping at 3 alike costs almost nothing (2027-01-01, stored answers, no GPU)

`bench/vote_parts.py`, `results/vote_parts.json`. All 8 sampled answers were stored for these questions, so the steps from one greedy answer to a stopped vote
can be taken one at a time. Points, with 95% intervals:

| Model, task | n | Greedy | Sampling instead of greedy | Counting 8 answers | Stopping at 3 alike | Stopped vote |
|---|---|---|---|---|---|---|
| 1.5B, GSM8K | 300 | 72.7% | +1.2 (-2.1 to 4.5) | **+9.5 (7.2 to 11.8)** | 0.0 (-1.0 to 1.0) | 83.3% |
| 3B, GSM8K | 300 | 87.0% | -1.2 (-3.6 to 1.2) | **+5.5 (3.9 to 7.4)** | 0.0 (-1.0 to 1.0) | 91.3% |
| 7B, GSM8K | 100 | 93.0% | -1.1 (-5.4 to 3.1) | **+3.1 (1.2 to 5.1)** | 0.0 (-3.0 to 3.0) | 95.0% |
| 7B, ARC | 100 | 91.0% | **-3.4 (-5.8 to -1.1)** | **+2.4 (0.5 to 4.4)** | -1.0 (-3.0 to 0.0) | 89.0% |
| 7B, MMLU-Pro | 88 | 44.3% | +4.5 (-3.3 to 12.5) | **+5.7 (1.0 to 10.2)** | 0.0 (-3.4 to 3.4) | 54.5% |

- Counting helped in all five sets. Sampling alone had no steady effect: the interval includes zero in four sets, and on ARC it lost points.
- On MMLU-Pro the two parts cannot be told apart well with 88 questions. Part of the 5.0 points of F44 may come from sampling.
- Exploratory. All questions had been used before, and the confirmatory runs stored no answers after the stop, so they cannot be split this way.

## F56. With the same help on both sides the 7B stays ahead of the voting 3B at 5 s (2027-01-01, confirmatory)

[PROTOCOL6.md](PROTOCOL6.md), `bench/h3_close_vote.py`, `results/h3_close_vote_verdict.json`. MMLU-Pro, the 300 questions of F47 and F48.

| At 5 s | 3B, vote | 7B, asked in time | Gap | p |
|---|---|---|---|---|
| Vote cut (F48) | 47.7% | 56.7% | 9.0 (3.7 to 14.7) | 0.0024 |
| Vote asked for its letters too | 50.3% | 56.7% | **6.3 (0.7 to 12.0)** | **0.040** |

- F48 holds, with a smaller and less certain gap. The bias of the design favors the 3B: only its late questions were drawn again.
- **Asking unfinished answers for a letter did not help the vote.** On the 71 late questions it gave as many right as counting the finished answers of the same
  run (16). The letters were right in 23% of 351 cases, against 43% for the 7B on its own late questions (F48).
- A first start failed before any answer was stored: a prompt took almost 5 s to read, at about the time another heavy job started on the PC. The cause was not proven.

## F57. The memory compressor treats 32-bit words like pixels: a model built on that predicts data it has not seen within 5% on average (2027-01-01, confirmatory)

[PROTOCOL7.md](PROTOCOL7.md), `bench/compress_explore.py` (249 probes), `bench/compress_predict.py`, `results/compress_explore.json`, `compress_predictions.json`,
`compress_predict_test.json`.

**The model.** A block of 128 bytes is 32 words of 4 bytes, in rows of 4 words. Each byte is compared with the same byte in the word 4 places before. The block is stored at 4:1 or 2:1 if
one of these fits:

| Way | 4:1 | 2:1 |
|---|---|---|
| Bits for the largest difference in each byte lane, summed over the 4 lanes | 6 (5 if the top byte varies) | 14 |
| Nonzero words | 6 | 14 |
| Nonzero bytes | 15 | 47 |
| Words that differ from the one 4 before, plus the nonzero words 1 to 3 | 6 | 9 |

- **The limits are sharp.** 14 nonzero words read 1.7 times as fast as random data, 15 no faster. The same happens between 47 and 48 nonzero bytes, and between lane sums of 14 and 15 bits.
- **Test on 26 new sets** with predictions committed first: 24 within 15%, mean error 5.0%. The rule of F52 has 15 and 19.8%.
- **Some useful data compress that F52 would have given up:** a photo in RGBA 2.10x, grey values in float32 2.33x, a byte mask with 3% set 2.70x, token ids in 64 bits 1.68x, weights with 90% set to zero 2.50x.
- **Layout matters more than content.** A photo reads 2.10x as fast in RGBA and 1.00x in RGB. Positions count up at 2.43x in 32 bits and 1.01x in 64 bits, sorted ids in 64 bits 1.00x.
- **Corrects F52:** "a base plus offsets of up to 12 bits" was a special case. Offsets of 13 bits still fit, 14 do not. 64-bit words with a random base do not compress at all.
- **When a copy pays.** Filling compressible memory by a GPU copy runs at 244-266 GB/s for random data and small offsets, and 418 GB/s for zeros. Compressing a buffer again after a kernel has written it
  costs about 5 full reads at 2:1, 3 to 4 at 4:1 and 2 for zeros (calculated from these speeds).
- Byte lanes, rows of 4 words and a special role for words inside 4 x 4 squares look like a compressor made for images. That is a guess from outside; NVIDIA has not been found to describe it.
  Limits: one card, one driver; two of the 26 sets show that at least one way is missing.

## F58. More arithmetic would make a vote at most about 20% cheaper, and the voting 3B would still not beat a 7B that is asked in time (2027-01-01, calculated from stored runs)

`bench/vote_cost_map.py`, `results/vote_cost_map.json`, no GPU. A card that is faster at everything only moves the time limit. The order of the methods can change only if a vote
gets cheaper or dearer against one answer, and that depends on the ratio of arithmetic to memory bandwidth.

**How far the cost can move.** The time model of F39 with its arithmetic term scaled, vote of 8 with one guess each against one answer with a draft model:

| Arithmetic per bandwidth | a quarter | half | this card | double | four times | unlimited |
|---|---|---|---|---|---|---|
| Relative cost of a vote, 3B | 1.49 | 1.18 | 1 | 0.90 | 0.85 | **0.80** |
| Relative cost of a vote, 1.5B | 1.51 | 1.18 | 1 | 0.90 | 0.85 | **0.80** |

**Who wins where**, with all times of the votes multiplied by 0.5 to 2:

- MMLU-Pro, limits from 3 to 20 s: **the voting 3B is never the best**, even at half its cost. It has at most 51.3% right however much time it gets, and the 7B asked in time has at least that from 3 s on.
- The 7B's own vote passes its single answer from about 12 s on, and clearly from about 18 s. At 0.8 of the cost this moves to about 10 and 14 s.
- ARC-Challenge: the 3B is the best from 1.9 s on at any cost up to 1.2. Below that the voting 1.5B has a window, about 1.1 to 1.8 s today. It grows to everything below 1.8 s at 0.8 of the cost and is gone at 1.5.
  Unfinished answers are lost on this task. F48 showed that this favors votes, so the window may be smaller in practice.

**Limits.** Exploratory. The time model was checked on this card only (6% mean error), and its arithmetic term was never varied in a measurement. It describes the engine, not llama.cpp, which ran
the 7B. The cost of launching kernels is kept as it is. "Clearly" means p < 0.05 at one point of the map, without a correction for the many points. Below 3 s the 7B's letters were not measured.

## F59. First of three repeat days: the compression findings hold; the slow clocks of F51 came back, and the remedy worked again (2027-01-01)

**Repeat, day 1 of 3** ([PROTOCOL8.md](PROTOCOL8.md), `bench/card_repeat.py`, `results/card_repeat.json`), 18:06, 75 hours after the start of Windows. All four parts pass, with new random data:
zeros written by a copy 4.97x and by a kernel 0.99x; each of the six limits of F57 is as sharp as before; 26 kinds of data inside the rule; scans 2.43x and 1.67x. No verdict before the
third day.

**The slow state is back.** At 18:08 a drafted 7B ran at 15.5-15.8 ms per token with the memory at 5001 MHz and the cores at 780, as on the same morning (F51). At 18:10
`scripts/keep_clocks.py` was switched off and on twice, 8 s each (`results/clock_states.json`):

| ms per token, request by request | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| before, 16 s | 10.8 | 17.0 | 19.7 | 20.3, then 20.1 |
| off | 10.2 | 10.2 | 10.1 | 13.8 |
| on | 10.6 | 10.0 | 10.2 | 11.2 |
| off | 10.5 | 10.5 | 13.8 | 18.4 |
| on | 11.4 | 10.8 | 10.5 | 10.9 |

- The phases are short, so the clocks had little time to fall without the tool. With it no request took more than 11.4 ms.
- **The core clock gives the state away.** In the run of protocol 6 at 17:18 the cores stayed at 1770 MHz or less although the memory ran at full clock, as in the slow period of the morning.
  The good state reaches 1905-1920. The state was therefore probably back before llama-server showed it.
- **A suspect, not tested:** Windows Task Manager, which reads the use of the GPU all the time, was started at 10:47, six minutes before the first slow run was recorded, and was still open at 18:10. It was also open at 11:32, when the
  clocks were full. If it matters, it may depend on its window being visible or on the page it shows.
- **Tested a few minutes later: not Task Manager, at least not alone.** With it closed, a run of 40 s stayed at 5001 MHz and 780 MHz in all ten requests, 16.3-25.3 ms per token. It was not tested whether the
  state outlives the program that sets it off. A first start of this run ended with an error before any request; the cause was not recorded.

## F60. INT4 in the engine is not worth building now: about 6% faster than llama.cpp on the 7B at equal quality, by estimate (2027-01-01)

`bench/int4_estimate.py`, `results/int4_estimate.json`, from stored runs, no GPU. Speed from the time model of F39, quality from the simulated weights of F50. The mix gives the most sensitive matrices
8 bits and the rest 4, until the loss of perplexity equals that of Q4_K_M.

| Model | Q4_K_M in llama.cpp | Engine, INT8 | Engine, mix of equal quality | Engine, all 4 bits |
|---|---|---|---|---|
| 0.5B | 580 tok/s | 788 | 804 (1.39x) | 1142 (1.97x) |
| 1.5B | 346 | 312 | 418 (**1.21x**) | 506 (1.46x) |
| 7B | 101 | does not fit | 107 (**1.06x**) | 134 (1.32x) |

- Plain rounding to 4 bits loses 21% of perplexity on the 1.5B (F50) against 5% for Q4_K_M, so about a third of the weights would need 8 bits. On the 0.5B it is 85%, which leaves nothing to gain over INT8.
- The last column is a bound. It would need a quantizer that loses no more than Q4_K_M with every matrix at 4 bits. Such methods exist (GPTQ, AWQ), and none was tried here.
- The estimate leans towards the engine. It assumes that INT4 kernels use the bandwidth as well as the INT8 ones do. The 7B was not run for quality; it gets the mix of the 1.5B. Its llama.cpp speed
  includes sampling, those of the small models do not.
- **Decision:** not built. It would take new kernels for a small gain, and fast INT4 kernels for this generation exist (Marlin). Worth another look with a tested 4-bit quantizer.

## F61. A vote helps a model of another family even more: Llama-3.2-1B rises from 43.9% to 56.6% on GSM8K (2027-01-01, confirmatory)

[PROTOCOL9.md](PROTOCOL9.md), `bench/llama_vote.py`, `results/llama_vote_verdict.json`. 519 problems, engine with INT8 weights, vote of 8 stopped when 3 agree against one greedy answer.

| | Right | Step | Points, 95% interval |
|---|---|---|---|
| one greedy answer | 43.9% | | |
| one sampled answer | 42.7% | sampling | -1.2 (-4.5 to 1.8) |
| most common of 8 | 57.0% | counting | **+14.3 (12.0 to 16.8)** |
| vote stopped at 3 alike | 56.6% | stopping | -0.4 (-1.5 to 0.6) |

- The vote is 12.7 points ahead (8.9 to 16.6), 92 problems against 26, p < 0.000001. This is the largest gain of a vote measured here.
- **The split of F55 holds on new data and another family:** counting brings the gain, sampling alone does nothing clear, and stopping early costs next to nothing.
- The vote took 1.19 times as long as an answer without a draft model. No smaller Llama 3.2 exists to draft for it, so this ratio cannot be set beside the 1.28 to 2.23 of the Qwen tests.
- Yang et al. report that votes can hurt models of 1B and less. That did not happen here. Their votes had 5 answers, and their models and settings differ.
- Limits: one model, one task with numbers as answers, one seed.
