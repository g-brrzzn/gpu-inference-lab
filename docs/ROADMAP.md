# Roadmap

Goal: make batch-1 decode of small (0.5-1B) decoder-only LLMs approach the memory
bandwidth roofline on a consumer GPU, and measure honestly against the best existing
runtime. Scope is inference only, one model family first (Llama-style: RMSNorm, RoPE,
GQA, SwiGLU; Qwen2.5 is the first target).

Status markers: [x] done, [~] in progress, [ ] not started.

## Phase 0: baselines and roofline [x]

- [x] Measurement scripts in `bench/`, reproducible with `scripts/run_baselines.ps1`

- [x] Environment on Windows: PyTorch CUDA, llama.cpp CUDA build, models (`scripts/setup.ps1`)
- [x] Achievable bandwidth (F1) and per-model roofline (F2)
- [x] llama.cpp baseline (F3), eager PyTorch baseline (F4)
- [x] Kernel launch cost, eager vs CUDA graph (F5)

## Phase 1: find where the time goes [x]

- [x] Install Nsight Systems; capture a llama.cpp tg run and count kernels per token,
      gaps between kernels, CPU-side time per token (`scripts/profile_llama.ps1`, F7, F8)
- [x] Achieved bandwidth per matvec shape (F9; from the timeline and GGUF tensor
      sizes, Nsight Compute not needed for this)
- [x] Break the per-token time into weight streaming, small kernels, gaps, CPU (F8)
- [x] CUDA graphs on vs off in llama.cpp (F6)
- [ ] Optional: Nsight Compute on the 896- and 128-row matvecs (occupancy, memory
      throughput) once custom kernels exist to compare against

## Phase 2: own minimal engine [x]

Targets come from F8/F9 ("Current hypothesis" in FINDINGS.md).

- [x] `engine/` package: load Qwen2.5-0.5B safetensors, plain PyTorch forward with a
      static KV cache, greedy decode; matches transformers token for token up to an
      exact FP16 tie (F10)
- [x] Greedy argmax on the GPU, whole decode step captured in one CUDA graph: ties
      llama.cpp FP16 at ~301-311 vs ~304 tok/s (F12)
- [x] PyTorch-level kernel reduction: fused RMSNorm, one-pass RoPE, single KV write,
      cuDNN SDPA with `set_priority=True` (F11, F12): 1050 -> 540 kernels/token
- [x] Toolchain for custom kernels: `triton-windows` 3.8 (see Decisions)
- [x] torch.compile backend as an extra baseline (F14)
- [x] Split-KV decode attention kernel + combine (F15)
- [x] Triton GEMV with RMSNorm prologue and bias / residual / SiLU*up epilogues; it
      matches or beats cuBLAS on every shape (F15)
- [x] `--backend triton`: 173 kernels/token, 1.35-1.42x llama.cpp FP16, same tokens (F15)
- [x] Unit tests for every kernel (`tests/test_triton_kernels.py`)

## Phase 3: quantization and fewer launches [ ]

- [x] Weight-only INT8 (group-128 scales) GEMV in Triton; `Qwen2Engine(weights="int8")`;
      quality by WikiText-2 perplexity through the decode path (`bench/perplexity.py`):
      no measurable loss, 97.8% top-1 agreement with FP16 (F16)
- [x] Compare with llama.cpp Q8_0 back to back (`scripts/compare_quant.ps1`): engine
      INT8 1.11-1.15x Q8_0 and ahead of Q4_K_M, at lower perplexity (F17)
- [x] Replace run-time `triton.autotune` with an offline config sweep
      (`bench/tune_gemv.py` -> `engine/gemv_configs.json`, F17)
- [x] INT4 (group-wise, e.g. 32 or 128) GEMV; compare with llama.cpp Q4_K_M: dropped by an estimate (F60)
- [x] RoPE + KV write in the QKV GEMV epilogue; attention split + combine in one
      launch (last block merges): 173 -> 125 launches, INT8 1.17-1.23x Q8_0 (F19)
- [x] Small-matrix GEMVs: single-tile path issuing all loads first (F18); they are
      now within ~1 us of a plain 1 MB copy, so further gains need fewer kernels
- [x] Large INT8 GEMVs: scale once per group instead of per weight (F21): INT8 engine
      1.35x llama.cpp Q8_0, 1.8x ExLlamaV3 8 bpw
- [x] Compare with ExLlamaV3 (EXL3 8.0 / 4.0 bpw, separate venv) (F20, F21)
- [x] L2 prefetch of next weights during latency-bound kernels: rejected, < 1% upper
      bound (F20)

## Phase 4: persistent kernel [~]

- [x] Cost of a grid barrier vs a CUDA-graph kernel boundary: 0.57 vs 0.68 us, so
      removing launches alone saves ~1% (F22, `bench/grid_sync.py`)
- [x] Prototype: chain of dependent GEMVs in one persistent Triton kernel (atomic grid
      barrier), next weights loaded before the barrier: 0.4-0.7 us/op over the same
      code as separate kernels, ~0 over the tuned GEMV (F24,
      `bench/persistent_chain.py`)
- [ ] Persistent megakernel for the whole decode step: deprioritised; upper bound
      ~4-7% on the 0.5B INT8 engine, less on larger models (F24)

## Phase 5: generalise and publish [~]

- [x] Second model, same architecture: Qwen2.5-1.5B (`--model`, per-shape sweep):
      FP16 1.11-1.27x llama.cpp F16, INT8 1.32-1.49x Q8_0 (F23)
- [x] Long context (512-32k tokens): attention merge fixed (bounded splits, online
      softmax); lead holds to 32k on both Qwen models (F25)
- [x] Second family: Llama-3.2-1B (no QKV bias, Llama 3 RoPE scaling): FP16
      1.02-1.21x llama.cpp F16, INT8 1.14-1.23x Q8_0 (F26)
- [x] Where llama.cpp Q8_0 loses: host round trip + unfused small kernels, not its
      matvecs; llama-bench is its best case vs real generation (F26)
- [ ] Explain the flat FP16 fused-RoPE QKV timing in the Llama sweep (F26)
- [ ] INT8 quality: group 64 or 32 for models where g128 costs more than Q8_0 (F26)
- [x] Multi-token headroom: k = 8-16 tokens cost one weight read (F27)
- [x] Draft sources measured offline; llama.cpp's speculative mode is slower on this
      GPU; engine estimate ~1.45x (F28)
- [x] On-GPU speculative decoding: 400 tok/s on the 1.5B (1.29x plain, up to 1.55x),
      ~2x llama.cpp; F28's estimate was 451 (F29)
- [ ] Cheaper drafting: the draft is ~60% of a round (F29)
- [x] Parallel answers: 16 per step for 1.5x one; GSM8K 1.5B 72.7% -> 85.3% (vote of
      16), 3B 87.0% -> 93.0%; does not beat the 2x model at equal time (F30)
- [ ] Shared-prefix attention for parallel answers (every sequence now reads its own
      copy of the prompt's KV)
- [x] Stop waiting for the longest answer: stopping at 3 of 8 agreeing takes 21-22%
      less time than the full vote, accuracy within 1 point (F31)
- [x] Drafting inside parallel sampling, from the other answers' text: 1.28-1.31x per
      token; a stopped vote of 8 takes about the time of one plain answer (F32). A draft
      model inside parallel sampling was not built: similar expected gain, more memory
- [x] Models larger than VRAM by streaming weights: rejected here, 1.3x per pass over the
      CPU (F33)
- [x] 32-row passes: retuned kernel and one-kernel sampling, 11% faster step (F33)
- [ ] Better guesses rather than more: about 31% of the rows of an 8 x 2 step are
      thrown away (F32, F33)
- [ ] Arithmetic sampling (arXiv 2210.15458) to spread the answers of a vote; needs about
      1000 problems to resolve the few points it may bring
- [x] Rival check, 7B Q4_K_M answering once: slower by 1.6-3.7x, 3-5 points higher on 100
      problems, not resolved (F34)
- [ ] The same check on enough problems to resolve 3 points (about 1000), and llama.cpp
      running 8 parallel answers
- [x] Confirmatory test 1 (docs/PROTOCOL.md): vote more accurate, not in the same time,
      1.43x a sped-up single answer (F35)
- [x] Claims sorted by how far each was tested (docs/CLAIMS.md); sample sizes for the
      next comparison (F36)
- [x] Protocol 2 run (F37): the 3B with a draft wins on accuracy, voting helps the 1.5B on
      a second task. As planned: at equal time, a 3B with a draft model
      against a voting 1.5B, on ARC-Challenge. Close its open items on the validation
      split, freeze, run
- [x] Voting on a second task: +6.2 points on ARC-Challenge (F37)
- [x] Free signs of wrong answers from stored runs: weak or already published (F38)
- [x] H1, predicting step times from five GPU constants: holds here (F39)
- [x] Pilot of the 7B vote: fits, 1.7-1.8x the time, tasks too easy to show a gain (F40)
- [x] Second pilot, MMLU-Pro: +10 points on 88 questions, p = 0.064, time unstable (F41)
- [x] Cause of the two step speeds, and the 7B with a draft model (F42)
- [x] Protocol 3 drafted, with runner and judge (docs/PROTOCOL3.md)
- [x] Protocol 3 rehearsed with the clocks left to the driver (F43): the vote takes 2.4x the time
- [x] Freeze protocol 3
- [x] Protocol 3 on unused MMLU-Pro questions: the 7B vote gains 5.0 points for 2.23x the time (F44)
- [x] Map of methods by time limit from stored runs, and a rule from times alone (F45)
- [x] Pilot of H3: that rule fails on MMLU-Pro (F46)
- [x] Protocol 4 frozen, short form: 3B vote against the 7B at 5 s (docs/PROTOCOL4.md)
- [x] Protocol 4 run: at 5 s the voting 3B beats the 7B by 9.3 points, if late answers of the 7B are thrown away (F47)
- [x] Protocol 5 run: asked for its letter in time, the 7B wins by 9.0 points (F48)
- [x] Protocol 6 run: with the same help for the voting 3B, the 7B wins by 6.3 points (F56)
- [x] Protocol 7 run: a model of the memory compression predicts 24 of 26 new data sets within 15% (F57)
- [x] Protocol 9 run: a vote lifts Llama-3.2-1B from 43.9% to 56.6% on GSM8K (F61)
- [x] First draft of the paper (docs/PAPER.md)
- [ ] H3 in full (a prediction of the best method for any limit): not shown; the rule tried failed (F46)
- [ ] Next steps in order, with the condition that ends each: docs/RESEARCH_PLAN.md
- [ ] Does voting on the largest model that fits beat that model answering once? The case
      F37 leaves open
- [ ] Linux/WSL2 comparison (WDDM vs Linux launch cost)
- [ ] Write-up with plots; every claim tied to a script and a results file

## Decisions

- One GPU only (2026-12-27): the research stays on the RTX 3070 Ti, since no second GPU is
  available. Claims are limited to it.
- Native Windows first, no WSL2: phase 0 and the PyTorch/C++ work run natively.
  WSL2 is the fallback if Triton or Nsight tooling blocks progress on Windows.
- llama.cpp b13554 CUDA 12.4 build: the CUDA 13.5 build needs a newer driver than the
  installed 610.88 (CUDA 13.3).
- Baselines compared against are the fastest available configuration (flash attention
  on), never an unoptimised one.
- Nsight Systems extracted from the official MSI with `msiexec /a` (no system install,
  no admin). The MSI's deep paths exceed 260 characters, so it is extracted to a short
  temporary folder (`E:\nsx`) and moved with robocopy. CPU sampling needs admin and
  stays off; CUDA tracing does not.
- Engine work starts in FP16: it compares kernel efficiency with llama.cpp FP16 on
  equal bytes; quantization comes after the kernels are efficient.
- The engine's attention always runs over the full static cache (`max_ctx`) with a
  mask, so a single CUDA graph serves every position. Its cost grows with `max_ctx`
  rather than with the filled length; a split-KV kernel can read only up to `pos`.
- Correctness reference is an explicit argmax loop over transformers, not
  `generate()` (F10).
- Kernel toolchain: Triton via `triton-windows` (pip, version line matched to
  PyTorch: torch 2.14 -> Triton 3.8). Chosen over CUDA C++ first because it needs no
  CUDA Toolkit or MSVC setup, autotunes, and also enables torch.compile. CUDA C++
  stays the plan for the persistent kernel (phase 4).
- Speed comparisons between runtimes are made back to back in one script run
  (`scripts/compare_fp16.ps1`), because GPU clocks drift between runs (F13).
- Quantization quality is judged by perplexity with llama-perplexity's exact protocol
  (WikiText-2 test, 512-token chunks, second half scored), not by greedy-token
  equality, which any quantization breaks at the first near-tie (F16).
- llama.cpp quality and speed comparisons use GGUFs converted locally from the same
  safetensors the engine loads; the official GGUF repo is an earlier checkpoint
  revision (F16).
- GEMV launch configs come from an offline sweep stored in `engine/gemv_configs.json`,
  not from `triton.autotune`: run-time tuning on this shared desktop GPU picked
  configs up to 2.2x slower than the best. Rerun `bench/tune_gemv.py` after any GEMV
  kernel change or on a different GPU/model (F17).
- Decode benchmarks warm the GPU for >= 1.5 s before timing (clock ramp-up, F17).
- Claims of novelty are checked against docs/RELATED_WORK.md; percent-of-roofline is
  only compared between runtimes on the same GPU (it does not transfer across GPUs).
- ExLlamaV3 runs in its own venv (`.venv-exl3`, torch 2.13): its compiled extension
  is tied to a torch version, and the main venv stays on torch 2.14.
- A persistent megakernel is not the next step on this GPU: on sm_86 a grid barrier is
  barely cheaper than a graphed kernel boundary (F22), and prefetching the next
  weights across it is worth about what per-op tuned tilings are worth (F24). INT4
  comes first: at 1.5B, llama.cpp Q4_K_M is ahead of the INT8 engine (F23).
