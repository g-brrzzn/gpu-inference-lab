# Agent guide

Read this first if you are an AI agent (or a new contributor) picking up this project.

## What the project is

Research on batch-1 LLM decode efficiency on a consumer GPU (RTX 3070 Ti 8 GB, Windows).
The method: measure the memory-bandwidth roofline, measure existing runtimes against
it, find where the gap comes from, and build a minimal engine that closes it. One
model first (Qwen2.5-0.5B-Instruct), Llama-family architectures later.

## Where things are

**Continuing the work? Start with `docs/NEXT_STEPS.md`:** current state, what blocks it, and
the next steps with their commands. Update it when a step is finished.

1. `docs/ROADMAP.md`: phases with checkboxes, and the decisions taken so far. The
   order of work is in `docs/NEXT_STEPS.md`; many unchecked items here are optional.
2. `docs/FINDINGS.md`: every measured result, numbered F1, F2, ... Cite these ids.
3. `docs/SETUP.md`: hardware, what is installed and where, environment variables.
   `docs/RELATED_WORK.md`: prior work (megakernels, Marlin, ExLlama, ...) and how
   this project compares; read before claiming anything is new.
4. `engine/qwen2.py`: the custom engine (design notes in its module docstring);
   `engine/triton_kernels.py`: the decode kernels; `tests/`: kernel unit tests
   (`.venv\Scripts\python.exe -m pytest tests -q`, run after any kernel change).
   `bench/engine_decode.py` is its correctness gate and benchmark; run it after
   every engine change and check `tokens_matching_reference` before reading tok/s.
5. `bench/`: one script per question; each writes `results/<name>.json`.
6. `scripts/`: `setup.ps1` (environment), `run_baselines.ps1` (all measurements),
   `compare_fp16.ps1` / `compare_quant.ps1` (runtimes back to back),
   `profile_llama.ps1` / `profile_engine.ps1` (Nsight Systems captures + breakdown).

## Rules for working here

- **Everything installs inside the repo folder on `E:`** (venv, caches, binaries,
  models). Do not install to `C:` unless a tool cannot be relocated; if so, record it
  in `docs/SETUP.md`.
- Use the venv interpreter: `.venv\Scripts\python.exe`. Dependencies go through
  `uv add` so `pyproject.toml` and `uv.lock` stay in sync. Set
  `UV_CACHE_DIR=<repo>\.cache\uv` and `HF_HOME=<repo>\.cache\hf` first.
- **Every claim needs a script and a results file.** A new measurement gets a script in
  `bench/`, a JSON in `results/`, and a numbered entry in `docs/FINDINGS.md` with the
  setup it ran under.
- **Compare against the best baseline** (llama.cpp with flash attention on, currently
  F3), never against an unoptimised one.
- Correctness before speed: a custom engine must produce the same greedy tokens as
  `bench/hf_decode.py` (FP16) before its speed is reported.
- Update `docs/ROADMAP.md` checkboxes and decisions as work lands; keep the README
  results table in sync with FINDINGS.
- Never commit `models/`, `third_party/`, `.venv/`, `.cache/` or profiler captures
  (`.gitignore` covers them).
- Language: code, comments, docs and commits in English.

## Known pitfalls

- `torch.sum(x, dtype=..., out=...)` without `dim` fails in PyTorch 2.14; drop `out=`.
- `hf download` ignores `--include` when filenames are also given positionally.
- llama.cpp CUDA 13.5 builds need a driver newer than 610.88; use the CUDA 12.4 build.
- Results are noisy by a few % when other GPU apps are open (see SETUP.md); profiled
  runs vary up to ~10% between captures.
- llama.cpp runs one token as 2 CUDA graph launches (F7). Any per-launch analysis must
  group launches into tokens; `bench/analyze_nsys.py` does this by graphId cycle.
- Extracting an NVIDIA MSI into a deep folder fails with error 1304 (path > 260 chars):
  extract to a short path first.
- PowerShell `python -c "..."` with nested quotes breaks easily; write a script file.
- transformers `generate(do_sample=False)` applies Qwen2.5's `repetition_penalty=1.1`;
  use an explicit argmax loop as the greedy reference (F10).
- `torch.nn.attention.sdpa_kernel([backends])` does not set the order; pass
  `set_priority=True` or PyTorch still picks mem-efficient attention (F11).
- A divergence from the reference is acceptable only where the reference's top-2
  logits tie; `engine_decode.py` prints that gap. Any other divergence is a bug.
- Profiled tok/s (`analyze_nsys.py`) for the engine uses a 6-token prompt and runs
  faster than `engine_decode.py`; compare runtimes with the same script.
- GPU clocks drift 10-20% between runs (F13). Never compare numbers from different
  runs; use `scripts/compare_fp16.ps1` (back to back) or a ratio to cuBLAS measured
  in the same run.
- Nsight Systems inflates Triton kernel durations more than cuBLAS ones; profiles
  say where time goes, benchmarks say how much.
- In Windows PowerShell 5.1 scripts, `$ErrorActionPreference = 'Stop'` turns native
  programs' stderr into terminating errors; use 'Continue' around native calls.
- `triton-windows` must match PyTorch's Triton line (torch 2.14 -> 3.8). Check with
  `requires_dist` of the torch release on PyPI before upgrading either.
- Triton kernels compile on first call, which must happen before CUDA-graph capture;
  `Qwen2Engine.capture()` warms up on a side stream first. The GEMV has no
  `triton.autotune`: its launch configs are read from `engine/gemv_configs.json`
  (offline sweep, `bench/tune_gemv.py`). Rerun the sweep after changing the GEMV
  kernel or adding a model/shape; a missing key falls back to a default config.
- Do not trust run-time autotuning or short timings on this GPU: compiling between
  timings drops the clocks (P5), and a fast decode finishes 128 tokens before the
  clocks ramp up (~1 s). Warm up for >= 1 s, time back to back (F17).
- The official `Qwen/Qwen2.5-0.5B-Instruct-GGUF` files are an earlier checkpoint than
  the safetensors; compare against `models/Qwen2.5-0.5B-Instruct-GGUF-local/` (F16).
- `third_party/` holds both `llama.cpp-b13554` (binaries) and `llama.cpp-src-b13554`
  (source); scripts locate the binaries with the `llama.cpp-b*` pattern.
- The triton backend's decode QKV weights are in RoPE pair order (not the
  checkpoint order); anything reading `decode_weights[i]["w_qkv"]` must account for
  it. `DecodeAttention(fused=True)` relies on its counter returning to 0 after each
  call; a crashed or aborted launch leaves it non-zero (recreate the object).
- ExLlamaV3 lives in `.venv-exl3` (torch 2.13), not the main venv; run
  `bench/exl3_bench.py` with `.venv-exl3\Scripts\python.exe`. Recreate with
  `uv venv .venv-exl3 --python 3.12`, `uv pip install torch==2.13.0 --index-url
  https://download.pytorch.org/whl/cu132`, the exllamav3 release wheel for
  cu132/torch2.13/cp312, and `tokenizers<0.23`.
- Quantized weights change greedy tokens (INT8 diverges at token 16 of the test
  prompt); `engine_decode.py`'s token match is a gate for FP16 only. Judge
  quantization with `bench/perplexity.py` (F16).
- Engine backends: `torch`, `compile`, `triton` (`Qwen2Engine(backend=...)`,
  `bench/engine_decode.py --backend ...`). Prefill always runs the PyTorch path.
  Weights: `weights="fp16"|"int8"` (`--weights`), INT8 only with `triton`.
- Bench scripts take `--model <folder under models/>` (default Qwen2.5-0.5B-Instruct;
  `engine/models.py`); results for another model get a suffix such as
  `_qwen2.5-1.5b`. `tune_gemv.py --model` merges into `engine/gemv_configs.json`
  (keys are per shape). GGUFs for a new model: `scripts\convert_gguf.ps1 -Model ...`;
  back to back: `scripts\compare_quant.ps1 -Model ...`.
- A first GEMV sweep for new shapes spends minutes compiling (the INT8 fused-RoPE
  problem alone ~90 s) with the GPU idle and no output; it is not hung. Reruns use
  Triton's cache and take ~4 min.
- **GPU memory spill on Windows.** When allocations exceed the 8 GB, the driver's
  sysmem fallback silently puts them in system RAM: no out-of-memory error, decode
  up to 10x slower. Engines created one after another in one process are not freed
  (CUDA graphs and caches keep them alive). One engine per process for timings
  (`bench/long_context.py` spawns one per run and flags `spilled`); check
  `torch.cuda.max_memory_allocated()` against the card when numbers look odd.
- The INT8 engine keeps the FP16 weights too (prefill runs the PyTorch path): 1.5B
  INT8 holds 3.1 + 1.8 GB.

## Session log

Short dated entries: what was done, what was learned, what is next.

- 2026-12-20: Phase 0 done. Environment on E:, Qwen2.5-0.5B baselines. llama.cpp at
  36-52% of roofline, ~1.1-1.6 ms/token fixed overhead (F3); kernel launch 8.3 us
  eager / 1.2 us CUDA graph (F5). Next: Nsight Systems profile of llama.cpp decode
  (ROADMAP phase 1).
- 2026-12-20: Phase 1 done. Nsight Systems on E:. llama.cpp already uses CUDA graphs
  (F6), 365 kernels in 2 graphs per token (F7). Per token: matvec 66%, small kernels
  25%, intra-token gaps 4%, inter-token CPU idle 11% (F8). The LM head matvec runs at
  100% of bandwidth, 896-row matvecs at 20%, 128-row at 7% (F9). Launch cost is not
  the main problem; small-kernel efficiency is. Next: phase 2, minimal engine in
  PyTorch with GPU argmax and one CUDA graph per token, then the kernel toolchain.
- 2026-12-20: Phase 2 first half. `engine/qwen2.py` matches transformers greedy
  output up to an FP16 tie (F10) and ties llama.cpp FP16 (~301-311 vs ~304 tok/s,
  F12) after cutting 1050 -> 540 kernels/token and switching to cuDNN attention
  (F11). Remaining FP16 losses: ~400 small kernels (695 us) and attention (232 us).
  Next: pick and set up the custom-kernel toolchain (ROADMAP phase 2), then the
  split-KV decode attention kernel.
- 2026-12-21: Phase 2 done. triton-windows 3.8 installed (no CUDA Toolkit needed).
  torch.compile backend 1.07-1.09x llama.cpp FP16 but copies KV-cache slices (F14).
  Hand-written Triton backend (`engine/triton_kernels.py`, 18 unit tests): 173
  kernels/token, 1.35-1.42x llama.cpp FP16 back to back, 77-78% of roofline, same
  tokens (F15). Triton GEMV matches/beats cuBLAS on every shape. Next: phase 3,
  weight-only INT8 GEMV and a back-to-back comparison with llama.cpp Q8_0.
- 2026-12-21: Phase 3, INT8. Weight-only INT8 GEMV (group-128 FP16 scales,
  `quantize_int8`), `Qwen2Engine(weights="int8")`, 25 unit tests. Quality: WikiText-2
  perplexity through the decode path (`bench/perplexity.py`) 13.786 vs 13.787 FP16
  (F16). The official GGUFs turned out to be a different checkpoint; same-weights
  GGUFs are now converted locally. Speed: engine INT8 1.11-1.15x llama.cpp Q8_0 and
  ahead of Q4_K_M; engine FP16 1.40-1.46x llama.cpp F16 (F17). Two measurement traps
  fixed on the way: run-time autotune picking slow configs (now an offline sweep,
  `engine/gemv_configs.json`) and clock ramp-up (warm-up in `engine_decode.py`).
  Next: small-matrix GEMVs (QKV/o_proj at ~230 GB/s in INT8), then fused RoPE/KV
  write and attention combine, then INT4.
- 2026-12-21: Small GEMVs. Single-tile path (all loads issued first when BLOCK_K >= K)
  takes ~0.5 us off QKV, end to end within noise (F18); small GEMVs are now ~1 us from
  a plain copy of their bytes. Sweep made sturdier (refinement round). Next: remove
  kernels: RoPE/KV write into the QKV GEMV epilogue, attention split + combine in one
  launch.
- 2026-12-21: Fusions. QKV GEMV now applies RoPE and writes the KV cache (decode
  QKV weights stored in RoPE pair order, `rope_pair_order`); attention split +
  combine in one launch via an atomic counter (last block merges). 173 -> 125
  kernels/token; engine INT8 1.17-1.23x llama.cpp Q8_0, FP16 1.48x F16; perplexity
  unchanged; 81 tests (F19). Next: large INT8 GEMVs, INT4, persistent kernel.
- 2026-12-21: Related work and stronger baselines. docs/RELATED_WORK.md (megakernels:
  Hazy, MPK, AutoMegaKernel; residency paper; Marlin; a near-identical RTX 4060 Triton
  study at parity with llama.cpp). ExLlamaV3 measured on the same model: 418 tok/s at
  8 bpw, host-bound at this size (F20). L2-prefetch idea rejected by an upper-bound
  measurement (F20). INT8 GEMV now scales once per group: engine INT8 755 tok/s,
  1.35x llama.cpp Q8_0, 1.8x ExLlamaV3, PPL equal to FP16 (F21). Next: INT4 vs
  Marlin/Q4_K_M, a second model (generality), persistent kernel.
- 2026-12-21: Generality and phase 4 cost. Scripts take `--model` (engine/models.py);
  Qwen2.5-1.5B runs unchanged (128/128 tokens): engine INT8 1.32-1.49x llama.cpp
  Q8_0, FP16 1.11-1.27x F16, Q4_K_M 6-14% ahead of INT8 at worse PPL (F23). Grid
  barrier 0.57 us vs graphed kernel boundary 0.68 us (F22); persistent GEMV chain with
  next-weight prefetch: 0.4-0.7 us/op over the same code unpersisted, ~0 over the
  tuned GEMV (F24). Megakernel deprioritised. Next: INT4 GEMV (group 128) vs Q4_K_M
  and Marlin, on both models.
- 2026-12-21: Robustness checks. Long context: the engine's lead collapsed past 8k
  tokens (0.43x at 32k) because decode attention merged one state per 64 positions
  serially; now bounded splits (16) with an online softmax: lead holds to 32k (F25).
  Memory: engines in one process were not freed and Windows spilled GPU memory to RAM
  silently; load/quantization peaks cut (1.5B INT8 7.66 -> 5.14 GB), INT8 keeps one
  weight copy; 1.5B results rerun (F23). Llama-3.2-1B runs (FP16 1.02-1.21x, INT8
  1.14-1.23x llama.cpp). llama.cpp's Q8_0 matvecs equal ours on large matrices; its
  loss is host round trip + unfused kernels; llama-bench is its best case (F26).
  Next: write-up; INT8 group size; INT4 for speed.
- 2026-12-21: Write-up (docs/STUDY.md, figures from bench/plots.py). Multi-token headroom
  (F27) and speculative decoding (F28): 0.5B drafts accepted at high rate; llama.cpp's
  speculative mode slower than plain on this GPU; a long-lived llama-server slows down
  after a few requests (fresh process per prompt). Next: on-GPU speculative loop.
- 2026-12-21: On-GPU speculative decoding (engine/speculative.py, F29): 1.5B + 0.5B draft
  400 tok/s vs 310 plain. Pitfalls: attention scores of Qwen2 overflow fp16 (compute in
  fp32); a K split must hold whole scale groups; Triton timings right after a new
  constexpr value can include compilation (repeat the measurement).
- 2026-12-21: Parallel answers (engine/parallel.py, F30): 16 samples per step for 1.5x
  one; GSM8K votes 1.5B 72.7 -> 85.3%, 3B 87.0 -> 93.0%. Qwen2.5-3B added (sharded
  checkpoint; INT8 loads quantize from CPU). GSM8K test split in .cache/data.
- 2026-12-21: Early-stopped voting (F31): rule chosen on GSM8K problems 0-299, measured
  on 300+. Keep that split: pick settings on 0-299 only, report on the rest.
- 2026-12-21: Sibling drafting in ParallelSampler (F32): stopped vote of 8 at about the
  time of one plain answer. Compare against a speculative single answer when quoting it.
- 2026-12-22: Weight streaming for models larger than VRAM rejected by estimate; 32-row
  passes retuned, sampling in one kernel (F33). Launch configs depend on the row count:
  retune when the rows change.
- 2026-12-22: 7B Q4_K_M rival check (F34). llama-server speed swings 4x between requests:
  store tokens and speeds, and report a floor next to the served time.
- 2026-12-23: First confirmatory test (docs/PROTOCOL.md, F35). GSM8K test problems
  1050-1318 are still unused: keep them for a later protocol. Quote the vote's cost
  against a speculative single answer (1.43x), not against plain decoding.
- 2026-12-23: docs/CLAIMS.md lists every claim by status: update it with each finding.
  docs/PROTOCOL2.md is a draft; do not run its test split before it is frozen. Check
  bench/power_sign_test.py before planning an accuracy comparison (F36).
- 2026-12-23: Protocol 2 run (F37). The ARC-Challenge test split is now used. GSM8K
  1050-1318 are still unused.
- 2026-12-23: docs/RESEARCH_PLAN.md holds the question, hypotheses H1-H3 and the order of
  work. Steps 1 and 2 need no GPU and come first.
- 2026-12-23: H1 holds (F39). When timing several settings, warm up after all graph
  captures and rotate the order: the first setting timed can come out 15-50% slow.
- 2026-12-27: Scope narrowed to this GPU. Pilot of the 7B vote (F40): it fits, 1.7-1.8x the
  time, but ARC-Challenge and GSM8K leave at most 2-3 points to gain. Before testing a gain,
  check that "any of the 8 right" sits well above the single answer. Next: a harder task.
- 2026-12-27: Second pilot (F41), MMLU-Pro: the vote leads by 10 points on 88 questions, not
  resolved. MMLU-Pro is unused from position 88 of the fixed order. llama-server steps with 8
  slots ran at two speeds (20 and 30 ms): look at ms per step before quoting a time ratio.
- 2026-12-27: F42. In llama-server, `n_cmpl` is slow outside slot 0, and with
  `--backend-sampling` its answers share their first token: send 8 requests instead. Next:
  protocol 3 on unused MMLU-Pro questions.
- 2026-12-27: Protocol 3 drafted, not frozen. The driver can hold the memory clock at 5001 MHz
  under llama-server (F43): run `bench/protocol3.py --check` before any timing with it.
- 2026-12-28: Clocks are left to the driver (F43): protocol 3 stores them and compares times at
  equal clocks. Rehearsal done, vote at 2.4x the time. Protocol 3 frozen; the test runs in short
  sessions (docs/NEXT_STEPS.md, step 4).
- 2026-12-31: Protocol 3 run (F44): the 7B vote beats its single answer by 5.0 points on
  MMLU-Pro (p = 0.0066) for 2.23x the time; much of the gain is questions where the single answer
  gave no letter. MMLU-Pro is unused from position 588. `server()` in `bench/speed_7b.py` goes on
  after about 2 minutes even if the model is not loaded, and the first request then fails: rerun.
  Next: design H3 (docs/NEXT_STEPS.md, step 6).
- 2026-12-31: H3: a rule from times alone looked good on stored runs (F45) and failed in the pilot
  (F46). Protocol 4 is frozen: 3B vote against the 7B at 5 s, about 27 minutes of GPU. Keep tests
  short: reuse stored answers and compute the sample size first. Never load the 3B with its draft and
  a vote in one process: it does not fit next to the desktop.
- 2026-12-31: Protocol 4 run (F47): with a hard limit of 5 s the voting 3B beats the 7B by 9.3 points
  (p = 0.0042); from 6 s on they are not told apart. Sensitive to speed: free GPU memory before timing
  the 3B's vote (8.8 ms per step with about 0.5 GB in use, 12 ms in the pilot). Next: the paper
  (docs/NEXT_STEPS.md, step 7).
- 2027-01-01: First draft of the paper, docs/PAPER.md, with a figure of the share right by time limit
  (`bench/plots.py deadline`). Every number was checked against `results/`. Next: review it and close
  its open points (docs/NEXT_STEPS.md, step 7).
- 2027-01-01: Novelty search (docs/RELATED_WORK.md, last section): only F47 was not found elsewhere; arXiv
  2612.40754 already plans model size and votes for an average time limit. Next: test F47 against a 7B
  that is asked for its final answer just before the limit.
- 2027-01-01: Protocol 5 run (F48): a 7B asked for its letter 0.1 s before the limit beats the voting 3B at 5 s by 9.0
  points (p = 0.0024). F47 holds only if late answers are thrown away. Under a time limit, always give the
  rival this option.
- 2027-01-01: Search for something specific to this card (F49): compressible CUDA memory reads up to 6x faster, only for data
  written by a copy or memset; weights as they are do not compress. Next: docs/NEXT_STEPS.md, step 8.
- 2027-01-01: Precision by block through compressible memory dropped (F50). Next candidate: cause and remedy of the reduced
  clocks (F43), docs/NEXT_STEPS.md, step 8.
- 2027-01-01: F51: at times the card drops to P3 under llama-server. A new CUDA context restores full
  clocks for about 10 s. Run `scripts/keep_clocks.py` beside llama-server for 1.5-1.7x speed, not during runs of a frozen protocol.
- 2027-01-01: F51 corrected: the slow clocks belong to a state of the machine (cores mostly at 1770 MHz or less), which ended by itself. F52: rules of the
  memory compression. Two findings specific to this card are worth finishing before looking for more.
- 2027-01-01: F53 (use of the compression), F54 (two llama-server defects, causes found), CARD.md and PAPER.md as reports. llama.cpp's bug form forbids
  pasted text from language models. Next: publish (licence, authors, remote).
- 2027-01-01: F55 (a vote gains by counting; stored answers). New plan in NEXT_STEPS.md: close the holes of the reports, other cards, compression in depth, INT4
  only after an estimate. `main` equals `protocol-3`; the repository is public, so every push is a publication.
- 2027-01-01: protocol 6 (F56): with the same help for the vote the 7B stays ahead at 5 s, 6.3 points, p = 0.040. No other card is available, so the plan relies on
  predictions, repeats and a second family of models. Check for other heavy jobs on the PC before a run against the clock.
- 2027-01-01: MIT licence. Protocol 7 (F57): a model of the memory compressor, built on 249 probes, predicts new data with a mean error of 5.0%. Next: phase 3 of NEXT_STEPS.md.
- 2027-01-01: F58, a map of the best method by time limit and cost of a vote (stored runs). Open in NEXT_STEPS.md: phase 3 (three days), phase 4 part 2 (Llama-3.2), phase 5 (estimate for INT4).
- 2027-01-01: F59, repeat day 1 of 3 (`bench/card_repeat.py`, protocol 8) passes. Slow clocks back at 18:08; closing Windows Task Manager did not end them.
- 2027-01-01: F60, INT4 dropped by an estimate. `bench/README.md` lists every script; add new ones there. Description, topics and CITATION.cff set. Open: phase 3 days 2 and 3, phase 4 part 2.
- 2027-01-01: protocol 9 (F61): a vote lifts Llama-3.2-1B by 12.7 points on GSM8K. README decision chart rewritten for newcomers. Open: phase 3, days 2 and 3.
