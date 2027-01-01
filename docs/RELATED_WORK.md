# Related work

What already exists on batch-1 LLM decode efficiency, and where this project stands
against it. Read critically: most numbers below are the authors' own, on hardware and
baselines that differ from ours. Sources were read on 2026-12-21; arXiv items marked
"abstract" were read from the abstract page only.

## Closest prior work

| Work | Setting | Main claim | Relation to this project |
|---|---|---|---|
| Hazy Research, "Look Ma, No Bubbles!" (May 2025) [1] | Llama-3.2-1B, BF16, batch 1, H100 / B200 | One megakernel for the whole forward; 78% of H100 bandwidth; ~2.5x vLLM, >1.5x SGLang on H100 (vLLM/SGLang "at most 50%" of bandwidth) | Same problem, datacenter GPUs. Our FP16 Triton engine reaches 85-86% of the 3070 Ti roofline (F19) without a megakernel, but see the caveat on slow vs fast GPUs below |
| Mirage Persistent Kernel, MPK (OSDI '26) [2] | Compiler from PyTorch to one persistent kernel; A100 / H100 / B200; five models | 1.0-1.7x over SGLang / vLLM | Automates what phase 4 would hand-write; no consumer GPUs reported |
| AutoMegaKernel (Jun 2026, abstract) [3] | Llama-family to one persistent CUDA kernel, W8A16; L4, L40S, A10G, RTX 5090; TinyLlama-1.1B | 1.08-1.33x over CUDA-graphed cuBLAS BF16; trails cuBLAS on A100/H100 (cross-SM sync) | Same W8A16 format as our INT8 path. Their baseline is BF16 cuBLAS (precision-asymmetric, as the authors say); ours is llama.cpp Q8_0 at equal bits |
| "Understanding GPU Megakernels: Why Residency Can Mislead" (Oct 2026, abstract) [4] | Reconstructs ThunderKittens and VDCores megakernels as separate kernels on H100 | Separate kernels + PDL (programmatic dependent launch) recover most of it: -5.7% decode latency in TK from PDL; the gain comes from overlapping startup and operand loads, not from occupying idle SMs | Suggests the megakernel's value is overlap. PDL needs sm_90+; on Ampere (sm_86) the only ways to overlap across ops are a persistent kernel or fusion |
| "Memory-Bound but Not Bandwidth-Limited" (May 2026, abstract) [5] | 7-8B models, BF16, H100 / A100 / L40S / L4 | Achieved fraction of the memory floor falls as peak bandwidth rises: L4 ~81%, H100 ~27% (Qwen2.5-7B, ctx 2048). CUDA graphs: +25.9% on H100, +2.8% on L4. On L4, GPTQ + ExLlamaV2 kernels 17.4 ms/step vs BF16 62.3, AWQ + Marlin 45.2 | Explains why a 600 GB/s consumer GPU is an easier target than an H100: per-token fixed costs are a smaller share. Our percentages must not be compared with H100 percentages |
| PyTorch forum: batch-1 PyTorch + Triton at parity with llama.cpp on an RTX 4060 (Nov 2026) [6] | Qwen3-1.7B, Triton INT8 weight-only GEMV, Windows, RTX 4060 | 111.9 tok/s, 1.02x llama.cpp Q8_0 (via Ollama defaults); steps: sync-free CUDA graph +6%, end-to-end-tuned config +9%, KV cache sized to request +6% | Almost the same stack and hardware class. Their result is parity, ours 1.17-1.23x (F19) on a 3.4x smaller model, where fixed costs weigh more and fusions pay more. No bandwidth figures were reported there |
| MegaQwen (2025-26, GitHub) [9]; Lucebox megakernel [10] | Qwen3-0.6B BF16 (MegaQwen), Qwen3.5-0.8B (Lucebox); one cooperative persistent kernel; RTX 3090 (Ampere) | MegaQwen: 525-531 tok/s at short context, 422 at position 200; "latency-bound by synchronization"; 140-225 `grid.sync()` per token; empty-kernel test: 0.73 us per `grid.sync()` vs 0.83 us per kernel in a CUDA graph. Lucebox: 413 tok/s at 220 W | The only megakernels found on a consumer Ampere GPU. Their own sync measurement says a barrier is barely cheaper than a graphed kernel boundary, as measured here (F22). MegaQwen's baselines are weak (llama.cpp "GGUF F16" at 50 tok/s in a 200-token run, below its HF number), so its speedups are not comparable; its absolute numbers are self-reported. Lucebox's megakernel page returned 404 when read |
| Weight prefetch across op boundaries: ThunderKittens Llama-1B megakernel (as described in [4]), Cohere North Mini Code megakernel [11], AutoMegaKernel [3], SamuelReeder/megakernels [12] | Persistent kernels, datacenter and consumer GPUs | Loader warps / blocks fetch the next op's weights while the current op finishes, since weights do not depend on activations. [12] reports Qwen3.5-0.8B INT8 at 955 tok/s on an RTX 5080, 2.1x llama.cpp (README claim, not checked) | The pattern this project's prefetch test (`bench/persistent_chain.py`) measures on sm_86 is known; the open question here is only how much it is worth on Ampere, where F22 shows the barrier itself saves almost nothing |
| Marlin (IST-DASLab, 2024) [7] | FP16 x INT4 GEMM, Ampere, GPTQ group-128 weights | Near-ideal ~3.9x over FP16 up to batch 16-32 on large matrices (A10) | The reference INT4 kernel for Ampere. An INT4 path here should be judged against it, not only against llama.cpp Q4_K_M |
| ExLlamaV2 / ExLlamaV3 (turboderp) | EXL2 / EXL3 quantization + CUDA kernels | Commonly reported as 50-85% faster than llama.cpp for token generation on NVIDIA (secondary source, 8-13B models) [8] | Measured here on the same model and GPU: 418 tok/s at 8.0 bpw, 413-467 at 4.0 bpw, host-bound at 0.5B (F20, F21); the engine's INT8 is 1.8x faster. Says nothing about 7B+ models, where ExLlama's kernels matter most |

## Critical reading

- **Nothing here is a new technique.** Fusion (RMSNorm prologue, SiLU/RoPE/KV
  epilogues), CUDA graphs, split-KV decode attention, weight-only INT8 with group
  scales: all are known and used in the systems above. What this project adds is a
  measured, reproducible account of one consumer GPU: where the time goes (F8, F19),
  which measurement traps distort results (F13, F17), and how far fusion goes before a
  persistent kernel is needed.
- **Percent-of-roofline does not transfer across GPUs.** [5] shows the achievable
  fraction drops as bandwidth rises, because fixed per-token costs (launches, syncs,
  latency-bound small kernels) do not shrink with bandwidth. 85% on a 608 GB/s card
  and 78% on a 3.35 TB/s H100 are not the same achievement.
- **Speedups depend on the model size.** Smaller models have smaller matrices and
  more fixed cost per byte, so fusion helps more. [6] (1.7B) found parity where this
  project (0.5B) finds 1.2x; Hazy's 1B result is similar in spirit. The same kernels
  on a 7B model are expected to gain less.
- **Baselines matter.** [3] compares W8A16 with BF16; [6] uses Ollama's defaults; the
  first llama.cpp comparison here used GGUFs from a different checkpoint (F16). Equal
  weights, equal bits and back-to-back runs are needed for a fair claim.
- **Overlap on Ampere:** the residency paper [4] attributes megakernel gains to
  cross-op overlap. Tested here cheaply as an upper bound: small GEMVs run only
  ~0.36 us faster with weights already in L2 (F20), so prefetching across ops would
  gain < 1% on this GPU. What remains is per-kernel fixed cost, which only a
  persistent kernel removes.
- **Barriers vs boundaries on Ampere:** a grid barrier costs ~0.57 us here and a
  CUDA-graph kernel boundary ~0.68 us (F22; MegaQwen measured 0.73 vs 0.83 us on an
  RTX 3090). A megakernel on sm_86 therefore gains little from removing launches; any
  gain must come from overlapping weight loads with the wait.
- **Where llama.cpp loses at batch 1 (F26):** not in its quantized matvec kernels,
  which match the engine's on large matrices, but in the per-token host round trip
  (logits copy + CPU sampling), unfused per-layer kernels and launch gaps. Its
  experimental backend sampling (2025, ggml-org/llama.cpp PR 17004) did not change
  generation speed here. llama-bench (no sampling) is llama.cpp's best case.

## Sources

1. https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles
2. https://arxiv.org/abs/2512.22219 ; https://www.usenix.org/conference/osdi26/presentation/cheng ; https://github.com/mirage-project/mirage
3. https://arxiv.org/abs/2606.09682
4. https://arxiv.org/abs/2611.00495
5. https://arxiv.org/abs/2605.30571
6. https://discuss.pytorch.org/t/batch-1-llm-decoding-in-pytorch-triton-approximately-at-parity-with-llama-cpp-on-an-rtx-4060-looking-for-independent-reproductions/225725
7. https://github.com/IST-DASLab/marlin ; https://arxiv.org/abs/2408.11743
8. https://insiderllm.com/guides/exllamav2-vs-llamacpp-speed-comparison/
9. https://github.com/Infatoshi/MegaQwen (README, experiments/RESULTS.md, DEVLOG.md)
10. https://github.com/Luce-Org/lucebox-hub (README via search summary; megakernel folder not readable)
11. https://cohere.com/blog/megakernels (via search summary)
12. https://github.com/SamuelReeder/megakernels (via search summary)

## Parallel answers and voting (F30-F32)

- Drafts from the other samples: Li et al., "Speculative Decoding for Multi-Sample
  Inference", arXiv 2503.05330 (Findings of EMNLP 2025). F32 is a simple form of it.
- Stopping parallel samples early: MARS, arXiv 2606.12935, argues that stopping at
  consensus can lock in early errors on hard questions and certifies a margin instead.
  F31 sees at most a small loss against the full vote.
- More diverse samples for the same vote: arithmetic sampling, arXiv 2210.15458.
- Whole speculative cycles in one CUDA graph also exist on server GPUs (HeadStart, arXiv
  2612.06227).
- Splitting GPU concurrency between parallel branches and speculation: "Faster and Better
  LLMs via Latency-Aware Test-Time Scaling", arXiv 2505.19634. Close to F32's trade-off.
- A draft that reads part of the target's own weight bits: SPEQ, arXiv 2510.18525.
- Small model with many samples against a larger one, at equal compute rather than equal
  time: Hassid et al., arXiv 2404.00725.
- Model size, precision and votes under a fixed memory budget: "Not All Bits Are Equal",
  arXiv 2510.10964. Closest to the plan's question; its budget is memory, not time. Read on
  2027-01-01 up to section 5, the rest in summary: votes pay off above about 4.2 GB of weights; no time
  per question for votes, no draft models, no hard limit.
- Votes with models up to 1B: "When Self-Consistency Hurts", arXiv 2611.11201. Gains of
  1.5-7 points in seven of eight cells and a loss of 3 in one, 200 problems each; time was
  not measured.
- Draft acceptance as a sign of error: "Speculative Decoding Already Knows Where Your Model
  Is Unsure", arXiv 2612.35041. Same idea as F38, studied in more depth.
- Agreement among cheap answers to decide when to call a larger model: semantic cascades,
  arXiv 2509.21837. F30 and F38 find no gain from it in wall time on one GPU.
- How much parallelism is nearly free: arXiv 2605.30851.
- Predicting latency on GPUs not seen before: KernelSight-LM, arXiv 2606.28565; WattGPU,
  arXiv 2607.02391. Hardware-aware search of speculative settings: SpecSearch, arXiv
  2611.22296. None of them chooses between model size, drafts and votes by accuracy.
- Model size against a time budget, the closest to H3 (read for F45, 2026-12-31):
  - "An Empirical Study of LLM Reasoning Ability Under Strict Output Length Constraint" (EMNLP
    2025, main 389): 30 models cut at token budgets that are mapped to latency on an A800; medium
    sizes win under strict limits and larger ones when they are relaxed. Searched for voting and
    draft models as arms and for time percentiles: none found.
  - EdgeReasoning, arXiv 2511.01866: sizes, token budgets and parallel votes on a Jetson AGX Orin,
    by mean latency, with a latency model checked on held-out questions. No draft models, no vote
    of a small model against one answer of a larger one at equal time, no percentiles.
  - Seen in search results only: TimeBill, arXiv 2512.21859 (hard time budgets for one model);
    arXiv 2509.09864 (latency-aware test-time compute); LMEdge, arXiv 2607.17175 (choice of model
    and precision per query on edge clusters).

## How new are the results? (search of 2027-01-01)

Eight searches, three papers read nearly in full (HTML), one searched in its PDF. "Not found" means not
found in these searches.

| Result here | Already known | What is left |
|---|---|---|
| Parallel answers are cheap at batch 1 (F30) | Yes: arXiv 2505.19634, 2605.30851, 2509.23324, 2612.40754 | Numbers for this card |
| Step times follow from a few hardware constants (F39) | Yes, and further: 2612.40754 predicts from a 2-minute probe and tests it on other Macs (7.5-18.8% error) | Nothing beyond a CUDA example |
| A stopped vote beats one answer (F35, F37, F44) | Yes as a method (self-consistency; short-m@k, 2505.17813; 2606.12935) | Its cost against an answer sped up by a draft model: not found elsewhere |
| On average time a larger model beats a voting smaller one (F37) | Yes: 2612.40754 finds 8.7-11.9 points for Qwen3-4B over a voting 1.7B at about equal estimated time. 2509.23324 finds the opposite on phones, with a reward model instead of a vote | Measured times, drafted rival, rules fixed first |
| Small models can win under strict limits | Yes for single answers: Sun et al., EMNLP 2025 | |
| Averages mislead under a hard deadline (F45) | Yes in general: 2611.11910, for thinking against fast modes of hosted models | The choice between model size and votes |
| At a hard limit near the larger model's average time, a voting smaller model beats it (F47) | Not found | Little: it reverses when the larger model is asked for its answer in time (F48) |
| A larger model asked for its answer in time beats a voting smaller one at every limit from 3 to 8 s (F48), and at 5 s also when the vote gets the same help (F56) | In part: that asking beats cutting is Sun et al., EMNLP 2025 | The comparison with votes: not found |

- **"Probe, Predict, Plan"**, arXiv 2612.40754 (24 Dec 2026), is the closest work: it picks model size, reasoning
  budget and number of votes for a time limit on personal machines (Apple, MLX), with rules fixed in
  advance. Its limit is the mean time over questions; late questions are not counted as wrong. No draft
  models, no stopping on agreement in the text read. It does much of what H3 set out to do.
- **Threat to F47:** Sun et al. find that stopping early and asking for the final answer beats a plain cut on all
  their models and both tasks. The 7B in F47 is cut without that. Tested in F48: the result reverses.

## Ideas specific to this card (search of 2027-01-01)

- **Compute data compression** (F49): documented by NVIDIA for Hopper as inline compression. Forum threads report no gain on an
  A100 (264173, 160474), a gain on an RTX 4090, and none for sparse solvers on an RTX 3090 and 4090 (302504). Nothing found
  on a gain on GeForce 30 cards, on the way of writing or on the weights of language models.
- **Reduced clocks under llama-server** (F43): known as a complaint (ggml-org/llama.cpp issue 17880, RTX 3060, 3080 Ti, 3090 on
  Windows 11), cause not found there. Reported workarounds: a monitoring program left open, or "CUDA - Force P2 State" off.
  Tools that set the performance state exist (nvidia-pstated). A new CUDA context as the remedy (F51): not found.
- **The rules of that compression** (F57): four searches on 2027-01-01 found no description of the algorithm and no measurement by kind of data. NVIDIA's GTC 2020 slides on Ampere (s21819, seen
  through a search summary) name ratios of 2x and 4x for the A100. A paper from TU Hamburg on compressors for GPU memory (tore.tuhh.de) could not be opened and may be relevant.
- **Texture units to decode block-compressed weights:** no use for language models found in one search; not tested here.
