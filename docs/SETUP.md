# Setup

## Machine

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 3070 Ti, 8 GB GDDR6X, GA104, compute capability 8.6, 48 SMs, 4 MiB L2 |
| CPU | AMD Ryzen 5 7600 |
| OS | Windows 11 Pro, driver 610.88 (WDDM, supports CUDA up to 13.3) |
| Disk | project lives on `E:` (Patriot Burst Elite 480 GB SSD) |

## Software installed for this project

Everything below lives inside the repository folder; nothing was installed system-wide.

| What | Where | Notes |
|---|---|---|
| Python 3.12.14 venv | `.venv/` | created by `uv sync`; interpreter from uv's managed Pythons |
| PyTorch 2.14.1+cu130 | `.venv/` | wheel bundles the CUDA 13.0 runtime; no CUDA toolkit needed for it |
| transformers 5.x, huggingface_hub, gguf, numpy, pandas, matplotlib | `.venv/` | see `pyproject.toml` / `uv.lock` |
| llama.cpp b13554, CUDA 12.4 build | `third_party/llama.cpp-b13554/` | official ggml-org release zip + cudart zip |
| uv package cache | `.cache/uv/` | set by `UV_CACHE_DIR` in the scripts |
| Hugging Face cache | `.cache/hf/` | set by `HF_HOME` in the scripts |
| Models | `models/` | Qwen2.5-0.5B-Instruct safetensors + GGUF fp16, q8_0, q4_k_m |
| triton-windows 3.8.0.post29 | `.venv/` | Triton for Windows; bundles TinyCC and a minimal CUDA toolchain (ptxas); enables `@triton.jit` and `torch.compile` |
| pytest, sentencepiece (dev) | `.venv/` | `tests/`; sentencepiece is imported by llama.cpp's GGUF converter |
| pyarrow | `.venv/` | reads the WikiText-2 parquet for `bench/perplexity.py` |
| llama.cpp b13554 source | `third_party/llama.cpp-src-b13554/` | tag zip from GitHub; used for `convert_hf_to_gguf.py` (+ its `gguf-py`, via `PYTHONPATH`) |
| Second model | `models/Qwen2.5-1.5B-Instruct/` | `hf download Qwen/Qwen2.5-1.5B-Instruct`; same architecture, 3.1 GB FP16 (generality check, F23) |
| Same-weights GGUFs | `models/<model>-GGUF-local/` (0.5B and 1.5B) | f16 (converted), q8_0 and q4_k_m (`llama-quantize`); used for all llama.cpp comparisons from FINDINGS F16 on |
| Second venv for ExLlamaV3 | `.venv-exl3/` | Python 3.12, torch 2.13.0+cu132, exllamav3 1.7.5 official Windows wheel (`...+cu132.torch2.13.0-cp312-cp312-win_amd64.whl` from the GitHub release), `tokenizers<0.23` (1.0 removed `no_truncation`, which exllamav3 calls). Separate because the compiled extension is tied to torch 2.13; created by hand, see AGENTS.md |
| EXL3 models | `models/Qwen2.5-{0.5B,1.5B}-Instruct-exl3-{8.0,4.0}bpw/` | `python -m exllamav3.conversion.convert_model -i models\Qwen2.5-0.5B-Instruct -o <out> -w .cache\exl3work\<bits> -b <bits> -hb <8 or 6>` |
| WikiText-2 raw test | `.cache/data/wiki.test.raw` | from `Salesforce/wikitext` (parquet), concatenated |
| Triton / TorchInductor caches | `.cache/triton/`, `.cache/inductor/` | set by `engine/__init__.py` (`TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`) |
| Nsight Systems 2026.6.1 | `third_party/nsys-2026.6.1/` | CLI at `target-windows-x64\nsys.exe`, GUI at `host-windows-x64\nsys-ui.exe`; extracted from the official MSI, see ROADMAP Decisions. ARM64 folders deleted |

Already present on the machine and used: uv, git, CMake, Ninja, Visual Studio 2022
Build Tools (MSVC, needed later for C++/CUDA extensions).

Not installed (not needed so far): CUDA Toolkit (nvcc), Nsight Compute. The CUDA
C++ route (phase 4) will need nvcc; candidate without a system install: the
`nvidia-cuda-nvcc` wheels from PyPI. Install to `E:` and record the paths here.

Note: `nsys profile` writes a temporary `.qdstrm` under
`%LOCALAPPDATA%\nsys-<user>` on `C:` during a capture; it is small and removed after.

## Environment variables the scripts set

- `UV_CACHE_DIR=<repo>\.cache\uv`
- `HF_HOME=<repo>\.cache\hf`, `HF_HUB_OFFLINE=1` for benchmarks, `HF_HUB_DISABLE_TELEMETRY=1`

When running a bench script by hand, set `HF_HOME` the same way, or transformers will
use the default cache under the user profile on `C:`.

## Measurement hygiene

- Close games, video players and GPU-accelerated browsers before benchmarking: they
  share VRAM bandwidth. Phase-0 numbers were taken with a browser open.
- Benchmarks report the median (PyTorch scripts) or mean +/- stddev (llama-bench).
- Under WDDM the GPU also drives the display; a second GPU or headless runs are not
  available on this machine.
- GPU clocks are not locked (`nvidia-smi -lgc` needs admin), so absolute numbers
  drift 10-20% between runs (FINDINGS F13). Compare runtimes back to back with
  `scripts/compare_fp16.ps1` / `scripts/compare_quant.ps1`.
- Idle, the GPU sits in P5 (memory at 810 MHz) and needs ~1 s of steady load to reach
  full clocks; short benchmarks must warm up first (F17).

Added for F30: `models/Qwen2.5-3B-Instruct` (`hf download Qwen/Qwen2.5-3B-Instruct`,
two safetensors shards) and `.cache/data/gsm8k_test.parquet` (`openai/gsm8k`, file
`main/test-00000-of-00001.parquet`, dataset repo).

Added for F34: `models/Qwen2.5-7B-Instruct-GGUF` (`hf download
Qwen/Qwen2.5-7B-Instruct-GGUF --include "qwen2.5-7b-instruct-q4_k_m*"`, two parts; llama.cpp
is given the first).

## MMLU-Pro (F41, protocol 3)

`TIGER-Lab/MMLU-Pro` from Hugging Face, 4.2 MB, revision
`b189ec765aa7ed75c8acfea42df31fdae71f97be`, in `.cache/data/mmlu_pro/data/`. Download again,
with `HF_HOME` set as in AGENTS.md:

```powershell
.venv\Scripts\hf.exe download TIGER-Lab/MMLU-Pro --repo-type dataset --revision b189ec765aa7ed75c8acfea42df31fdae71f97be --include "data/*.parquet" --local-dir .cache\data\mmlu_pro
```
