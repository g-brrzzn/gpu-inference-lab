# Runs every phase-0 measurement in order and refreshes results/*.json.
# Close GPU-heavy apps first (games, video, browsers with hardware acceleration):
# they share VRAM bandwidth and add noise.
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\run_baselines.ps1

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:HF_HOME = "$Root\.cache\hf"
$env:HF_HUB_OFFLINE = '1'
$py = "$Root\.venv\Scripts\python.exe"

& $py bench\membw.py            # 1. achievable bandwidth -> results/membw.json (roofline input)
& $py bench\roofline.py         # 2. bytes/token and roofline per GGUF (stdout only)
& $py bench\launch_overhead.py  # 3. kernel launch cost, eager vs CUDA graph
& $py bench\run_llama_bench.py  # 4. llama.cpp baseline -> results/llama_bench.json
& $py bench\hf_decode.py        # 5. transformers FP16 baseline -> results/hf_decode_sdpa.json
& $py bench\attn_decode_variants.py  # 6. decode attention variants -> results/attn_decode_variants.json
& $py bench\engine_decode.py    # 7. custom engine: correctness + tok/s -> results/engine_decode.json
& $py bench\gemv_shapes.py      # 8. Triton GEMV vs cuBLAS per weight shape -> results/gemv_shapes.json
& $py bench\engine_decode.py --backend triton --weights int8  # 9. INT8 engine -> results/engine_decode_triton_int8.json
& $py bench\perplexity.py       # 10. WikiText-2 perplexity, engine FP16 vs INT8 -> results/perplexity.json
& $py -m pytest tests -q        # 11. kernel unit tests
# Head-to-head across runtimes (back to back): scripts\compare_fp16.ps1, scripts\compare_quant.ps1
# GEMV launch configs (engine/gemv_configs.json): bench\tune_gemv.py, only after kernel changes
