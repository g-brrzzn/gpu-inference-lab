# Reproducible setup for gpu-inference-lab on Windows (PowerShell).
# Everything lands inside the repository folder: venv, caches, llama.cpp binaries, models.
# Large artifacts (.venv, .cache, third_party, models) are git-ignored.
#
# Requirements already on the machine: NVIDIA driver with CUDA >= 13.0 support, uv, git.
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\setup.ps1

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$env:UV_CACHE_DIR = "$Root\.cache\uv"
$env:HF_HOME = "$Root\.cache\hf"
$env:HF_HUB_DISABLE_TELEMETRY = '1'

# 1. Python env (Python 3.12, PyTorch 2.14.1 + CUDA 13.0 wheels; see pyproject.toml)
uv sync

# 2. llama.cpp prebuilt CUDA 12.4 build (baseline runtime). The CUDA 13.5 build needs a
#    newer driver than CUDA 13.3, so the 12.4 build is used.
$Build = 'b13554'
$LlamaDir = "$Root\third_party\llama.cpp-$Build"
if (-not (Test-Path "$LlamaDir\llama-bench.exe")) {
    New-Item -ItemType Directory -Force $LlamaDir, "$Root\.cache" | Out-Null
    $base = "https://github.com/ggml-org/llama.cpp/releases/download/$Build"
    $ProgressPreference = 'SilentlyContinue'
    foreach ($f in "llama-$Build-bin-win-cuda-12.4-x64.zip", 'cudart-llama-bin-win-cuda-12.4-x64.zip') {
        Invoke-WebRequest "$base/$f" -OutFile "$Root\.cache\$f"
        Expand-Archive "$Root\.cache\$f" -DestinationPath $LlamaDir -Force
    }
}

# 3. Models: Qwen2.5-0.5B-Instruct (Apache-2.0) as safetensors and GGUF quants
$hf = "$Root\.venv\Scripts\hf.exe"
& $hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir "$Root\models\Qwen2.5-0.5B-Instruct"
foreach ($q in 'fp16', 'q8_0', 'q4_k_m') {
    & $hf download Qwen/Qwen2.5-0.5B-Instruct-GGUF "qwen2.5-0.5b-instruct-$q.gguf" `
        --local-dir "$Root\models\Qwen2.5-0.5B-Instruct-GGUF"
}

# 4. GGUFs converted from the same safetensors the engine loads. The official GGUF repo
#    above is an earlier checkpoint revision (FINDINGS F16), so quality comparisons use
#    these. The converter comes from the llama.cpp source of the same build.
$Src = "$Root\third_party\llama.cpp-src-$Build"
if (-not (Test-Path "$Src\convert_hf_to_gguf.py")) {
    $ProgressPreference = 'SilentlyContinue'
    Invoke-WebRequest "https://github.com/ggml-org/llama.cpp/archive/refs/tags/$Build.zip" -OutFile "$Root\.cache\llama-src.zip"
    Expand-Archive "$Root\.cache\llama-src.zip" -DestinationPath "$Root\.cache\llama-src" -Force
    Move-Item "$Root\.cache\llama-src\llama.cpp-$Build" $Src
    Remove-Item "$Root\.cache\llama-src.zip", "$Root\.cache\llama-src" -Recurse -Force
}
& "$PSScriptRoot\convert_gguf.ps1" -Model 'Qwen2.5-0.5B-Instruct'

# 5. Perplexity text: WikiText-2 raw test split, concatenated as llama-perplexity expects
$Wiki = "$Root\.cache\data\wiki.test.raw"
if (-not (Test-Path $Wiki)) {
    & $hf download Salesforce/wikitext wikitext-2-raw-v1/test-00000-of-00001.parquet --repo-type dataset `
        --local-dir "$Root\.cache\data\wikitext"
    & "$Root\.venv\Scripts\python.exe" -c "import pandas as pd, pathlib; d = pd.read_parquet(r'$Root\.cache\data\wikitext\wikitext-2-raw-v1\test-00000-of-00001.parquet'); pathlib.Path(r'$Wiki').write_text(''.join(d.text), encoding='utf-8', newline='\n')"
}

Write-Host 'Setup done. Next: scripts\run_baselines.ps1'
