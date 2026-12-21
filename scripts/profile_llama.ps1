# Nsight Systems capture of llama.cpp batch-1 decode, then the per-token breakdown.
# Output: .cache\prof\llama_<quant>_tg.{nsys-rep,sqlite} (git-ignored) and
#         results\nsys_llama_<quant>.json (committed). See docs/FINDINGS.md F6-F9.
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\profile_llama.ps1 [-Quant q4_k_m] [-Model Llama-3.2-1B-Instruct]
# Without -Model: the official Qwen2.5-0.5B GGUF (F6-F9). With -Model: the same-weights
# GGUF from scripts\convert_gguf.ps1; output names get the model suffix.

param([string]$Quant = 'q4_k_m', [int]$NGen = 64, [string]$Model = '')

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$py = "$Root\.venv\Scripts\python.exe"
$nsys = (Get-ChildItem "$Root\third_party" -Recurse -Filter nsys.exe | Where-Object FullName -match 'target-windows-x64' | Select-Object -First 1).FullName
$llama = (Get-ChildItem "$Root\third_party" -Directory -Filter 'llama.cpp-b*' | Select-Object -First 1).FullName  # binaries; llama.cpp-src-* is the source (GGUF converter)
# $gguf, not $model: PowerShell names are case-insensitive and $Model is the parameter.
$tag = ''
$gguf = "$Root\models\Qwen2.5-0.5B-Instruct-GGUF\qwen2.5-0.5b-instruct-$Quant.gguf"
if ($Model) {
    $gguf = "$Root\models\$Model-GGUF-local\$($Model.ToLower())-$Quant.gguf"
    $tag = '_' + ($Model.ToLower() -replace '-instruct$', '')
}
$out = "$Root\.cache\prof\llama_${Quant}${tag}_tg"
New-Item -ItemType Directory -Force "$Root\.cache\prof" | Out-Null

# --cuda-graph-trace=node records every kernel inside the CUDA graphs llama.cpp launches.
# CPU sampling needs admin rights and is off.
& $nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none `
    --force-overwrite=true -o $out -- "$llama\llama-bench.exe" -m $gguf -ngl 99 -p 0 -n $NGen -r 1 -fa 1
& $nsys export --type sqlite --force-overwrite true -o "$out.sqlite" "$out.nsys-rep"

$wb = & $py -c "import sys; sys.path.insert(0, 'bench'); from pathlib import Path; from roofline import gguf_token_bytes; print(gguf_token_bytes(Path(r'$gguf')).weights)"
& $py bench\analyze_nsys.py "$out.sqlite" --name "llama_$Quant$tag" --weights-bytes $wb --last ($NGen / 2)
