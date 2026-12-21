# Nsight Systems capture of the custom engine's graph decode, then the per-token breakdown.
# Output: .cache\prof\engine_<tag>.{nsys-rep,sqlite} (git-ignored), results\nsys_engine_<tag>.json.
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\profile_engine.ps1 [-Tag fp16] [-Backend torch|compile|triton] [-Weights fp16|int8] [-Sync] [-Model Qwen2.5-1.5B-Instruct]

param([string]$Tag = 'fp16', [int]$NGen = 64, [switch]$Sync, [string]$Backend = 'torch', [string]$Weights = 'fp16', [string]$Model = 'Qwen2.5-0.5B-Instruct')

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$py = "$Root\.venv\Scripts\python.exe"
$nsys = (Get-ChildItem "$Root\third_party" -Recurse -Filter nsys.exe | Where-Object FullName -match 'target-windows-x64' | Select-Object -First 1).FullName
$out = "$Root\.cache\prof\engine_$Tag"
New-Item -ItemType Directory -Force "$Root\.cache\prof" | Out-Null
$extra = @('--backend', $Backend, '--weights', $Weights, '--model', $Model); if ($Sync) { $extra += '--sync' }

& $nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none `
    --force-overwrite=true -o $out -- $py bench\engine_profile_run.py --n-gen $NGen @extra
& $nsys export --type sqlite --force-overwrite true -o "$out.sqlite" "$out.nsys-rep"

$wb = & $py bench\engine_profile_run.py --print-bytes @extra
& $py bench\analyze_nsys.py "$out.sqlite" --name "engine_$Tag" --weights-bytes $wb --last ($NGen - 4)
