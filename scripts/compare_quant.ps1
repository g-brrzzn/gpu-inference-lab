# Back-to-back decode comparison across weight formats: llama.cpp FP16 / Q8_0 / Q4_K_M
# vs the engine's Triton backend with FP16 / INT8 weights. Rounds alternate runtimes,
# since GPU clocks drift between runs (FINDINGS F13).
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\compare_quant.ps1 [-Rounds 2] [-Model Qwen2.5-1.5B-Instruct]

# GGUFs converted from the same safetensors the engine loads (FINDINGS F16): the official
# Qwen GGUF repo is an earlier checkpoint revision.
param([int]$Rounds = 2, [string[]]$EngineWeights = @('fp16', 'int8'),
      [string]$Model = 'Qwen2.5-0.5B-Instruct',
      [string[]]$Exl3Bpw = @('8.0', '4.0'))
$GgufDir = "models\$Model-GGUF-local"   # scripts\convert_gguf.ps1
$Exl3Models = $Exl3Bpw | ForEach-Object { "$Model-exl3-$($_)bpw" }
$Default = $Model -eq 'Qwen2.5-0.5B-Instruct'
$ModelSuffix = if ($Default) { '' } else { '_' + ($Model.ToLower() -replace '-instruct$', '') }

# 'Continue': Windows PowerShell 5.1 turns native stderr lines into errors under 'Stop'.
$ErrorActionPreference = 'Continue'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:HF_HOME = "$Root\.cache\hf"
$env:HF_HUB_OFFLINE = '1'
$py = "$Root\.venv\Scripts\python.exe"
$llama = (Get-ChildItem "$Root\third_party" -Directory -Filter 'llama.cpp-b*' | Select-Object -First 1).FullName  # binaries; llama.cpp-src-* is the source (GGUF converter)

$rows = @()
foreach ($r in 1..$Rounds) {
    foreach ($q in 'f16', 'q8_0', 'q4_k_m') {
        $m = "$Root\$GgufDir\$($Model.ToLower())-$q.gguf"
        $j = & "$llama\llama-bench.exe" -m $m -ngl 99 -p 0 -n 128 -r 10 -fa 1 -o json 2>$null | ConvertFrom-Json
        $rows += [pscustomobject]@{ round = $r; runtime = "llama.cpp $q"; tok_s = [math]::Round($j[0].avg_ts, 1); match = '-' }
    }
    foreach ($w in $EngineWeights) {
        & $py bench\engine_decode.py --backend triton --weights $w --reps 7 --model $Model 2>$null | Out-Null
        $suffix = if ($w -eq 'fp16') { '_triton' } else { "_triton_$w" }
        $e = Get-Content "$Root\results\engine_decode$suffix$ModelSuffix.json" | ConvertFrom-Json
        $rows += [pscustomobject]@{ round = $r; runtime = "engine triton $w"; tok_s = $e.modes.graph.tok_s;
                                    match = "$($e.modes.graph.tokens_matching_reference)/$($e.n_gen)" }
    }
    # ExLlamaV3 (separate venv, FINDINGS F20); skipped when the venv is absent
    $exl3py = "$Root\.venv-exl3\Scripts\python.exe"
    if (Test-Path $exl3py) {
        foreach ($m in $Exl3Models) {
            if (-not (Test-Path "$Root\models\$m")) { continue }
            & $exl3py bench\exl3_bench.py "models\$m" --reps 7 --no-ppl 2>$null | Out-Null
            $e = (Get-Content "$Root\results\exl3_bench.json" | ConvertFrom-Json).$m
            $rows += [pscustomobject]@{ round = $r; runtime = "exllamav3 $($m -replace '^.*exl3-', '')"; tok_s = $e.decode_tok_s_median; match = '-' }
        }
    }
}
$rows | Format-Table -AutoSize
$rows | ConvertTo-Json | Out-File -Encoding utf8 "$Root\results\compare_quant$ModelSuffix.json"
Write-Host "wrote results\compare_quant$ModelSuffix.json"
