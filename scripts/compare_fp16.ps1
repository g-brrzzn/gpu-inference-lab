# Back-to-back FP16 decode comparison: llama.cpp vs every engine backend.
# GPU clocks vary between runs on this machine (no admin to lock them), so runtimes are
# only compared within one invocation of this script. Rounds alternate the runtimes.
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\compare_fp16.ps1 [-Rounds 2]

param([int]$Rounds = 2)

# 'Continue': Windows PowerShell 5.1 turns native stderr lines into errors under 'Stop'.
$ErrorActionPreference = 'Continue'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:HF_HOME = "$Root\.cache\hf"
$env:HF_HUB_OFFLINE = '1'
$py = "$Root\.venv\Scripts\python.exe"
$llama = (Get-ChildItem "$Root\third_party" -Directory -Filter 'llama.cpp-b*' | Select-Object -First 1).FullName  # binaries; llama.cpp-src-* is the source (GGUF converter)
$model = "$Root\models\Qwen2.5-0.5B-Instruct-GGUF\qwen2.5-0.5b-instruct-fp16.gguf"

$rows = @()
foreach ($r in 1..$Rounds) {
    $j = & "$llama\llama-bench.exe" -m $model -ngl 99 -p 0 -n 128 -r 7 -fa 1 -o json 2>$null | ConvertFrom-Json
    $rows += [pscustomobject]@{ round = $r; runtime = 'llama.cpp fp16 fa'; tok_s = [math]::Round($j[0].avg_ts, 1); match = '-' }
    foreach ($b in 'torch', 'compile', 'triton') {
        & $py bench\engine_decode.py --backend $b --reps 7 2>$null | Out-Null
        $suffix = if ($b -eq 'torch') { '' } else { "_$b" }
        $e = Get-Content "$Root\results\engine_decode$suffix.json" | ConvertFrom-Json
        $rows += [pscustomobject]@{ round = $r; runtime = "engine $b (graph)"; tok_s = $e.modes.graph.tok_s;
                                    match = "$($e.modes.graph.tokens_matching_reference)/$($e.n_gen)" }
    }
}
$rows | Format-Table -AutoSize
$rows | ConvertTo-Json | Out-File -Encoding utf8 "$Root\results\compare_fp16.json"
Write-Host 'wrote results\compare_fp16.json'
