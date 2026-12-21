# Converts a Hugging Face snapshot in models\<Model> to GGUF (F16, then Q8_0 and Q4_K_M
# with llama-quantize) in models\<Model>-GGUF-local. Same weights as the engine loads
# (FINDINGS F16). Skips files that already exist.
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\convert_gguf.ps1 [-Model Qwen2.5-1.5B-Instruct]

param([string]$Model = 'Qwen2.5-0.5B-Instruct')

$ErrorActionPreference = 'Continue'
$Root = Split-Path -Parent $PSScriptRoot
$Src = (Get-ChildItem "$Root\third_party" -Directory -Filter 'llama.cpp-src-b*' | Select-Object -First 1).FullName
$LlamaDir = (Get-ChildItem "$Root\third_party" -Directory -Filter 'llama.cpp-b*' | Select-Object -First 1).FullName
$Local = "$Root\models\$Model-GGUF-local"
$base = $Model.ToLower()
$F16 = "$Local\$base-f16.gguf"
if (-not (Test-Path $F16)) {
    New-Item -ItemType Directory -Force $Local | Out-Null
    $env:PYTHONPATH = "$Src\gguf-py"
    & "$Root\.venv\Scripts\python.exe" "$Src\convert_hf_to_gguf.py" "$Root\models\$Model" --outtype f16 --outfile $F16
    Remove-Item Env:\PYTHONPATH
}
foreach ($q in 'Q8_0', 'Q4_K_M') {
    $out = "$Local\$base-$($q.ToLower()).gguf"
    if (-not (Test-Path $out)) { & "$LlamaDir\llama-quantize.exe" $F16 $out $q }
}
Get-ChildItem $Local -Filter '*.gguf' | Format-Table Name, Length
