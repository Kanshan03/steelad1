param(
    [string]$PythonExe = "C:\Users\kans\.conda\envs\steelad-cu130\python.exe",
    [string]$ImagePath = "data/raw_unlabeled/1002.jpg",
    [int]$Warmup = 5,
    [int]$Repeats = 30,
    [string]$Output = ""
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot
$env:PYTHONPATH = "src"

if (-not (Test-Path $PythonExe)) {
    throw "Python not found: $PythonExe"
}
if (-not (Test-Path $ImagePath)) {
    throw "Image not found: $ImagePath"
}

$ResolvedImagePath = (Resolve-Path $ImagePath).Path
if ([string]::IsNullOrWhiteSpace($Output)) {
    $ImageId = [System.IO.Path]::GetFileNameWithoutExtension($ResolvedImagePath)
    $Output = "runs/demo_${ImageId}_fps/benchmark_fps.json"
}

& $PythonExe scripts/benchmark_single_image_fps.py `
    --config configs/default.yaml `
    --profile configs/profiles/formal_5070_recall.yaml `
    --checkpoint artifacts/checkpoints/apc_feature_adapter.pt `
    --memory-bank artifacts/memory_bank/memory_bank.pt `
    --image $ResolvedImagePath `
    --warmup $Warmup `
    --repeats $Repeats `
    --output $Output `
    --quiet

if ($LASTEXITCODE -ne 0) {
    throw "benchmark failed with exit code $LASTEXITCODE"
}
