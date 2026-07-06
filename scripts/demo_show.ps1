param(
    [string]$PythonExe = "C:\Users\kans\.conda\envs\steelad-cu130\python.exe",
    [string]$ImagePath = "data/raw_unlabeled/1002.jpg",
    [string]$OutDir = "",
    [int]$Warmup = 1,
    [switch]$OpenResult,
    [switch]$KeepExtraOutputs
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
$ImageId = [System.IO.Path]::GetFileNameWithoutExtension($ResolvedImagePath)
if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $OutDir = "runs/show_${ImageId}_$Stamp"
}

$Arguments = @(
    "scripts/demo_single_image.py",
    "--config", "configs/default.yaml",
    "--profile", "configs/profiles/formal_5070_recall.yaml",
    "--checkpoint", "artifacts/checkpoints/apc_feature_adapter.pt",
    "--memory-bank", "artifacts/memory_bank/memory_bank.pt",
    "--classifier-config", "configs/classifier.yaml",
    "--image", $ResolvedImagePath,
    "--out-dir", $OutDir,
    "--warmup", "$Warmup",
    "--run-classifier",
    "--hide-timing",
    "--show-key-timing"
)

if ($KeepExtraOutputs) {
    $Arguments += "--keep-extra-outputs"
}

& $PythonExe @Arguments
if ($LASTEXITCODE -ne 0) {
    throw "demo failed with exit code $LASTEXITCODE"
}

$SummaryPath = Join-Path $OutDir "timing_summary.json"
if ($OpenResult -and (Test-Path $SummaryPath)) {
    $Summary = Get-Content -Raw $SummaryPath | ConvertFrom-Json
    $Overlay = $Summary.outputs.boxed_overlay
    if ($Overlay -and (Test-Path $Overlay)) {
        Invoke-Item $Overlay
    }
}
