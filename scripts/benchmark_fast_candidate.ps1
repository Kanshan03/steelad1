param(
    [string]$PythonExe = "C:\Users\kans\.conda\envs\steelad-trt\python.exe",
    [string]$ImagePath = "data/raw_unlabeled/1002.jpg",
    [string]$MemoryBank = "artifacts/memory_bank/memory_bank.pt",
    [string]$Checkpoint = "artifacts/checkpoints/apc_feature_adapter.pt",
    [string]$Profile = "configs/profiles/fast_5070_candidate.yaml",
    [string]$Trt512Engine = "artifacts/trt/steelad_embed_512_fp16.engine",
    [string]$Trt768Engine = "artifacts/trt/steelad_embed_768_fp16.engine",
    [int]$Warmup = 5,
    [int]$Repeats = 30,
    [int]$StageProfileRepeats = 5,
    [string]$Output = "runs/fast_5070_candidate/benchmark_fps.json",
    [switch]$AllowTrtFallback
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
if (-not (Test-Path $MemoryBank)) {
    throw "Memory bank not found: $MemoryBank"
}
if (-not (Test-Path $Checkpoint)) {
    throw "Checkpoint not found: $Checkpoint"
}
if (-not (Test-Path $Profile)) {
    throw "Profile not found: $Profile"
}
if (-not $AllowTrtFallback) {
    if (-not (Test-Path $Trt512Engine)) {
        throw "TensorRT 512 engine not found: $Trt512Engine"
    }
    if (-not (Test-Path $Trt768Engine)) {
        throw "TensorRT 768 engine not found: $Trt768Engine"
    }
}

$Arguments = @(
    "scripts/benchmark_single_image_fps.py",
    "--config", "configs/default.yaml",
    "--profile", $Profile,
    "--checkpoint", (Resolve-Path $Checkpoint).Path,
    "--memory-bank", (Resolve-Path $MemoryBank).Path,
    "--image", (Resolve-Path $ImagePath).Path,
    "--warmup", "$Warmup",
    "--repeats", "$Repeats",
    "--profile-stages",
    "--stage-profile-repeats", "$StageProfileRepeats",
    "--trt-512-engine", $Trt512Engine,
    "--trt-768-engine", $Trt768Engine,
    "--output", $Output,
    "--quiet"
)

if (-not $AllowTrtFallback) {
    $Arguments += "--no-trt-fallback"
}

& $PythonExe @Arguments
if ($LASTEXITCODE -ne 0) {
    throw "fast candidate benchmark failed with exit code $LASTEXITCODE"
}
