param(
    [string]$PythonExe = "C:\Users\kans\.conda\envs\steelad-trt\python.exe",
    [string]$ImagePath = "data/raw_unlabeled/1002.jpg",
    [string]$MemoryBank = "artifacts/memory_bank/memory_bank.pt",
    [string]$Checkpoint = "artifacts/checkpoints/apc_feature_adapter.pt",
    [string]$Profile = "configs/profiles/fast_5070_candidate_risk_interval.yaml",
    [string]$Trt512Engine = "artifacts/trt/steelad_embed_512_fp16.engine",
    [string]$Trt768Engine = "artifacts/trt/steelad_embed_768_fp16.engine",
    [int]$Warmup = 5,
    [int]$Repeats = 30,
    [int]$StageProfileRepeats = 5,
    [string]$Output = "runs/p4e_risk_interval_postprocess/benchmark_fps.json",
    [switch]$AllowTrtFallback
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot
$env:PYTHONPATH = "src"

function Write-FailFastBenchmarkMetadata {
    param([string]$Reason)

    $OutputPath = [System.IO.Path]::GetFullPath($Output)
    $OutputDir = Split-Path -Parent $OutputPath
    $FailFastPath = Join-Path $OutputDir "$([System.IO.Path]::GetFileNameWithoutExtension($OutputPath)).failfast.json"
    New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

    $Payload = [ordered]@{
        stage = "benchmark_fast_candidate_fail_fast"
        reason = $Reason
        profile = $Profile
        image = $ImagePath
        feature_backend_requested = "tensorrt"
        feature_backend_actual = "not_run"
        knn_backend_requested = "fp16_gemm_stream_top1"
        knn_backend_actual = "not_run"
        map_rebuild_backend_requested = "gpu_fused"
        map_rebuild_backend_actual = "not_run"
        aux_map_backend_requested = "torch"
        aux_map_backend_actual = "not_run"
        dark_blob_backend_requested = "torch"
        dark_blob_backend_actual = "not_run"
        fallback_count = 0
        fallback_reasons = @($Reason)
        degraded_fast_path = $true
        profile_invalid_for_speed = $true
        fail_fast = $true
    }
    $Payload | ConvertTo-Json -Depth 8 | Set-Content -Encoding UTF8 $FailFastPath
}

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
        $Reason = "TensorRT 512 engine not found: $Trt512Engine"
        Write-FailFastBenchmarkMetadata -Reason $Reason
        throw $Reason
    }
    if (-not (Test-Path $Trt768Engine)) {
        $Reason = "TensorRT 768 engine not found: $Trt768Engine"
        Write-FailFastBenchmarkMetadata -Reason $Reason
        throw $Reason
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
