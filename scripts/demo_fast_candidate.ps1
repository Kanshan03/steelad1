param(
    [string]$PythonExe = "C:\Users\kans\.conda\envs\steelad-trt\python.exe",
    [string[]]$ImageIds = @("1016", "1040", "1042", "1090", "1139", "1188", "1209"),
    [string[]]$ImagePaths = @(),
    [string]$InputDir = "data/raw_unlabeled",
    [string]$OutDir = "",
    [string]$Profile = "configs/profiles/fast_5070_candidate_risk_interval.yaml",
    [string]$MemoryBank = "artifacts/memory_bank/memory_bank.pt",
    [string]$Checkpoint = "artifacts/checkpoints/apc_feature_adapter.pt",
    [string]$ClassifierConfig = "configs/classifier.yaml",
    [string]$Trt512Engine = "artifacts/trt/steelad_embed_512_fp16.engine",
    [string]$Trt768Engine = "artifacts/trt/steelad_embed_768_fp16.engine",
    [int]$Warmup = 1,
    [switch]$ReviewMode,
    [switch]$NoTrtFallback,
    [switch]$OpenResult
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot
$env:PYTHONPATH = "src"

function Expand-ImageIdList {
    param([string[]]$Values)
    $Expanded = @()
    foreach ($Value in $Values) {
        foreach ($Part in ($Value -split '[,\s]+')) {
            if (-not [string]::IsNullOrWhiteSpace($Part)) {
                $Expanded += $Part.Trim()
            }
        }
    }
    return $Expanded
}

function Update-FastProfileMetadata {
    param(
        [string]$RunDir,
        [string]$ProfilePath,
        [bool]$Review,
        [bool]$FallbackAllowed,
        [bool]$EngineMissing
    )

    $SummaryPath = Join-Path $RunDir "batch_summary.json"
    if (-not (Test-Path $SummaryPath)) {
        return
    }

    $Summary = Get-Content -Raw $SummaryPath | ConvertFrom-Json
    if ($null -ne $Summary.fallback_count) {
        $FallbackCount = [int]$Summary.fallback_count
        $FallbackReasons = @($Summary.fallback_reasons)
        $Degraded = $EngineMissing -or [bool]$Summary.degraded_fast_path
    } else {
        $KnnFallbackCount = 0
        $MapFallbackCount = 0
        $AuxFallbackCount = 0
        foreach ($Item in @($Summary.per_image)) {
            $Stats = $Item.tile_stats
            if ($null -ne $Stats) {
                $KnnFallbackCount = [Math]::Max($KnnFallbackCount, [int]$Stats.knn_fallback_count)
                $MapFallbackCount = [Math]::Max($MapFallbackCount, [int]$Stats.map_rebuild_fallback_count)
                $AuxFallbackCount = [Math]::Max($AuxFallbackCount, [int]$Stats.aux_map_fallback_count)
            }
        }
        $FallbackCount = $KnnFallbackCount + $MapFallbackCount + $AuxFallbackCount
        $FallbackReasons = @()
        $Degraded = $EngineMissing -or ($FallbackCount -gt 0)
    }
    $FastProfile = [ordered]@{
        profile = $ProfilePath
        review_mode = $Review
        trt_fallback_allowed = $FallbackAllowed
        trt_engine_missing = $EngineMissing
        feature_backend_requested = $Summary.feature_backend_requested
        feature_backend_actual = $Summary.feature_backend_actual
        knn_backend_requested = $Summary.knn_backend_requested
        knn_backend_actual = $Summary.knn_backend_actual
        map_rebuild_backend_requested = $Summary.map_rebuild_backend_requested
        map_rebuild_backend_actual = $Summary.map_rebuild_backend_actual
        aux_map_backend_requested = $Summary.aux_map_backend_requested
        aux_map_backend_actual = $Summary.aux_map_backend_actual
        dark_blob_backend_requested = $Summary.dark_blob_backend_requested
        dark_blob_backend_actual = $Summary.dark_blob_backend_actual
        fallback_count = $FallbackCount
        fallback_reasons = $FallbackReasons
        degraded_fast_path = $Degraded
        profile_invalid_for_speed = $false
    }

    $Summary | Add-Member -NotePropertyName "fast_profile" -NotePropertyValue $FastProfile -Force
    $Summary | ConvertTo-Json -Depth 32 | Set-Content -Encoding UTF8 $SummaryPath

    $MetadataPath = Join-Path $RunDir "run_metadata.json"
    if (Test-Path $MetadataPath) {
        $Metadata = Get-Content -Raw $MetadataPath | ConvertFrom-Json
        $Metadata | Add-Member -NotePropertyName "fast_profile" -NotePropertyValue $FastProfile -Force
        $Metadata | ConvertTo-Json -Depth 32 | Set-Content -Encoding UTF8 $MetadataPath
    }
}

$ImageIds = Expand-ImageIdList $ImageIds
if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $ModeName = if ($ReviewMode) { "review" } else { "candidate" }
    $OutDir = "runs/p4e_risk_interval_postprocess/${ModeName}_fixed7_$Stamp"
}

if (-not (Test-Path $PythonExe)) {
    throw "Python not found: $PythonExe"
}
if (-not (Test-Path $InputDir)) {
    throw "Input dir not found: $InputDir"
}
if (-not (Test-Path $MemoryBank)) {
    throw "Memory bank not found: $MemoryBank"
}
if (-not (Test-Path $Checkpoint)) {
    throw "Checkpoint not found: $Checkpoint"
}
if (-not (Test-Path $ClassifierConfig)) {
    throw "Classifier config not found: $ClassifierConfig"
}
if (-not (Test-Path $Profile)) {
    throw "Profile not found: $Profile"
}
if ($NoTrtFallback) {
    if (-not (Test-Path $Trt512Engine)) {
        throw "TensorRT 512 engine not found: $Trt512Engine"
    }
    if (-not (Test-Path $Trt768Engine)) {
        throw "TensorRT 768 engine not found: $Trt768Engine"
    }
}

$EngineMissing = (-not (Test-Path $Trt512Engine)) -or (-not (Test-Path $Trt768Engine))
$FallbackAllowed = -not $NoTrtFallback

$Arguments = @(
    "scripts/demo_batch_images.py",
    "--config", "configs/default.yaml",
    "--profile", $Profile,
    "--checkpoint", (Resolve-Path $Checkpoint).Path,
    "--memory-bank", (Resolve-Path $MemoryBank).Path,
    "--classifier-config", (Resolve-Path $ClassifierConfig).Path,
    "--input-dir", $InputDir,
    "--out-dir", $OutDir,
    "--warmup", "$Warmup",
    "--hide-timing",
    "--show-key-timing",
    "--trt-512-engine", $Trt512Engine,
    "--trt-768-engine", $Trt768Engine
)

foreach ($ImageId in $ImageIds) {
    $Arguments += @("--image-id", $ImageId)
}
foreach ($ImagePath in $ImagePaths) {
    $Arguments += @("--image", $ImagePath)
}
if ($ReviewMode) {
    $Arguments += "--keep-extra-outputs"
    $Arguments += @("--runtime-mode", "review")
}
if ($NoTrtFallback) {
    $Arguments += "--no-trt-fallback"
}

& $PythonExe @Arguments
if ($LASTEXITCODE -ne 0) {
    throw "fast candidate demo failed with exit code $LASTEXITCODE"
}

Update-FastProfileMetadata `
    -RunDir $OutDir `
    -ProfilePath $Profile `
    -Review ([bool]$ReviewMode) `
    -FallbackAllowed $FallbackAllowed `
    -EngineMissing $EngineMissing

$SummaryPath = Join-Path $OutDir "batch_summary.json"
if ($OpenResult -and (Test-Path $SummaryPath)) {
    $OverlayDir = Join-Path $OutDir "boxed_overlays"
    if (Test-Path $OverlayDir) {
        Invoke-Item $OverlayDir
    }
}
