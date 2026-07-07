param(
    [string]$PythonExe = "C:\Users\kans\.conda\envs\steelad-cu130\python.exe",
    [string[]]$ImageIds = @(),
    [string[]]$ImagePaths = @(),
    [string]$InputDir = "data/raw_unlabeled",
    [string]$OutDir = "",
    [string]$MemoryBank = "artifacts/memory_bank/memory_bank.pt",
    [int]$Warmup = 1,
    [ValidateSet("", "review", "online")]
    [string]$RuntimeMode = "",
    [ValidateSet("", "pytorch", "tensorrt", "compare")]
    [string]$FeatureBackend = "",
    [string]$Trt512Engine = "artifacts/trt/steelad_embed_512_fp16.engine",
    [string]$Trt768Engine = "artifacts/trt/steelad_embed_768_fp16.engine",
    [ValidateSet("", "full_dual_scale", "only_512", "only_768", "refine_512_768", "gray_prefilter_dual")]
    [string]$TileStrategy = "",
    [int]$Tile512Stride = 0,
    [int]$Tile768Stride = 0,
    [ValidateSet("", "cdist", "normalized_gemm", "fp16_gemm_stream_top1")]
    [string]$KnnBackend = "",
    [int]$KnnQueryBlock = 0,
    [int]$KnnMemoryBlock = 0,
    [ValidateSet("", "cpu_scipy", "gpu_fused")]
    [string]$MapRebuildBackend = "",
    [ValidateSet("", "cv2", "torch")]
    [string]$AuxMapBackend = "",
    [switch]$NoAuxMapFallback,
    [ValidateSet("", "cv2", "torch")]
    [string]$DarkBlobBackend = "",
    [switch]$NoDarkBlobBackendFallback,
    [switch]$EnableDarkBlobTrigger,
    [int]$DarkBlobTriggerDownsampleMaxSide = 0,
    [switch]$NoTrtFallback,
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
if (-not (Test-Path $InputDir)) {
    throw "Input dir not found: $InputDir"
}
if (-not (Test-Path $MemoryBank)) {
    throw "Memory bank not found: $MemoryBank"
}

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

$ImageIds = Expand-ImageIdList $ImageIds

if ($ImageIds.Count -eq 0 -and $ImagePaths.Count -eq 0) {
    throw "No images specified. Use -ImageIds 1016,1040 or -ImagePaths path1,path2."
}

if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $FirstName = if ($ImageIds.Count -gt 0) { $ImageIds[0] } else { [System.IO.Path]::GetFileNameWithoutExtension($ImagePaths[0]) }
    $Count = $ImageIds.Count + $ImagePaths.Count
    $OutDir = "runs/show_batch_${FirstName}_${Count}imgs_$Stamp"
}

$Arguments = @(
    "scripts/demo_batch_images.py",
    "--config", "configs/default.yaml",
    "--profile", "configs/profiles/formal_5070_recall.yaml",
    "--checkpoint", "artifacts/checkpoints/apc_feature_adapter.pt",
    "--memory-bank", (Resolve-Path $MemoryBank).Path,
    "--classifier-config", "configs/classifier.yaml",
    "--input-dir", $InputDir,
    "--out-dir", $OutDir,
    "--warmup", "$Warmup",
    "--hide-timing",
    "--show-key-timing"
)

foreach ($ImageId in $ImageIds) {
    $Arguments += @("--image-id", $ImageId)
}
foreach ($ImagePath in $ImagePaths) {
    $Arguments += @("--image", $ImagePath)
}
if ($KeepExtraOutputs) {
    $Arguments += "--keep-extra-outputs"
}
if (-not [string]::IsNullOrWhiteSpace($RuntimeMode)) {
    $Arguments += @("--runtime-mode", $RuntimeMode)
}
if (-not [string]::IsNullOrWhiteSpace($FeatureBackend)) {
    $Arguments += @("--feature-backend", $FeatureBackend)
}
if ($FeatureBackend -in @("tensorrt", "compare")) {
    $Arguments += @(
        "--trt-512-engine", $Trt512Engine,
        "--trt-768-engine", $Trt768Engine
    )
}
if (-not [string]::IsNullOrWhiteSpace($TileStrategy)) {
    $Arguments += @("--tile-strategy", $TileStrategy)
}
if ($Tile512Stride -gt 0) {
    $Arguments += @("--tile-512-stride", "$Tile512Stride")
}
if ($Tile768Stride -gt 0) {
    $Arguments += @("--tile-768-stride", "$Tile768Stride")
}
if (-not [string]::IsNullOrWhiteSpace($KnnBackend)) {
    $Arguments += @("--knn-backend", $KnnBackend)
}
if ($KnnQueryBlock -gt 0) {
    $Arguments += @("--knn-query-block", "$KnnQueryBlock")
}
if ($KnnMemoryBlock -gt 0) {
    $Arguments += @("--knn-memory-block", "$KnnMemoryBlock")
}
if (-not [string]::IsNullOrWhiteSpace($MapRebuildBackend)) {
    $Arguments += @("--map-rebuild-backend", $MapRebuildBackend)
}
if (-not [string]::IsNullOrWhiteSpace($AuxMapBackend)) {
    $Arguments += @("--aux-map-backend", $AuxMapBackend)
}
if ($NoAuxMapFallback) {
    $Arguments += "--no-aux-map-fallback"
}
if (-not [string]::IsNullOrWhiteSpace($DarkBlobBackend)) {
    $Arguments += @("--dark-blob-backend", $DarkBlobBackend)
}
if ($NoDarkBlobBackendFallback) {
    $Arguments += "--no-dark-blob-backend-fallback"
}
if ($EnableDarkBlobTrigger) {
    $Arguments += "--enable-dark-blob-trigger"
}
if ($DarkBlobTriggerDownsampleMaxSide -gt 0) {
    $Arguments += @("--dark-blob-trigger-downsample-max-side", "$DarkBlobTriggerDownsampleMaxSide")
}
if ($NoTrtFallback) {
    $Arguments += "--no-trt-fallback"
}

& $PythonExe @Arguments
if ($LASTEXITCODE -ne 0) {
    throw "batch demo failed with exit code $LASTEXITCODE"
}

$SummaryPath = Join-Path $OutDir "batch_summary.json"
if ($OpenResult -and (Test-Path $SummaryPath)) {
    $OverlayDir = Join-Path $OutDir "boxed_overlays"
    if (Test-Path $OverlayDir) {
        Invoke-Item $OverlayDir
    }
}
