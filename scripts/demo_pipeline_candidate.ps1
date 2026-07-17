param(
    [string]$PythonExe = "C:\Users\kans\.conda\envs\steelad-trt\python.exe",
    [string[]]$ImageIds = @(),
    [string[]]$ImagePaths = @(),
    [string]$InputDir = "data/raw_unlabeled",
    [string]$OutDir = "",
    [string]$Profile = "configs/profiles/p6d_5070_candidate_stream.yaml",
    [string]$MemoryBank = "artifacts/memory_bank/memory_bank.pt",
    [string]$Checkpoint = "artifacts/checkpoints/apc_feature_adapter.pt",
    [string]$ClassifierConfig = "configs/classifier.yaml",
    [int]$Warmup = 1,
    [switch]$NoTrtFallback,
    [switch]$Classify,
    [switch]$OpenResult
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot
$env:PYTHONPATH = "src"

function Expand-ValueList {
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

$ImageIds = Expand-ValueList $ImageIds
$ImagePaths = Expand-ValueList $ImagePaths

if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $OutDir = "runs/p6d_candidate_pipeline/demo_$Stamp"
}

foreach ($RequiredFile in @($PythonExe, $Profile, $MemoryBank, $Checkpoint)) {
    if (-not (Test-Path $RequiredFile -PathType Leaf)) {
        throw "Required file not found: $RequiredFile"
    }
}
if ($Classify -and -not (Test-Path $ClassifierConfig -PathType Leaf)) {
    throw "Classifier config not found: $ClassifierConfig"
}
if ($ImagePaths.Count -eq 0 -and -not (Test-Path $InputDir -PathType Container)) {
    throw "Input dir not found: $InputDir"
}

$Arguments = @(
    "scripts/demo_candidate_stream.py",
    "--config", "configs/default.yaml",
    "--profile", $Profile,
    "--checkpoint", (Resolve-Path $Checkpoint).Path,
    "--memory-bank", (Resolve-Path $MemoryBank).Path,
    "--classifier-config", $ClassifierConfig,
    "--input-dir", $InputDir,
    "--out-dir", $OutDir,
    "--warmup", "$Warmup"
)
foreach ($ImageId in $ImageIds) {
    $Arguments += @("--image-id", $ImageId)
}
foreach ($ImagePath in $ImagePaths) {
    $Arguments += @("--image", $ImagePath)
}
if ($NoTrtFallback) {
    $Arguments += "--no-trt-fallback"
}
if ($Classify) {
    $Arguments += "--classify"
}

& $PythonExe @Arguments
if ($LASTEXITCODE -ne 0) {
    throw "P6-D candidate pipeline failed with exit code $LASTEXITCODE"
}

$SummaryPath = Join-Path $OutDir "batch_summary.json"
if (-not (Test-Path $SummaryPath -PathType Leaf)) {
    throw "P6-D batch summary not found: $SummaryPath"
}
$Summary = Get-Content -Raw $SummaryPath | ConvertFrom-Json
Write-Output (
    "[P6-D] summary images={0}, proposals={1}, fallback_count={2}, classified={3}" -f `
        $Summary.image_count, `
        $Summary.proposal_count, `
        $Summary.fallback.fallback_count, `
        $Summary.classification_enabled
)

if ($OpenResult) {
    Invoke-Item (Resolve-Path $OutDir).Path
}
