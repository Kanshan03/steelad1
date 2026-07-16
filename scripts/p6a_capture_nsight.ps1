param(
    [string]$PythonExe = "C:\Users\kans\.conda\envs\steelad-trt\python.exe",
    [int]$Images = 20,
    [string]$OutDir = "runs/p6a_unified_candidate_profile/nsight"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot
$env:PYTHONPATH = "src"

$ResolvedOutDir = [System.IO.Path]::GetFullPath($OutDir)
New-Item -ItemType Directory -Force -Path $ResolvedOutDir | Out-Null
$PreflightPath = Join-Path $ResolvedOutDir "preflight.json"
$Nsys = Get-Command nsys -ErrorAction SilentlyContinue
if (-not $Nsys) {
    [ordered]@{
        available = $false
        timeline_captured = $false
        reason = "nsys executable was not found on PATH"
    } | ConvertTo-Json | Set-Content -Encoding UTF8 $PreflightPath
    Write-Output "nsys unavailable; preflight recorded at $PreflightPath"
    exit 0
}

$ReportBase = Join-Path $ResolvedOutDir "p6a_candidate_timeline"
& $Nsys.Source profile `
    --trace=cuda,nvtx,osrt `
    --sample=none `
    --force-overwrite=true `
    --output=$ReportBase `
    $PythonExe scripts/p6a_nsight_workload.py --images $Images
if ($LASTEXITCODE -ne 0) {
    throw "nsys profile failed with exit code $LASTEXITCODE"
}

[ordered]@{
    available = $true
    executable = $Nsys.Source
    timeline_captured = $true
    images = $Images
    report_base = $ReportBase
} | ConvertTo-Json | Set-Content -Encoding UTF8 $PreflightPath
