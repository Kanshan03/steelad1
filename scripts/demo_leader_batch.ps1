param(
    [string]$PythonExe = "C:\Users\kans\.conda\envs\steelad-cu130\python.exe",
    [string]$MemoryBank = "artifacts/memory_bank/memory_bank.pt",
    [ValidateSet("", "review", "online")]
    [string]$RuntimeMode = "",
    [switch]$NoOpenResult,
    [switch]$KeepExtraOutputs
)

$ErrorActionPreference = "Stop"

$Arguments = @(
    "-ExecutionPolicy", "Bypass",
    "-File", (Join-Path $PSScriptRoot "demo_batch.ps1"),
    "-PythonExe", $PythonExe,
    "-MemoryBank", $MemoryBank,
    "-ImageIds", "1016,1040,1042,1090,1139,1188,1209"
)

if (-not $NoOpenResult) {
    $Arguments += "-OpenResult"
}
if ($KeepExtraOutputs) {
    $Arguments += "-KeepExtraOutputs"
}
if (-not [string]::IsNullOrWhiteSpace($RuntimeMode)) {
    $Arguments += @("-RuntimeMode", $RuntimeMode)
}

powershell @Arguments
if ($LASTEXITCODE -ne 0) {
    throw "leader batch demo failed with exit code $LASTEXITCODE"
}
