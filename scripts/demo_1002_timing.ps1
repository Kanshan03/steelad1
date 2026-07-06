param(
    [string]$PythonExe = "C:\Users\kans\.conda\envs\steelad-cu130\python.exe",
    [string]$ImagePath = "data/raw_unlabeled/1002.jpg",
    [string]$OutDir = "",
    [int]$Warmup = 1,
    [switch]$RunClassifier,
    [switch]$SkipClassifier,
    [switch]$ValidateResults,
    [switch]$OpenResult,
    [switch]$KeepExtraOutputs,
    [switch]$VerboseOutput
)

$Arguments = @(
    "-ExecutionPolicy", "Bypass",
    "-File", (Join-Path $PSScriptRoot "demo_show.ps1"),
    "-PythonExe", $PythonExe,
    "-ImagePath", $ImagePath,
    "-Warmup", "$Warmup"
)
if (-not [string]::IsNullOrWhiteSpace($OutDir)) {
    $Arguments += @("-OutDir", $OutDir)
}
if ($OpenResult) {
    $Arguments += "-OpenResult"
}
if ($KeepExtraOutputs) {
    $Arguments += "-KeepExtraOutputs"
}

powershell @Arguments
if ($LASTEXITCODE -ne 0) {
    throw "demo_show failed with exit code $LASTEXITCODE"
}
