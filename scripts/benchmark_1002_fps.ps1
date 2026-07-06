param(
    [string]$PythonExe = "C:\Users\kans\.conda\envs\steelad-cu130\python.exe",
    [string]$ImagePath = "data/raw_unlabeled/1002.jpg",
    [int]$Warmup = 5,
    [int]$Repeats = 30,
    [string]$Output = ""
)

$Arguments = @(
    "-ExecutionPolicy", "Bypass",
    "-File", (Join-Path $PSScriptRoot "benchmark_fps.ps1"),
    "-PythonExe", $PythonExe,
    "-ImagePath", $ImagePath,
    "-Warmup", "$Warmup",
    "-Repeats", "$Repeats"
)
if (-not [string]::IsNullOrWhiteSpace($Output)) {
    $Arguments += @("-Output", $Output)
}

powershell @Arguments
if ($LASTEXITCODE -ne 0) {
    throw "benchmark_fps failed with exit code $LASTEXITCODE"
}
