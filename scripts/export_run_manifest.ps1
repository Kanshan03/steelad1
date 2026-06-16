param(
  [Parameter(Mandatory=$true)][string]$RunDir,
  [string]$Output = "",
  [switch]$NoHashes
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$argsList = @("export-run-manifest", "--run-dir", $RunDir)
if ($Output -ne "") {
  $argsList += @("--output", $Output)
}
if ($NoHashes) {
  $argsList += "--no-hashes"
}

python -m steelad.cli @argsList
