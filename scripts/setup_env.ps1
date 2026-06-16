$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$envExists = conda env list | Select-String -Pattern "steelad-cu130"
if (-not $envExists) {
  conda env create -f environment.yml
}
conda activate steelad-cu130

python -m pip install --upgrade pip

uv pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 `
  --index-url https://download.pytorch.org/whl/cu130

uv pip install -e ".[dev]"

python -m steelad.cli verify-env
