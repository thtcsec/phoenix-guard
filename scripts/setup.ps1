# Thiết lập môi trường Phoenix Guard trên ổ D (không cài package lên ổ C)
# Chạy: powershell -ExecutionPolicy Bypass -File scripts/setup.ps1

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $ProjectRoot

Write-Host "==> Project: $ProjectRoot"

$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$VenvPip = Join-Path $ProjectRoot ".venv\Scripts\pip.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Host "==> Creating .venv ..."
    python -m venv .venv
}

# Buộc pip cài vào .venv, không dùng user site-packages trên ổ C
$env:PIP_CONFIG_FILE = Join-Path $ProjectRoot "pip.conf"
$env:PIP_USER = "0"

Write-Host "==> Upgrading pip in .venv ..."
& $VenvPython -m pip install --upgrade pip

Write-Host "==> Installing requirements into .venv ..."
& $VenvPython -m pip install -r requirements.txt
& $VenvPython -m pip install -e .

Write-Host ""
Write-Host "Done. Activate with:"
Write-Host "  .\.venv\Scripts\Activate.ps1"
Write-Host ""
Write-Host "Verify Python path (must be on D:):"
& $VenvPython -c "import sys; print(sys.executable)"
