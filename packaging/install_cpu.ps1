# PowerShell Direct Installer for SIMAV_AXISIMETRICO — CPU Edition (ASUS Zenbook DUO UX8407 / Windows x64)
param(
    [string]$InstallDir = "$env:LOCALAPPDATA\SIMAV_AXISIMETRICO_CPU"
)
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Write-Host "Installing SIMAV_AXISIMETRICO (CPU) to $InstallDir ..." -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
foreach ($d in @("shared", "cpu_version", "gpu_version", "gui", "tests")) {
    Copy-Item -Recurse -Force (Join-Path $RepoRoot $d) (Join-Path $InstallDir $d)
}
foreach ($f in @("simav_axisimetrico.py", "pyproject.toml", "requirements-cpu.txt", "requirements-cpu.lock", "README.md")) {
    if (Test-Path (Join-Path $RepoRoot $f)) {
        Copy-Item -Force (Join-Path $RepoRoot $f) (Join-Path $InstallDir $f)
    }
}
python -m venv (Join-Path $InstallDir ".venv")
$VenvPy = Join-Path $InstallDir ".venv\Scripts\python.exe"
& $VenvPy -m pip install --upgrade pip
& $VenvPy -m pip install -r (Join-Path $InstallDir "requirements-cpu.txt")
& $VenvPy (Join-Path $InstallDir "simav_axisimetrico.py") info
Write-Host "Done! Launch GUI with: & '$VenvPy' '$InstallDir\simav_axisimetrico.py' gui" -ForegroundColor Green
