# PowerShell Direct Installer for Simav 3D — CPU Edition (ASUS Zenbook DUO UX8407 / Windows x64)
param(
    [string]$InstallDir = "$env:LOCALAPPDATA\Simav3D_CPU"
)
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Write-Host "Installing Simav 3D (CPU Edition) to $InstallDir ..." -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
foreach ($d in @("shared", "cpu_version", "gpu_version", "gui", "tests")) {
    Copy-Item -Recurse -Force (Join-Path $RepoRoot $d) (Join-Path $InstallDir $d)
}
foreach ($f in @("simav3d.py", "pyproject.toml", "requirements-cpu.txt", "README.md")) {
    Copy-Item -Force (Join-Path $RepoRoot $f) (Join-Path $InstallDir $f)
}
python -m venv (Join-Path $InstallDir ".venv")
$VenvPy = Join-Path $InstallDir ".venv\Scripts\python.exe"
& $VenvPy -m pip install --upgrade pip
& $VenvPy -m pip install -r (Join-Path $InstallDir "requirements-cpu.txt")
& $VenvPy (Join-Path $InstallDir "simav3d.py") info
Write-Host "Done! Launch GUI with: & '$VenvPy' '$InstallDir\simav3d.py' gui" -ForegroundColor Green
