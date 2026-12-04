# PowerShell Direct Installer for Simav 3D — GPU Edition (NVIDIA CUDA / WSL2 / Docker)
param(
    [string]$InstallDir = "$env:LOCALAPPDATA\Simav3D_GPU"
)
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Write-Host "Installing Simav 3D (GPU Edition) to $InstallDir ..." -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
foreach ($d in @("shared", "cpu_version", "gpu_version", "gui", "tests")) {
    Copy-Item -Recurse -Force (Join-Path $RepoRoot $d) (Join-Path $InstallDir $d)
}
foreach ($f in @("simav3d.py", "pyproject.toml", "requirements-gpu.txt", "Dockerfile.gpu", "docker-compose.yml", "README.md")) {
    Copy-Item -Force (Join-Path $RepoRoot $f) (Join-Path $InstallDir $f)
}
python -m venv (Join-Path $InstallDir ".venv")
$VenvPy = Join-Path $InstallDir ".venv\Scripts\python.exe"
& $VenvPy -m pip install --upgrade pip
& $VenvPy -m pip install -r (Join-Path $InstallDir "requirements-gpu.txt")
& $VenvPy (Join-Path $InstallDir "simav3d.py") info
Write-Host "NOTE: For CUDA acceleration on Windows 10/11, run 'docker compose up simav3d-gpu' or execute inside WSL2 Ubuntu." -ForegroundColor Yellow
