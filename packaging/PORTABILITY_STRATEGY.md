# Simav 3D — Portability & Multi-Machine Deployment Strategy

This document evaluates deployment strategies for exporting **Simav 3D** (ICF-UNAM 2D Axisymmetric Time-Resolved Pulsed Townsend Simulation Suite) to collaborator laptops, laboratory workstations, and GPU compute servers.

## Strategy Evaluation Matrix

| Strategy | Reproducibility | File Size | GPU / CUDA Support | Ease for Non-Programmers | Best Use Case |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Native Windows Setup Installers (`.exe`)** *(Recommended for Lab PCs & Laptops)* | High (pinned wheels + isolated `.venv`) | **~15–20 MB** each | Detects NVIDIA GPU + provisions native / WSL2 / Docker CUDA | **Highest** (double-click wizard + Desktop/Start Menu shortcuts) | Windows 10/11 desktops & laptops (e.g., ASUS Zenbook DUO UX8407, lab PCs at ICF-UNAM) |
| **2. Docker / OCI Containers (`Dockerfile.cpu`, `Dockerfile.gpu`)** *(Recommended for GPU Servers & Linux HPC)* | **Highest** (bit-identical OS + CUDA + cuDNN + Python) | ~1.8 GB (CPU) / ~5.5 GB (GPU) | **Best** (`tensorflow:2.18.0-gpu` + NVIDIA Container Toolkit, zero driver/cuDNN conflicts) | Moderate (requires Docker Desktop / Apptainer) | Linux GPU servers (RTX / A100 / H100), Windows + WSL2 Docker Desktop, HPC clusters |
| **3. Conda / Mamba / `venv` + `pyproject.toml`** | High | < 2 MB (source) | Native on Linux (`tensorflow[and-cuda]`) | Developer-friendly | Research collaborators editing physics/swarm tables directly |
| **4. Monolithic Offline PyInstaller App Bundle** | High | 800 MB (CPU) / >2.5 GB (GPU — breaks Windows PE 2 GB limit!) | Poor (CUDA/cuDNN DLLs cannot port cleanly across driver versions) | High (unzip & run), but fragile antivirus false positives | Strictly air-gapped CPU-only machines |

## Recommended Hybrid Deployment Architecture (Implemented Here)

1. **Windows Setup Installers (`dist/Simav3D_CPU_Installer.exe` & `dist/Simav3D_GPU_Installer.exe`)**:
   - Compiled with PyInstaller as compact, standalone Windows GUI Setup Wizards (supporting both interactive GUI and `--silent` lab IT deployment).
   - Embed the complete Simav 3D source archive (`simav3d_payload.zip`), detect local CPU/RAM/GPU hardware, create an isolated `.venv` with exact locked dependencies, create Desktop & Start Menu shortcuts (`Simav 3D (CPU)` / `Simav 3D (GPU)`), create CLI (`simav3d.bat`) and uninstaller (`uninstall.bat`) scripts, and run a built-in post-install physics self-test.
   - **Critical TensorFlow + Windows CUDA Engineering Note:** TensorFlow ≥ 2.11 officially provides CUDA GPU acceleration via **Linux / WSL2 / Docker** (native Windows TensorFlow runs CPU-only). Therefore, `Simav3D_GPU_Installer.exe` detects `nvidia-smi`, installs the full local GUI/CLI environment immediately, **and** automatically generates one-click `setup_wsl2_cuda.sh` and `launch_gpu_docker.bat` launchers so Windows NVIDIA workstations get full CUDA XLA acceleration with zero manual CUDA/cuDNN configuration.
2. **Docker Containers (`Dockerfile.cpu`, `Dockerfile.gpu`, `docker-compose.yml`)**:
   - One-command reproducible launch on Linux/macOS/Windows-WSL2:
     - CPU: `docker compose up simav3d-cpu` → open `http://localhost:8501`
     - GPU: `docker compose up simav3d-gpu` → open `http://localhost:8502`
3. **Standard Python / Conda Environments (`pyproject.toml`, `requirements-*.txt`, `environment-*.yml`)**:
   - Supports `pip install -e .`, `uv sync`, and `conda env create -f environment-cpu.yml` / `environment-gpu.yml`.
