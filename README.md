# SIMAV_AXISIMETRICO — 2D Axisymmetric Time-Resolved Pulsed Townsend (TRT) Simulation Suite

*Versión en español: [README_ES.md](README_ES.md)*

Developed for the **Instituto de Ciencias Físicas, Universidad Nacional Autónoma de México (ICF-UNAM)**, generalizing the 1D formulation of **J. de Urquijo, A. M. Juárez, J. C. Rodríguez-Luna, and J. S. Ramos-Salas, *IEEE Trans. Plasma Sci.*, Vol. 35, No. 5, pp. 1204–1209 (2007)** to a realistic 2D axisymmetric `(r, z)` parallel-plate experimental chamber (`d = 3.0 cm` default gap, Al/Al₂O₃ cathode, 355 nm frequency-tripled Nd:YAG UV laser).

## Key Capabilities

1. **2D Axisymmetric 4-Species Coupled Continuity Model (`shared/`, `cpu_version/`, `gpu_version/`)**
   - Coupled electrons (`e`), unstable negative ions (`nu`), stable negative ions (`ns`), and positive ions (`p`) in cylindrical coordinates `(r, z, t)` with azimuthal symmetry (`∂/∂θ = 0`).
   - Full anisotropic diffusion tensor $\mathbf{D}_k = D_{T,k}\mathbf{I} + (D_{L,k} - D_{T,k})(\mathbf{E}\otimes\mathbf{E})/|\mathbf{E}|^2$.
   - Toggleable **2007 Diffusive-Flux-Coupled Reactions** (Eqs. 1–4 of de Urquijo et al. 2007) vs **Standard Drift-Reaction** source terms.
   - 355 nm Nd:YAG Gaussian radial profile $S_r(r) = \frac{8}{\pi D^2} e^{-8 r^2 / D^2}$ with exact cell-integrated normalization guaranteeing strict $N_0$ invariance vs `1/e²` diameter $D$.
   - Dirac-delta and Eq. (7) UV laser temporal profile $S_t(t) = \frac{4}{\sqrt{\pi} T_0}(t/T_0)^2 e^{-(t/T_0)^2}$ (`FWHM = 1.154942 T_0`, default `5.0 ns`).
   - Initial photoelectron kinetic energy $\varepsilon_0$ (default `0.30 eV` for Al/Al₂O₃ at 355 nm), mutually exclusive cathode back-diffusion models (`"ideal"`, `"thomson_loeb"`, or kinetic `"robin"` sink), surface reflection $R_c$, and secondary emission $\gamma_i$.
   - Exact **Sato / Shockley–Ramo** induced current from finite-volume cell-face fluxes decomposed into `I_e`, `I_p`, `I_nu`, `I_ns`, plus **RC external measuring circuit** (`R_load = 50 Ω`, `C_stray = 15 pF`, `C_chamber = ε_0 π R_elec² / d`) outputting oscilloscope `I_meas(t)` and `V_meas(t)`.
   - Toggleable **2D Cylindrical Poisson Space-Charge Solver** using exact `O(Nr Nz log Nz)` 1D DST along uniform `z` + batched tridiagonal Thomas solver along stretched `r`, supporting both *Fixed-Swarm-Coefficient* and *Field-Dependent Cubic-Spline Swarm Table* modes.

2. **Modern `float64` Numerics**
   - Laser-aware two-zone stretched radial finite-volume grid (fine quasi-uniform core across `0 ≤ r ≤ 1.2 D`, smooth `sinh(β ξ)` stretching to `R_max`).
   - 2nd-order TVD MUSCL-Koren / MUSCL-van Leer + Scharfetter–Gummel exponential fitting (`sg_muscl` hybrid default), strictly positivity-preserving with near-zero numerical diffusion even as $D_L \to 0$ (resolving the Fig. 4 cutoff tail in de Urquijo 2007).
   - Adaptive CFL (`≤ 0.45`) **SSPRK2 / SSPRK3** with multi-rate ion sub-cycling and automatic post-electron ionic acceleration.

3. **Hardware-Aware Dual Architecture**
   - `cpu_version/`: Tuned for **ASUS Zenbook DUO UX8407** (Intel Core Ultra 9 386H, 16 threads, 32 GB RAM) with `@njit(parallel=True)` Numba and `@tf.function(jit_compile=True)` TensorFlow XLA `float64` backends + Green/Amber/Red mesh guardrails (`≤ 512×1024`, `≤ 1024×2048`, `> 1024×2048`).
   - `gpu_version/`: Vectorized TensorFlow XLA / NVIDIA CUDA `float64` kernels for `2048×4096+` grids, GPU FFT-DST + `tf.linalg.tridiagonal_solve` Poisson solver, and simultaneous multi-parameter `batch_size` GPU sweep engine (`gpu_version/batch_sweep.py`).

4. **Interactive GUI (`/gui`)**
   - Built with **Streamlit + Plotly** featuring Hardware & Mesh (with live stretched-grid & `1/e²` spot preview), 355 nm Laser & Al₂O₃ Cathode, Gas/Swarm/Circuit, and Space-Charge Poisson panels, 2D mirrored heatmaps, analytical overlays, and CSV/JSON/NPZ export.

## Quick Start

### Option A — Windows Setup Installers (Recommended for Lab PCs & Laptops)
Run the standalone setup wizard built with `python packaging/build_installers.py` into `dist/`:
- **CPU Edition (Zenbook UX8407 / standard Windows PCs):** `dist\SIMAV_AXISIMETRICO_CPU_Installer.exe`
- **GPU Edition (NVIDIA CUDA workstations):** `dist\SIMAV_AXISIMETRICO_GPU_Installer.exe`

Both installers also support unattended IT deployment:
```powershell
dist\SIMAV_AXISIMETRICO_CPU_Installer.exe --silent --install-dir "C:\SIMAV_AXISIMETRICO_CPU"
```

### Option B — Docker Containers (Recommended for Linux GPU Servers & HPC)
```bash
# CPU edition (GUI on http://localhost:8501)
docker compose up --build simav-axisimetrico-cpu

# NVIDIA CUDA GPU edition (GUI on http://localhost:8502)
docker compose up --build simav-axisimetrico-gpu
```

### Option C — Local Python / Conda Environment
```bash
pip install -r requirements-cpu.txt   # or requirements-gpu.txt on Linux CUDA
python simav_axisimetrico.py gui      # Launch interactive GUI
python simav_axisimetrico.py verify   # Run de Urquijo (2007) verification suite
pytest -v                             # Run full automated test suite
```

See [packaging/PORTABILITY_STRATEGY.md](packaging/PORTABILITY_STRATEGY.md) for a full engineering comparison of deployment strategies.
