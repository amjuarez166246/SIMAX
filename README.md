# SIMAV_AXISIMETRICO — 2D Axisymmetric Time-Resolved Pulsed Townsend (TRT) Simulation Suite

*Versión en español: [README_ES.md](README_ES.md)*

*Project folder & file map: [ESTRUCTURA_DEL_PROYECTO.md](ESTRUCTURA_DEL_PROYECTO.md). Educational tutorials & slides: [explicacion/](explicacion/).*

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
   - Toggleable **2D Cylindrical Poisson Space-Charge Solver** using exact `O(Nr Nz log Nz)` 1D DST along uniform `z` + batched tridiagonal Thomas solver along stretched `r`, supporting both *Fixed-Swarm-Coefficient* and *Field-Dependent Swarm Table* modes (including local `delta(E/N)`, `sigma(E/N)`, and 2D pressure tables).

2. **Modern `float64` Numerics**
   - Laser-aware two-zone stretched radial finite-volume grid (fine quasi-uniform core across `0 ≤ r ≤ 1.2 D`, smooth geometric stretching to `R_max`).
   - 2nd-order TVD **MUSCL-Koren** default (`muscl_koren`, monotone $D_L$ convergence without SG switching bias), with `sg_muscl`, `muscl_vanleer`, and `scharfetter_gummel` selectable.
   - Adaptive CFL (`≤ 0.45`) **SSPRK2 / SSPRK3** with multi-rate ion sub-cycling and automatic post-electron ionic acceleration.

3. **LXCat v2 Gas-Pack Pipeline (`shared/lxcat.py`, `shared/lxcat_readers/`, `shared/lxcat_convert.py`)**
   - Six format-specific swarm readers (LXCat legacy, LXCat3 JSON, BOLSIG+, LoKI-B, Magboltz, mapped experimental CSV), exact bulk/flux & PT/SST conversions, piecewise monotone log-log PCHIP interpolation, per-column $E/N$ validity ranges, and strict provenance/consistency checks.
   - **GUI vs CLI table loading:** The Streamlit GUI automatically loads `shared/gas_data/*.json` (excluding `TEMPLATE_*`) with `overwrite=True` on startup and displays any load error in the sidebar; the CLI does **not** auto-load `shared/gas_data/` (pass `--gas-table <file.json>` explicitly). Every run records the active table and its SHA-256 in `manifest["gas_table_provenance"]`.

4. **Inverse Parameter Fitting (`SIMAV-Fit`, `simav_fit/`)**
   - Two-fidelity damped defect-correction fitting (`simav_axisimetrico.py fit` CLI and interactive GUI tab) with automatic constant-vs-linear variable-projection baseline (`--baseline auto` default via autocorrelation-adjusted F/BIC), digitizer saturation masking (`--saturation-level`, `--saturation-margin 0.02`) + partial-clipping warning, coarse+Brent $t_0$ optimization, statistical Durbin--Watson threshold ($2 - k\cdot 2/\sqrt{N_{\text{eff}}}$), AR(1) sandwich covariance, nonlinear calibration propagation (`d`, $\tau_{RC}$) + analytical $p, T$ reduced-quantity propagation, doubled-mesh verification, and `spawn`-safe parallel finite-difference Jacobians (`--numba-threads-per-worker` auto-sized as `max(1, available_cores // workers)` with oversubscription warning).
   - **Durbin--Watson under correlated noise (`dw_threshold_basis`):** When pretrigger noise is correlated ($\rho_1 > 0.10$), SIMAV-Fit evaluates DW on AR(1)-prewhitened residuals *and* scales the threshold with $N_{\text{eff}} = N_{\text{fit}} / \text{infl}$, making the DW test intentionally **conservative** (preventing false positives); this is recorded in each trace's `dw_threshold_basis` field. Use the default `--baseline auto` so linear baseline drift is detected via F/BIC even under correlated noise.
   - **GUI vs CLI insufficient-mesh handling:** On `"malla insuficiente"` ($|\Delta D_L| > 1\sigma$ on doubled mesh), the CLI (`simav_axisimetrico.py fit`) **aborts** with `MeshInsufficientError`, whereas the GUI SIMAV-Fit tab runs with `abort_on_insufficient_mesh=False` (it displays an explicit error banner without aborting so the user can inspect the diagnostics and refine the mesh).

5. **Hardware-Aware Dual Architecture & Interactive GUI (`/gui`)**
   - `cpu_version/`: Tuned for **ASUS Zenbook DUO UX8407** (Intel Core Ultra 9 386H, 16 threads, 32 GB RAM) with `@njit(parallel=True)` Numba and `@tf.function(jit_compile=True)` TensorFlow XLA `float64` backends + Green/Amber/Red mesh guardrails (`≤ 512×1024`, `≤ 1024×2048`, `> 1024×2048`).
   - `gpu_version/`: Vectorized TensorFlow XLA / NVIDIA CUDA `float64` kernels for `2048×4096+` grids, GPU FFT-DST + `tf.linalg.tridiagonal_solve` Poisson solver, and simultaneous multi-parameter `batch_size` GPU sweep engine (`gpu_version/batch_sweep.py`).
   - `/gui`: Built with **Streamlit + Plotly** featuring mesh/beam preview, gas provenance badges, 2D mirrored heatmaps, analytical overlays, SIMAV-Fit tab, and CSV/JSON/NPZ export.

## Quick Start

### Option A — Windows Setup Installers (Recommended for Lab PCs & Laptops)
Run the versioned standalone setup wizard built from a clean Git commit/tag (`python packaging/build_installers.py --commit <tag>`) in `dist/`:
- **CPU Edition (Zenbook UX8407 / standard Windows PCs):** `dist\SIMAV_AXISIMETRICO_CPU_Installer_v1.5.3.exe` (previous releases archived under `dist\archive\`, e.g. `v1.5.2`)
- **GPU Edition (NVIDIA CUDA workstations):** `dist\SIMAV_AXISIMETRICO_GPU_Installer_v1.5.3.exe`

Both installers also support unattended IT deployment:
```powershell
dist\SIMAV_AXISIMETRICO_CPU_Installer_v1.5.3.exe --silent --install-dir "C:\SIMAV_AXISIMETRICO_CPU"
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
python simav_axisimetrico.py verify   # Run de Urquijo (2007) verification suite (9/9)
python simav_axisimetrico.py fit --help  # Run SIMAV-Fit inverse parameter extraction
pytest -v                             # Run full automated test suite
```

See [packaging/PORTABILITY_STRATEGY.md](packaging/PORTABILITY_STRATEGY.md) and [ESTRUCTURA_DEL_PROYECTO.md](ESTRUCTURA_DEL_PROYECTO.md) for deployment and repository layout details.
