# Simav 3D — Session Summary & Resume Handoff

- **Date:** 2026-12-04
- **Project Location:** `C:\Users\unam1\OneDrive\Desktop\Simav 3D`
- **Institution / Baseline:** Instituto de Ciencias Físicas, UNAM (ICF-UNAM) — 2D axisymmetric `(r, z)` generalization of *J. de Urquijo et al., IEEE Trans. Plasma Sci., Vol. 35, No. 5, pp. 1204–1209 (2007)* (`deurquijo2007.pdf`)
- **Development Host:** Windows 10, Intel Core i5-3470S (4 cores, 2.90 GHz), 15.9 GB RAM, Python 3.14.6 (no NVIDIA GPU on host)
- **Local Dev Environment (outside OneDrive):** `C:\Users\unam1\simav3d_env` (`numpy 2.5.1`, `scipy 1.18.0`, `numba 0.68.1`, `tensorflow 2.22.0`, `streamlit 1.68.0`, `plotly 7.2.0`, `matplotlib 3.11.1`, `pytest 9.2.0`, `pyinstaller 6.22.3`)
- **Local LaTeX Engine (outside OneDrive):** `C:\Users\unam1\tectonic_bin\tectonic.exe` (Tectonic 0.17.0)

---

## 1. Completed Deliverables

### A. Core 2D Axisymmetric Physics & Solvers (`shared/`, `cpu_version/`, `gpu_version/`)
- **4-Species Coupled Continuity System:** Electrons (`e`), unstable negative ions (`nu`), stable negative ions (`ns`), and positive ions (`p`) in `float64` cylindrical finite volumes `(r, z, t)` with exact zero-flux at `r = 0` and repelling zero-flux anode for positive ions.
- **Transport & Kinetics:**
  - Full anisotropic diffusion tensor $\mathbf{D}_k = D_{T,k}\mathbf{I} + (D_{L,k} - D_{T,k})(\mathbf{E}\otimes\mathbf{E})/|\mathbf{E}|^2$.
  - Toggleable **2007 Diffusive-Flux-Coupled Mode** (Eqs. 1–4 of de Urquijo et al. 2007) vs **Standard Drift-Reaction Mode**.
  - Selectable 2nd-order FV flux schemes (`sg_muscl` hybrid default, `muscl_koren`, `muscl_vanleer`, `scharfetter_gummel`), adaptive-CFL ($\le 0.45$) `SSPRK2` / `SSPRK3`, automatic post-electron ionic fast-forward ($\delta = 0$), and multi-rate sub-cycling ($\delta > 0$).
- **Laser Excitation Modes (355 nm Nd:YAG, $h\nu = 3.4925\text{ eV}$, $1.7871\times 10^{15}\text{ photons/mJ}$):**
  1. `axial_cathode`: $1/e^2$ Gaussian $S_r(r) = \frac{8}{\pi D^2} e^{-8 r^2 / D^2}$ (strictly invariant $N_0$ vs $D$), Dirac-delta or normalized Eq. (7) UV pulse ($\text{FWHM} = 1.15\,T_0$), initial photoelectron energy $\varepsilon_0 = 0.30\text{ eV}$, Thomson–Loeb back-diffusion $P_{\text{esc}}$ (toggleable to ideal 100%), reflection $R_c$, optional Robin sink, secondary emission $\gamma_i$.
  2. `transverse_volume`: Energy-parameterized ($E_{\text{pulse}}$ in mJ/µJ, yield $\eta_{\text{vol}}$, multiphoton order $m \in \{1, 2\}$, height $z_0 \in (0, d)$), exact overflow-free azimuthally averaged Bessel chord source $S_{rz}(r, z) = C_{\text{norm}}\,\operatorname{i0e}(4r^2/D^2)\exp(-8(z-z_0)^2/D^2)$, symmetric charge-neutral injection into `n_e` and `n_p`, local $\Delta z$ refinement around $z_0$, and $>2\%$ space-charge azimuthal symmetry warning (`azimuthal_symmetry_warning`).
  3. `hybrid_volume_cathode`: Combined transverse volume ionization + stray cathode photoemission.
- **External Circuit:** Exact Sato / Shockley–Ramo induced current from finite-volume cell-face fluxes (decomposed into `I_e`, `I_p`, `I_nu`, `I_ns`) + exact exponential-integrator RC filter (`R_load = 50 Ω`, `C_stray = 15 pF`, `C_chamber = ε_0 π R_elec² / d`) yielding `I_meas(t)` and `V_meas(t)`.
- **Self-Consistent 2D Cylindrical Poisson Solver:**
  - Uniform $z$: Exact $O(N_r N_z \log N_z)$ 1D DST-II/DST-I + batched Thomas solver along stretched $r$ (`cpu_version/poisson_cpu.py` & `gpu_version/poisson_gpu.py`).
  - Stretched $z$ (around $z_0$): Exact radial-eigenmode (`eigh_tridiagonal`) + batched Thomas along stretched $z$ (CPU & GPU parity $< 10^{-11}$).
  - Supports both *Fixed-Swarm-Coefficient* and *Field-Dependent Cubic-Spline Swarm Table* modes (`SF6`, `N2`, `CO2`, `Ar`).
- **Dual Hardware Architecture:**
  - `cpu_version/`: 16-thread Numba parallel JIT + TensorFlow XLA `float64` backends tuned for **ASUS Zenbook DUO UX8407** with Green ($\le 512\times 1024$), Amber ($\le 1024\times 2048$), Red ($> 1024\times 2048$) mesh guardrails.
  - `gpu_version/`: Vectorized CUDA / TF-XLA `float64` solver + simultaneous `(B, Nr, Nz)` multi-parameter batch sweep engine (`gpu_version/batch_sweep.py`).

### B. Interactive GUI & CLI (`gui/`, `simav3d.py`)
- `gui/app.py`: Streamlit + Plotly app with all 4 sidebar panels (Hardware & Stretched Mesh, 355 nm Axial/Transverse/Hybrid Laser, Gas/Swarm/Circuit, Space-Charge Poisson), live mesh + `1/e²` spot / 2D $S_{rz}$ chord preview, waveforms + analytical overlay, mirrored 2D heatmaps, Space-Charge Symmetry Warning Badge, and JSON/CSV/NPZ exports.
- `gui/launcher.py`: Auto-suppresses Streamlit's first-time onboarding email prompt (`~/.streamlit/credentials.toml`).
- `simav3d.py`: Unified CLI (`gui`, `info`, `list-presets`, `run`, `verify`).

### C. Documentation & Audit Materials (`docs/`)
- `docs/ICF_UNAM_TRT2D_Manual.tex` & `docs/ICF_UNAM_TRT2D_Manual.pdf` (13 pages): Full technical manual including Theorem 1.1 & 4-step proof of exact 3D $\to$ 2D azimuthal reduction for transverse laser excitation, Bessel chord derivation, space-charge regime caveat, verification summary & plots, GUI walkthrough, and Appendix A1/A2.
- `docs/MODEL_HANDOFF_AND_ROADMAP.md`: Architecture map, transverse laser module handoff, and future development roadmap.
- `docs/Simav3D_Migration_and_Deployment_Guide.tex` & `docs/Simav3D_Migration_and_Deployment_Guide.pdf` (6 pages): Step-by-step migration guide for Windows CPU laptops, Windows NVIDIA GPU workstations (Docker GPU & WSL2 CUDA), Linux/HPC servers, macOS, and offline/air-gapped lab PCs.
- `docs/CLAUDE_AUDIT_PROMPT.md`: Adversarial peer-referee audit prompt ready to hand to Claude for independent physics, numerical, literature, and code review.

### D. Packaging & Portability (`packaging/`, `dist/`)
- Compiled Windows setup wizards: `dist/Simav3D_CPU_Installer.exe` (12.09 MB) and `dist/Simav3D_GPU_Installer.exe` (12.09 MB) — both smoke-tested end-to-end.
- Containers & manifests: `Dockerfile.cpu`, `Dockerfile.gpu`, `docker-compose.yml`, `pyproject.toml`, `requirements-cpu.txt`, `requirements-gpu.txt`, `environment-cpu.yml`, `environment-gpu.yml`, `packaging/PORTABILITY_STRATEGY.md`, `packaging/install_cpu.ps1`, `packaging/install_gpu.ps1`.

---

## 2. Verification & Benchmark Status

- **Automated Unit & Parity Tests (`pytest`):** **18 / 18 PASSED** (`test_physics_core.py`, `test_poisson.py`, `test_gpu_and_batch.py`, `test_transverse_laser.py`).
- **Literature Verification (`simav3d.py verify` → `verification_results/`):** **7 / 7 PASSED**:
  - Fig. 1 (Dirac / 5 ns / 15 ns SF₆): RMS **0.25% / 0.85% / 0.15%** (`4 × 800`, 3.9–4.8 s on i5-3470S).
  - Fig. 2 (Brambring electron diffusion $D_L = 10^4$): RMS **1.67%** (`4 × 800`, 3.5 s).
  - Fig. 4 (Ionic drift cutoff $h = d/200$ & $d/1000$): RMS **1.11% / 0.22%** (0.79 s / 8.29 s).
  - Fig. 5 (Positive-ion diffusion $D_{L,p} = 3.8\times 10^3$): RMS **1.31%** (`4 × 250`, 2.21 s).
  - Figs. 6, 7 & 9(a) (Equal $\alpha = \eta$, detachment & stabilization): Fig. 6 RMS **0.23%** (`I_p/I_n` overlap **0.45%**), Fig. 7 growth **1.87×** (`1 × 160`, 71.35 s on i5), Fig. 9(a) drop (`0.55×`) + detached rise (`1.26×`).
  - 2D Radial Gaussian Diffusion & $D$ Invariance: `<r²>` err **0.11%**, Sato invariance **$2.2\times 10^{-5}$**.
  - Shockley–Ramo Charge Conservation & 2D Poisson: $\Delta Q / Q = 5.7\times 10^{-5}$, Poisson residual **$1.36\times 10^{-12}$**; Transverse $z_0 = 1\text{ cm}$ partition $Q_e = \frac{2}{3} N_0 e$, $Q_p = \frac{1}{3} N_0 e$ verified.
- **Realistic 2D Timings (measured on i5-3470S vs projected on ASUS Core Ultra 9 386H):**
  - `48 × 256` Axial / Transverse / +Poisson: **3.6–4.9 s** on i5-3470S → **~0.7–1.2 s** on ASUS Zenbook UX8407.
  - `128 × 512` Axial: **38.45 s** on i5-3470S → **~4.2–5.8 s** on ASUS Zenbook UX8407.

---

## 3. Quick Commands to Pick Up Next Session

```powershell
cd "C:\Users\unam1\OneDrive\Desktop\Simav 3D"

# Launch interactive GUI
C:\Users\unam1\simav3d_env\Scripts\python.exe simav3d.py gui

# Run all 18 tests
C:\Users\unam1\simav3d_env\Scripts\python.exe -m pytest -v

# Rebuild Windows installers (recommended after any future edit, e.g. to bundle the gui/launcher.py onboarding fix)
C:\Users\unam1\simav3d_env\Scripts\python.exe packaging\build_installers.py

# Recompile PDFs if LaTeX docs are edited
cd docs
C:\Users\unam1\tectonic_bin\tectonic.exe -X compile ICF_UNAM_TRT2D_Manual.tex
C:\Users\unam1\tectonic_bin\tectonic.exe -X compile Simav3D_Migration_and_Deployment_Guide.tex
```

---

## 4. Suggested Next Steps When Picking Up

1. **Run Independent Audit with Claude:** Feed `docs/CLAUDE_AUDIT_PROMPT.md` to Claude to review physics signs, stretched-grid MUSCL metric weights, `P_esc` + Robin sink interaction, Figs. 3/8/9(b) quantitative benchmarks, and `use_imex_reactions` wiring; apply any recommended refinements.
2. **Rebuild Installers After Final Edits:** Run `packaging/build_installers.py` once after incorporating audit fixes (this will also bundle the updated `gui/launcher.py` Streamlit onboarding suppression and `docs/Simav3D_Migration_and_Deployment_Guide.pdf`).
3. **Migrate to Target Hardware:** Copy `dist/Simav3D_CPU_Installer.exe` to the **ASUS Zenbook DUO UX8407** (or `dist/Simav3D_GPU_Installer.exe` to an NVIDIA GPU workstation) following `docs/Simav3D_Migration_and_Deployment_Guide.pdf`.
4. **Next Research Features (per Roadmap):** Inverse experimental waveform fitting (Levenberg–Marquardt / Differential Evolution), LXCat `.txt` swarm table importer, and optional full 3D GPU Cartesian space-charge module for high-energy transverse pulses ($> 2\%$ distortion).
