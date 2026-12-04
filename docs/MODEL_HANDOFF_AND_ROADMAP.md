# SIMAV_AXISIMETRICO — Model Handoff & Future Development Roadmap

*Versión en español: [docs/es/Traspaso_y_Hoja_de_Ruta.md](es/Traspaso_y_Hoja_de_Ruta.md)*

**Project:** 2D Axisymmetric Time-Resolved Pulsed Townsend (TRT) Simulation Suite (`SIMAV_AXISIMETRICO`)  
**Institution:** Instituto de Ciencias Físicas, Universidad Nacional Autónoma de México (ICF-UNAM)  
**Baseline Reference:** J. de Urquijo et al., *IEEE Trans. Plasma Sci.*, Vol. 35, No. 5, pp. 1204–1209 (2007)

---

## 1. Architecture Summary & Module Ownership

| Directory / File | Responsibility | Key Entry Points |
| :--- | :--- | :--- |
| `shared/constants.py` | CODATA SI constants, unit conversions, 355 nm photon energy ($h\nu = 3.4925\text{ eV}$, $1.7871\times 10^{15}\text{ photons/mJ}$) | `gas_number_density`, `pulse_energy_to_photons` |
| `shared/config.py` | Typed dataclasses (`MeshConfig`, `LaserCathodeConfig`, `SwarmConfig`, `CircuitConfig`, `SpaceChargeConfig`, `NumericsConfig`, `SimulationResult`) | `SimulationConfig`, `LaserCathodeConfig.n0_volume_pairs` |
| `shared/grid.py` | Stretched cylindrical $(r, z)$ FV grid (`r <= 1.2 D` radial core; optional `z_0` axial refinement for transverse laser) & Zenbook UX8407 hardware guardrails | `CylindricalGrid`, `assess_hardware_mesh` |
| `shared/cathode.py` | Axial Gaussian cathode $S_r(r)$, Eq. (7) temporal pulse $S_t(t)$, Thomson–Loeb $P_{\text{esc}}$, and exact azimuthally averaged transverse chord source $S_{rz}(r, z)$ | `radial_profile_fv_cells`, `transverse_chord_source_2d`, `compute_escape_probability` |
| `shared/circuit.py` | Exact Sato / Shockley–Ramo FV face-flux integral (supports uniform & stretched $\Delta z_j$) + exponential-integrator RC oscilloscope filter | `sato_current_from_face_fluxes`, `apply_rc_circuit_filter` |
| `shared/swarm_presets.py` | Cubic-spline swarm tables (`SF6`, `N2`, `CO2`, `Ar`) and verbatim de Urquijo (2007) Figs. 1–9 presets | `GAS_SWARM_TABLES`, `get_deurquijo_2007_presets` |
| `cpu_version/` | Numba parallel JIT + 16-thread TensorFlow XLA CPU solvers, exact DST-II/DST-I & stretched-$z$ radial-eigenmode 2D cylindrical Poisson solver | `TRT2DCPUSolver`, `CylindricalPoissonCPU`, `TRT2DTFXLACPU` |
| `gpu_version/` | CUDA/TF-XLA `float64` solver, GPU FFT-DST / radial-eigenmode + `tf.linalg.tridiagonal_solve` Poisson solver, vectorized `(B, Nr, Nz)` batch sweep | `TRT2DGPUSolver`, `CylindricalPoissonTF`, `run_gpu_parameter_sweep` |
| `gui/app.py` | Streamlit + Plotly GUI with 4 control panels, live mesh/chord preview, 2D mirrored heatmaps, and space-charge symmetry warning badge | `python simav_axisimetrico.py gui` |
| `docs/` | Publication LaTeX technical manual (`ICF_UNAM_TRT2D_Manual.tex` / `.pdf`) & this handoff document | `docs/ICF_UNAM_TRT2D_Manual.pdf` |
| `packaging/` & `dist/` | Portability evaluation, PyInstaller build script, Dockerfiles, Conda/pip manifests, and compiled Windows CPU & GPU setup wizards | `dist/SIMAV_AXISIMETRICO_CPU_Installer.exe`, `dist/SIMAV_AXISIMETRICO_GPU_Installer.exe` |

---

## 2. Energy-Parameterized Transverse Gaussian Laser Module (v1.1)

### Physics & Implementation Details
- **Excitation Modes (`LaserCathodeConfig.excitation_mode`):**
  1. `axial_cathode`: Standard cathode photoemission at $z = 0$ (backwards-compatible with all 2007 paper presets).
  2. `transverse_volume`: Off-cathode transverse Gaussian laser traversing the chamber perpendicular to $\hat{\mathbf{z}}$ at axial height $z_0 \in (0, d)$ (default `1.5 cm` in a `3.0 cm` gap).
  3. `hybrid_volume_cathode`: Simultaneous transverse volume pair creation ($N_{0,\text{vol}}$) and stray-light cathode photoemission ($N_{0,\text{cath}} = f_{\text{stray}} N_{0,\text{vol}}$) at $z = 0$.
- **Energy-to-Pairs Conversion:**
  - Photon count at $\lambda = 355\text{ nm}$: $N_{\text{ph}} = E_{\text{pulse}} / (h c / \lambda) \approx 1.7871 \times 10^{15}\text{ photons/mJ}$.
  - Pair yield: $N_0 = \eta_{\text{vol}}\,N_{\text{ph}}(E_{\text{ref}})\,(E_{\text{pulse}} / E_{\text{ref}})^m$, supporting both linear single-photon processes ($m = 1$, default $\eta_{\text{vol}} = 10^{-9}\text{ pairs/photon}$) and quadratic 1+1 REMPI of trace impurities ($m = 2$).
- **Overflow-Free Exact Chord Source (`shared/cathode.py::transverse_chord_source_2d`):**
  $$S_{rz}(r, z) = C_{\text{norm}}\,\operatorname{i0e}\!\left(\frac{4 r^2}{D^2}\right)\exp\!\left(-\frac{8(z - z_0)^2}{D^2}\right)$$
  using `scipy.special.i0e` ($e^{-x} I_0(x)$) to prevent floating-point overflow for arbitrary $r/D$, with $C_{\text{norm}}$ normalized on the discrete finite-volume cell volumes $A_i \Delta z_j$ so $\sum_{i,j} S_{rz}(r_i, z_j) A_i \Delta z_j = 1$ to `float64` machine precision.
- **Charge-Neutral Symmetric Injection & Axial Mesh Refinement:**
  - Injects $+S_{\text{vol}}(r, z, t) = N_0 S_{rz}(r, z) S_t(t)$ identically into both `n_e` and `n_p` (conserving net charge $\rho = 0$ at creation).
  - Automatically refines $\Delta z_j$ locally around $|z - z_0| \le 1.2 D$ (`MeshConfig.refine_z_around_z0 = True`), seamlessly supported by all Numba FV kernels, TF-XLA kernels, Sato integrals, and exact stretched-$z$ 2D Poisson solvers (`CylindricalPoissonCPU` and `CylindricalPoissonTF`).

### GUI Controls & Space-Charge Symmetry Validity Criterion
- **GUI Panel 2 (`gui/app.py`):** Exposes Excitation Mode selector, pulse energy ($E_{\text{pulse}}$ in mJ or µJ), yield $\eta_{\text{vol}}$, photoionization order $m \in \{1, 2\}$, $1/e^2$ diameter $D = 2 w_0$ [mm], duration FWHM [ns], axial height slider $z_0 \in [0.05, d - 0.05]\text{ cm}$, and live $N_{\text{ph}}$ / $N_0$ telemetry plus 2D $S_{rz}(r, z)$ heatmap preview.
- **Symmetry Validity Criterion:**
  - **Space-charge-free Townsend regime (Poisson OFF):** Azimuthal averaging of the 3D transverse Gaussian beam is **mathematically exact** for the external Sato / oscilloscope current $I_{\text{meas}}(t)$ (see Theorem 1.1 in `docs/ICF_UNAM_TRT2D_Manual.pdf`).
  - **Space-charge regime (Poisson ON):** Nonlinear drift coupling $\nabla\cdot(\mu_k n_k \mathbf{E})$ does not commute with azimuthal averaging ($\langle n_k \mathbf{E}\rangle_\theta \ne \langle n_k\rangle_\theta \langle \mathbf{E}\rangle_\theta$). Whenever `excitation_mode != "axial_cathode"` and $\max|\mathbf{E} - \mathbf{E}_0|/|\mathbf{E}_0| > 2\%$, `SimulationResult.azimuthal_symmetry_warning` evaluates to `True` and displays a prominent warning badge in the GUI.

---

## 3. Recommended Roadmap for Future Development

1. **Inverse Swarm Parameter Fitting (Levenberg–Marquardt / Differential Evolution):**
   - Wrap `run_gpu_parameter_sweep` or `run_cpu_simulation` in a nonlinear least-squares optimizer to fit experimental ICF-UNAM oscilloscope waveforms $V_{\text{meas}}^{\text{exp}}(t)$ directly for $(\alpha/N, \eta/N, \delta/N, \sigma/N, v_e, D_L, v_p, v_n)$, realizing the outlook proposed in Section IV of de Urquijo et al. (2007).
2. **Full 3D Cartesian `(x, y, z)` Space-Charge Module (GPU Only):**
   - For high-energy transverse laser pulses exceeding the $>2\%$ field-distortion symmetry criterion (e.g., laser-triggered streamer initiation), implement a 3D GPU FFT-Poisson + MUSCL solver reusing the existing `shared/` gas tables and Sato current formulation.
3. **Extended Ion Chemistry & Photoionization Coupling:**
   - Extend the 4-species system to arbitrary $N$-species reaction networks (e.g., $\mathrm{SF}_6^- \to \mathrm{SF}_5^- + \mathrm{F}$, Penning ionization in $\mathrm{Ar}/\mathrm{N}_2$ mixtures, and Helmholtz gas photoionization for streamer transition).
4. **LXCat Direct Importer:**
   - Add a parser in `shared/swarm_presets.py` to ingest standard LXCat / Magboltz / BOLSIG+ tabulated `.txt` files directly from the GUI.
