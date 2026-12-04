# Independent Scientific, Numerical & Software Audit Prompt for Claude (`Simav 3D`)

Copy and paste everything below the horizontal line into Claude (ideally with workspace access to `C:\Users\unam1\OneDrive\Desktop\Simav 3D` so it can read every file, inspect `deurquijo2007.pdf`, and execute Python/pytest diagnostics).

---

```markdown
You are acting as an **independent, rigorous peer referee and senior computational plasma physicist / numerical analyst** conducting a comprehensive technical audit of **Simav 3D** — a 2D axisymmetric `(r, z)` Time-Resolved Pulsed Townsend (TRT) simulation suite developed for the **Instituto de Ciencias Físicas, Universidad Nacional Autónoma de México (ICF-UNAM)**, generalizing **J. de Urquijo et al., IEEE Trans. Plasma Sci., Vol. 35, No. 5, pp. 1204–1209 (2007)**.

Your mandate is **adversarial verification, not validation bias**: actively hunt for sign errors, unit-conversion mistakes, subtle PDE/boundary-condition flaws, non-conservative discretizations, order-of-accuracy degradation, stiffness/positivity failures, analytical-formula discrepancies, unverified assumptions, GUI/CLI desynchronizations, and deployment bugs.

Inspect the entire repository (`shared/`, `cpu_version/`, `gpu_version/`, `gui/`, `tests/`, `docs/`, `packaging/`, `simav3d.py`, `deurquijo2007.pdf`, and `verification_results/`) and deliver a structured, evidence-backed audit covering all 8 sections below.

---

## Audit Scope & Specific Verification Checks

### 1. First-Principles Physics & Mathematical Model Audit
Audit `shared/constants.py`, `shared/config.py`, `shared/cathode.py`, `shared/circuit.py`, `shared/swarm_presets.py`, and `docs/ICF_UNAM_TRT2D_Manual.tex`:
- **Governing PDEs & Signs:** Verify every sign in the 4-species cylindrical continuity equations (`e`, `nu`, `ns`, `p`), electrode polarity (`φ(r, 0) = 0`, `φ(r, d) = V_app > 0` ⇒ `E_z < 0`), signed mobilities `v_k = sgn(q_k) μ_k E`, and cylindrical divergence `(1/r) ∂(r Γ_r)/∂r + ∂Γ_z/∂z`.
- **Anisotropic Diffusion Tensor:** Verify `D_k = D_{T,k} I + (D_{L,k} - D_{T,k}) (E ⊗ E) / |E|^2` in both `cpu_version/numba_kernels.py` and `cpu_version/tf_xla_solver.py`. Check whether off-diagonal cross-diffusion terms `D_{rz}` are handled consistently in BOTH Numba and TF-XLA/GPU backends, and flag any asymmetry or missing cross-terms!
- **Reaction Formulations (`flux_coupled_2007` vs `standard_drift`):** Compare the implementation directly against **Eqs. (1)–(4) of `deurquijo2007.pdf`**. Check whether projecting `Γ_k · (-E_hat)` in `compute_reactions_2d` reproduces Eqs. (1)–(4) identically in 1D/uniform-field mode, and scrutinize what happens near sharp gradients (e.g., Dirac injection or strong diffusion) where `Γ_{e,z}` could turn negative.
- **Cathode Photoemission & Back-Diffusion (`z = 0`):**
  - Check exact normalization of `S_r(r) = (8 / (π D^2)) exp(-8 r^2 / D^2)` and cell-averaged discrete invariance of `N_0` vs `D`.
  - Check normalization and FWHM (`1.15 T_0`) of Eq. (7) UV laser pulse `S_t(t)` (`4 / (sqrt(π) T_0) * (t/T_0)^2 * exp(-(t/T_0)^2)`) and its antiderivative `uv_laser_pulse_cdf`.
  - Critically evaluate the Thomson–Loeb back-diffusion model `P_esc = 4 v_e / ((1 - R_c) v_inj + 4 v_e)` and the optional Robin sink `-(1/4) v_th (1 - R_c) n_e(0+)` — verify whether combining `P_esc` AND `enable_robin_sink` double-counts back-diffusion loss!
- **Transverse Off-Cathode Gaussian Laser & 3D→2D Symmetry Proof:**
  - Independently re-derive the Bessel chord average `(1/2π) ∫_0^{2π} exp(-8 r^2 sin^2θ / D^2) dθ = exp(-4 r^2 / D^2) I_0(4 r^2 / D^2)` and verify `scipy.special.i0e(4 r^2 / D^2)` in `shared/cathode.py`.
  - Audit Theorem 1.1 in `docs/ICF_UNAM_TRT2D_Manual.tex` for rigor and edge cases (e.g., does azimuthal reduction remain exact if `outer_radial_bc = "absorbing"`? What if `R_elec < R_max` and radial diffusion transports charge across `r = R_elec`? Check carefully!).
  - Check 355 nm photon energy (`h c / λ`), multiphoton `m = 1` vs `m = 2` scaling, symmetric charge-neutral creation (`+S_vol` into both `n_e` and `n_p`), and the `> 2%` peak field distortion symmetry warning threshold.
- **Sato / Shockley–Ramo External Current & RC Circuit:**
  - Verify the exact Maxwell-to-Sato derivation and discrete finite-volume axial face-flux quadrature (`sato_current_from_face_fluxes` and `sato_current_numba`) on both uniform and `z_0`-refined non-uniform axial grids, especially at boundary cells (`j = 0` and `j = Nz - 1`) with diffusion or Dirac-delta initialization.
  - Verify `C_chamber = ε_0 π R_elec^2 / d`, `τ_RC`, and the piecewise-linear exponential integrator in `apply_rc_circuit_filter` (check `t = 0` Dirac step behavior and conservation of total integrated charge `∫ I_meas dt = ∫ I_Sato dt`).

### 2. Numerical Methods, Stability, Positivity & Convergence Audit
Audit `shared/grid.py`, `cpu_version/numba_kernels.py`, `cpu_version/poisson_cpu.py`, `cpu_version/solver.py`, `cpu_version/tf_xla_solver.py`, `gpu_version/poisson_gpu.py`, and `gpu_version/batch_sweep.py`:
- **Non-Uniform Stretched Grid Accuracy:** Check whether the MUSCL slope ratio `r = (n_m - n_mm) / (n_p - n_m)` and face reconstruction `n_m + 0.5 * phi * (n_p - n_m)` remain 2nd-order accurate on the stretched `r` grid and `z_0`-refined non-uniform `z` grid, or whether metric weights (`dr[i]`, `dz_arr[j]`) are needed to prevent 1st-order degradation at grid-stretch transitions!
- **Scharfetter–Gummel / MUSCL Hybrid (`sg_muscl`):** Check continuity/smoothness across the `|Pe| = 2` switching boundary, positivity preservation under `CFL <= 0.45`, and boundary-face ghost-cell accuracy at `z = 0`, `z = d`, `r = 0`, and `r = R_max`.
- **Time Integration, Stiff Detachment & Multi-Rate Sub-Cycling:**
  - Audit SSPRK2 / SSPRK3 implementation, adaptive CFL formula (does it properly include 2D radial + axial advection, diffusion, cross-diffusion, AND stiff reaction rates `α v_e`, `η v_e`, `δ v_nu`, `σ v_nu`, plus cathode Robin sink stiffness?).
  - Scrutinize the multi-rate ion sub-cycling block (`can_subcycle_ions` in `cpu_version/solver.py`) and the post-electron `ionic_phase` switch: check if any edge case (e.g., Transverse mode with `uv_laser_eq7` or `delta > 0` or `gamma_i > 0` or `space_charge = True`) could trigger premature `ionic_phase` switching or introduce splitting error!
  - Check whether `use_imex_reactions` in `NumericsConfig` is actually wired up or currently unused dead config!
- **2D Cylindrical Poisson Solvers (CPU & GPU):**
  - Verify both uniform-`z` DST-II / DST-I + Thomas and non-uniform-`z` radial-eigenmode + Thomas formulations for exact Dirichlet BCs at `z = 0, d` and Neumann BCs at `r = 0, R_max`, including symmetry of `M_r^{1/2} L_r M_r^{-1/2}` and sign of `E_r`, `E_z`.
  - Check space-charge time coupling: in `cpu_version/tf_xla_solver.py`, verify whether Poisson is re-solved inside RK Stage 2 or frozen across RK stages, and compare against `cpu_version/solver.py`.
  - Verify `gpu_version/batch_sweep.py`: check if space-charge Poisson or `z_0`-refined non-uniform grids are supported or silently ignored in batch sweeps.

### 3. Literature Benchmarks & Analytical Solutions Audit
Cross-check `shared/swarm_presets.py`, `shared/analytical.py`, `shared/verification.py`, and `verification_results/` directly against **`deurquijo2007.pdf`** and primary references (Raether 1964, Brambring 1964, de Urquijo 1985, Christophorou & Olthoff 2000):
- Verify every numerical parameter in `get_deurquijo_2007_presets()` against the exact figure captions of **Figs. 1–9 in `deurquijo2007.pdf`**.
- Independently verify every analytical formula in `shared/analytical.py` (`raether_electron_current`, `brambring_electron_current`, `laser_convolved_electron_current`, `ionic_drift_analytical`, `positive_ion_diffusion_analytical`, `radial_gaussian_msd_analytical`). Specifically check:
  - Does `brambring_electron_current` with `absorbing_anode=True` match Brambring (1964) Eq. (5) and de Urquijo (2007) Fig. 2, including the diffusive flux contribution at the anode?
  - Does `positive_ion_diffusion_analytical` (Fig. 5) match de Urquijo et al. (1985) [16] for finite gap `[0, d]` with zero-flux anode vs absorbing anode?
  - Are **Figs. 3, 8, and 9(b)** of de Urquijo (2007) tested quantitatively, or only partially covered? Run Fig. 8 (`α=η=51, δ=0.5, σ=0`) and Fig. 9(b) (`t_end = 55,000 ns`) and compare waveforms quantitatively against page 5 of `deurquijo2007.pdf`!
- Audit the tabulated `SF6`, `N2`, `CO2`, and `Ar` swarm tables in `GAS_SWARM_TABLES` for physical realism, units (`alpha/N`, `eta/N`, `v_e`, `D_L N`, `D_T N`, reduced ion mobilities `K_0`), and spline extrapolation behavior.

### 4. Code Reliability, Edge Cases, Backends & GUI/CLI Audit
- Check for subtle bugs, race conditions, numerical underflow/overflow, `float32` vs `float64` leaks in TensorFlow, Numba caching/typing issues, memory leaks, and cross-backend discrepancies (`numba_cpu` vs `tf_xla_cpu` vs `tf_xla_gpu` vs `gpu_batch_xla`).
- Audit `gui/app.py` and `simav3d.py`: verify every GUI widget maps accurately to `SimulationConfig`, check unit conversions (`cm`, `mm`, `ns`, `mJ`/`µJ`, `pF`, `Ω`), verify `st.session_state` behavior when loading presets vs editing sliders, and verify hardware guardrails cannot be bypassed accidentally.
- Audit `packaging/` (`installer_gui.py`, `build_installers.py`, `Dockerfile.cpu`, `Dockerfile.gpu`, `docker-compose.yml`, `requirements-*.txt`, `environment-*.yml`) and `docs/Simav3D_Migration_and_Deployment_Guide.pdf` for version pinning, security/quoting issues in PowerShell/batch scripts, and cross-platform portability gaps.

---

## Required Audit Deliverable Format

Please organize your findings into a rigorous referee report with:
1. **Executive Verdict:** Overall scientific soundness & production-readiness rating (e.g., *Ready for Publication/Lab Use*, *Ready with Minor Revisions*, or *Major Revisions Required*).
2. **Severity-Ranked Findings Table** (`CRITICAL`, `MAJOR`, `MINOR`, `ENHANCEMENT`) citing exact `file:line`, root cause, physical/numerical impact, and concrete code/math fix for each issue.
3. **Independent Verification Experiments:** Run targeted Python checks (e.g., mesh-refinement order-of-convergence study on stretched vs uniform grids, Fig. 8 & Fig. 9(b) reproduction, 3D vs 2D transverse-laser direct numerical comparison, `enable_robin_sink` + `P_esc` test, cross-backend parity with space-charge ON) and report exact measured numbers.
4. **Prioritized Action Plan:** Exact minimal patches recommended before using the code to fit experimental ICF-UNAM Pulsed Townsend data or publish results.
```
