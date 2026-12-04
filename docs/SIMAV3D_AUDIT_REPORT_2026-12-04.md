> *Product renamed to **SIMAV_AXISIMETRICO** on 2026-12-04; file names in this report refer to the pre-rename layout. Versión en español: [docs/es/Informe_Auditoria_2026-12-04.md](es/Informe_Auditoria_2026-12-04.md).*

# Simav 3D — Independent Technical Audit

**Date:** 2026-12-04 · **Scope:** full repository (`shared/`, `cpu_version/`, `gpu_version/`, `gui/`, `tests/`, `docs/`, `packaging/`, `simav3d.py`, `deurquijo2007.pdf`, `verification_results/`) · **Reference paper:** J. de Urquijo, A. M. Juárez, J. C. Rodríguez-Luna, J. S. Ramos-Salas, *IEEE Trans. Plasma Sci.* 35(5), 1204–1209 (2007).

**How this audit was done.** Every source file was read line by line. Each claim below that carries a number was measured by running the code (Numba 0.68.1, NumPy 2.5.3, SciPy 1.18.1, TensorFlow-CPU 2.22.0, Python 3.13, 2 CPU cores), or by comparing it against references written for this audit that share no code with Simav 3D: a 1D MUSCL/SSPRK2 drift–reaction solver, a 2D Cartesian (x, y) diffusion solver, a 1D finite-volume ion solver with selectable anode boundary condition, and manufactured Poisson solutions. Raw numbers are in `verification_results/audit_2026-12-04/` (file names given in §3); the independent 1D reference solver is `verification_results/audit_2026-12-04/independent_reference_1d.py`. The repository itself was not modified.

**How to use this file with Antigravity.** Section 2 is the finding list (IDs `C*`, `M*`, `m*`, `E*`), Section 4 is the patch plan in priority order with acceptance tests, Section 5 is the checklist of what was verified and can be left alone, and Section 6 is a ready-to-paste task prompt.

---

## 1. Executive verdict

**Overall rating: Major Revisions Required** — but the problems are concentrated, and the core is sound.

* **Sound and validated:** the Numba CPU backend in the space-charge-free, axial-cathode Townsend regime. It reproduces de Urquijo (2007) Figs. 1, 2, 4, 5, 6 and 9(b), and solves Fig. 8's stated equations correctly (§3.5 explains why the published Fig. 8 shape is not matched); it is conservative and stays positive at the paper's parameters; Sato/Shockley–Ramo current, RC filter, laser source normalisations, the Bessel chord reduction and both Poisson solvers check out to round-off or converge at the expected order. Measured agreement is in §3; the full list is in §5.
* **Must be fixed before fitting ICF-UNAM data or publishing:**
  1. **C1** — the TF-XLA backend (`tf_xla_cpu`, `tf_xla_gpu`) overflows to ~10²⁷⁶ A and NaN whenever electron diffusion is non-zero and the run enters the ionic phase. Any realistic SF6/N2/Ar run longer than the electron transit is affected on TF backends.
  2. **M1** — enabling the Robin sink always double-counts cathode back-diffusion. Collected charge falls from 0.644 N₀ to 0.397 N₀.
  3. **M2** — the TF-XLA backend is not the same model as Numba once space charge is on: no cross-diffusion D_rz, a different tensor rotation, and one Poisson solve per step instead of per RK stage.
  4. **M3** — the CLI silently overrides every preset/JSON mesh with 32 × 256 cells.
  5. **M4** — the positive-ion anode boundary condition is hard-wired to zero-flux. Switching it to absorbing changes the Fig. 5 current by 7.3 % RMS, and the Fig. 5 analytic reference is misdescribed.
  6. **M6** — the analytic references used in verification correspond to the standard-drift model, not the flux-coupled model being verified, and the paper's Eq. (1) as printed has a sign inconsistency (§3.7).
  7. **M9** — the gas swarm tables carry no per-point source, so they cannot yet support a fit to experimental data.
* **Fitness by use case:**

| Use | Rating |
|---|---|
| Numba CPU, axial cathode, no space charge (all 2007 paper cases) | Ready with minor revisions (apply P1–P4, P6) |
| Transverse / hybrid volume laser, no space charge | Ready with minor revisions (3D→2D reduction verified to 0.64 %) |
| Any TF-XLA / GPU / batch-sweep run | Major revisions (C1, M2, M5) |
| Space-charge runs (any backend) | Major revisions (M2; Numba path not cross-validated) |
| Fitting experimental waveforms with `thomson_loeb` + Robin sink, or with table-derived coefficients | Major revisions (M1, M9) |

---

## 2. Severity-ranked findings

Line numbers refer to the files as they stand on 2026-12-04.

### CRITICAL

| ID | Location | Root cause | Measured impact | Fix |
|---|---|---|---|---|
| **C1** | `cpu_version/tf_xla_solver.py:543-560` | After `ionic_phase = True`, the loop advances the *full* coupled step (`_step_uniform_xla`, electrons included) with the ion time step `dt_i_base`, which is ~300× the electron CFL limit and far above the explicit diffusion limit for D_L,e. Unlike Numba (`solver.py:449-451`), `ne` is never zeroed, so residual electrons at the 10⁻²⁵⁰ level are amplified every step. | Fig. 4 preset + `DL_e = 1e4 cm²/s`, `tf_xla_cpu`: max \|I_e\| after 1 µs = **1.5 × 10²⁷⁶ A**, `I_sato` non-finite. Numba on the same case: 0. With D_L,e = 0 it stays stable (TF vs Numba ion current 2.8 × 10⁻⁵ RMS), which is why the existing tests pass. | In the ionic phase set `ne = tf.zeros_like(ne)` and call an ion-only XLA step (drop electron transport and electron reactions), exactly as Numba does. Add `tf.debugging.check_numerics` or a host-side `np.isfinite` guard on sampled currents, and raise on the first non-finite value. |

### MAJOR

| ID | Location | Root cause | Impact | Fix |
|---|---|---|---|---|
| **M1** | `shared/cathode.py:301-303`, `cpu_version/tf_xla_solver.py:339-344`, `shared/config.py:87-90` | The Robin sink −¼ v_th (1−R_c) n_e(0⁺) is applied only when `back_diffusion_model != "ideal"`, i.e. only when P_esc < 1 is already applied to the injected flux. Both terms represent the same back-diffusion loss, so the combination always double-counts it. The sink's stiffness (rate ¼ v_th (1−R_c)/Δz₀) is also missing from `_compute_dt`. | Collected electrons / N₀ (α = η = 0, 5 ns pulse, d = 2 cm): ideal 1.0000; Thomson–Loeb 0.6442 (= P_esc); Thomson–Loeb + Robin **0.3969** (independent of CFL: 0.39690 at CFL 0.4 vs 0.39690 at CFL 0.05). Ar-like case (v_e = 1.8 × 10⁶ cm/s, D_L = 2 × 10⁵ cm²/s): P_esc = 0.207 already; adding the sink leaves **0.038 N₀**, a further 5.3× loss. In both cases the time step was diffusion-limited, so sink stiffness did not show here; it can at lower D_L. | Make the two models mutually exclusive: `back_diffusion_model ∈ {"ideal", "thomson_loeb", "robin"}`, where `"robin"` sets P_esc = 1 and activates the sink. Reject `thomson_loeb + enable_robin_sink` in `validate()`. Add `0.25*v_th*(1-R_c)/dz_arr[0]` to the reaction-rate term of `_compute_dt`. |
| **M2** | `cpu_version/tf_xla_solver.py:120-203, 559-624` | The TF-XLA model differs from Numba when space charge is on: (a) `tf_compute_species_fluxes` has no D_rz cross-diffusion at all; (b) only electron D is rotated, ion tensors stay diagonal, and in `field_dependent_table` mode D_L,e/D_T,e are not rotated at all; (c) `ez2_zf` pads the cell-centred `Er_c` onto z-faces (index misalignment, last face gets E_r = 0); (d) Poisson is solved once per step (stage 2 reuses stage-1 fields; Numba re-solves per stage when `poisson_update_interval == 1`); (e) `time_integrator="ssprk3"` and `poisson_update_interval` are silently ignored with space charge; (f) the space-charge dt adaptation at line 616 uses `grid.dz` (mean), not `grid.min_dz`, which violates CFL on z₀-refined grids. | SF6 50 Torr, 361 Td, N₀ = 3 × 10⁸, 24 × 128, strong space charge (peak ΔE/E₀ = 0.62): `fixed_coefficients` TF vs Numba relative RMS of I_Sato **0.42 %**; `field_dependent_table` TF vs Numba **30 % RMS, +44 % peak current**. Removing D_rz from Numba changes I_Sato by only 0.04 % / 0.14 %, so the table-mode gap comes mainly from (b)/(d), not from (a). The cause was not isolated further, and which backend is closer to the truth is not established. | Port the Numba face-tensor builder (`build_anisotropic_tensor_faces`) and the D_rz terms to TF. Re-solve Poisson inside the XLA step for each stage, or factor the stage loop out so fields are refreshed per stage. Honour `ssprk3` and `poisson_update_interval`, or raise `NotImplementedError`. Use `min_dz`. Add a space-charge parity test (§4, P5). |
| **M3** | `simav3d.py:139-140, 62-68` | `--nr` and `--nz` have defaults (32, 256), so `if args.nr is not None` is always true: every `--preset` and every `--config file.json` mesh is overwritten. | From the code path (not executed): `python simav3d.py run --preset deUrquijo2007_Fig4_IonDrift` runs 32 × 256, not the preset's 16 × 200, and a JSON config saved from the GUI is not reproduced from the CLI. | Use `default=None` for `--nr`/`--nz` and pass them to `load_preset_by_name` only when given. |
| **M4** | `cpu_version/numba_kernels.py:186-188`, `cpu_version/tf_xla_solver.py:172-174`, `shared/analytical.py:236-289`, `shared/verification.py:235-246` | The positive-ion anode boundary is hard-coded zero-flux ("electrostatically repelled"). Ions that diffuse back into a metal anode are absorbed, so this is a modelling choice that matters whenever D_p > 0. The Fig. 5 analytic reference integrates a semi-infinite image solution and uses I = e v_p N/d. Its docstring says "absorbing … (and anode)", while the inline comment says "zero-flux anode"; it omits the D·n(d) term of the Sato integral. | Independent 1D finite-volume references (N = 2000, converged to 2–3 × 10⁻³) for Fig. 5: code analytic vs zero-flux anode, 0.13 % RMS for t > 0.5 µs, but I(0⁺) **5.9 % low**; zero-flux vs absorbing anode, **7.3 % RMS** difference. The verification mask `t > 500 ns` hides the early-time error. | Add `MeshConfig.positive_ion_anode_bc ∈ {"zero_flux", "absorbing"}` (absorbing: `gz[:, nz] = -2*D*n[:, nz-1]/dz_n`, i.e. outward diffusive flux). Fix the analytic docstring, add the D·n(d) term, or replace the reference with a converged 1D finite-volume solution. Decide physically which BC the ICF-UNAM anode needs, and state it in the manual. |
| **M5** | `gpu_version/batch_sweep.py:55-63, 154-194, 212-221` | The batch engine silently ignores `space_charge.enabled`, `enable_robin_sink`, z₀-axial refinement (the grid is built without `z0_m`), the rate-positivity safeguard, and per-config `flux_scheme`/`reaction_mode`. It validates only `nr`, `nz` and `gap_d_cm`, while the docstring requires equal `r_max_cm` and `r_elec_cm`, so different collector radii in one batch silently use the first config's. There is no ionic-phase acceleration. | A batch fit returns results that differ from the single-run solver for any config using these features, with no warning. | Raise `ValueError` for any unsupported field set to a non-default value, and validate `r_max_cm`, `r_elec_cm`, `beta_stretch`, `flux_scheme`, `reaction_mode`. Document the supported subset. |
| **M6** | `shared/analytical.py:47-110`, `shared/verification.py:150-163`; paper Eq. (1) | (a) Brambring's solution is for growth (α−η) v_e n_e. In `flux_coupled_2007` mode the growth term is (α−η)Γ_e, which shifts the centroid velocity to v_e + (α−η)D_L. Verification compares flux-coupled output to the standard-drift analytic with a 2 % pass threshold. (b) The paper's printed Eq. (1), −[v_e − (α−η)D_e]∂ρ_e/∂x, differs from the conservative form −∂Γ_e/∂x + (α−η)Γ_e by +2(α−η)D_e ∂ρ_e/∂x; Eqs. (2)–(4) and the finite-difference Eq. (8) are consistent with Γ = vρ − D∂ρ/∂x (§3.7). The code implements the conservative form, which is the physically consistent one. (c) Fig. 3 (three D_L curves) is never verified; the preset contains only D_L = 5 × 10⁴. | RMS error vs Brambring (nz = 400 → 800): flux-coupled D_L = 10⁴: 2.23 % → 1.67 %; D_L = 5 × 10⁴: 5.06 % → **4.75 %** (does not converge away). Standard-drift: 1.20 % → 0.60 % and 1.81 % → 1.18 % (converges). Falling-edge half-maximum time, D_L = 5 × 10⁴: flux-coupled 163.17 ns vs analytic 164.51 ns. | Verify each reaction mode against its own reference: Brambring for `standard_drift`; a converged 1D finite-volume or method-of-characteristics reference for `flux_coupled_2007`. Add a short note to the manual that the printed Eq. (1) has a sign typo and that the code follows Eqs. (2)–(4)/(8). Add Fig. 3 presets for D_L = 2 × 10³ and D_L = 0. |
| **M7** | `requirements-*.txt`, `environment-*.yml`, `pyproject.toml`, `Dockerfile.gpu:13-14`, `shared/verification.py:391`, `tests/` | Every dependency is `>=` (unpinned), although `PORTABILITY_STRATEGY.md` and the Deployment Guide promise "pinned wheels / exact locked dependencies". `Dockerfile.gpu` installs unpinned `numpy` on top of `tensorflow:2.18.0-gpu`, which can upgrade NumPy past TF 2.18's supported range. `np.trapezoid` (NumPy ≥ 2.0) is used while the requirements allow NumPy 1.26, so `verify` would raise `AttributeError` on NumPy 1.26 (`np.trapezoid` was added in NumPy 2.0). The README's `pytest -v` fails at collection (`ModuleNotFoundError: No module named 'shared'`); there is no `conftest.py` or `pythonpath` setting. | Published results cannot be regenerated bit-for-bit, and a fresh install can break. Measured: `pytest` without `PYTHONPATH`, 5 collection errors; with `PYTHONPATH=.`, **19 passed in 541 s**. | Add a lock file (`pip-compile` / `uv lock`) per edition and pin `numpy`, `numba`, `tensorflow`, `scipy` to the tested set. Add `[tool.pytest.ini_options] pythonpath = ["."]`. Use `np.trapezoid` only with NumPy ≥ 2 pinned, or fall back to `np.trapz`. |
| **M8** | `shared/verification.py` | Verification coverage gaps: Figs. 3, 8 and 9(b) are not run; Figs. 7 and 9(a) are checked only by qualitative ratios; the Poisson check is a self-residual (it compares the solver with its own discrete Laplacian, so it cannot detect a wrong operator); the TF backend is tested only without space charge and without electron diffusion in the ionic phase (which hid C1); the drift-velocity tolerance is applied only to the Dirac case. | False sense of coverage: none of C1, M1, M2, M4 or M6 is caught by the existing suite, which passes 19/19. | Add the tests in §4 (P5, P6). |
| **M9** | `shared/swarm_presets.py:92-149` | The four gas tables (SF6, N2, CO2, Ar) give no per-point source, version or uncertainty. Values look like rounded, hand-entered approximations ("literature-grounded"). The SF6 table's v_e at 361 Td (1.25 × 10⁵ m/s) equals the 2007 paper's Fig. 1 value, while Fig. 6 of the same paper uses 2.2 × 10⁷ cm/s at the same E/N. `evaluate_si` clamps E/N to the table range without warning (`extrapolate=True` on the spline is therefore unused); negative spline undershoots are clipped silently. These tables drive `make_gas_default_config` (the GUI's default preset) and the `field_dependent_table` space-charge mode. | Any fit or space-charge result that uses table coefficients inherits unquantified errors. | Replace with tables imported from a cited, versioned source (e.g. an LXCat export or the cited reviews), with a reference per column. Warn when E/N leaves the table range. Use a monotone (PCHIP) interpolant in log space for coefficients that span decades. |

### MINOR

| ID | Location | Issue (measured where stated) | Fix |
|---|---|---|---|
| m1 | `shared/config.py:112` | T₀ = FWHM/1.15. The exact FWHM of Eq. (7) is **1.154942 T₀**, so the simulated pulse is 0.43 % wider than requested. | Use 1.154942 (or compute it once), and keep 1.15 only in the paper-comparison preset if desired. |
| m2 | `shared/constants.py:78-82`, `shared/cathode.py:252` | `thermal_speed_from_energy` uses √(8eε/πm), i.e. treats ε as k_BT, while its docstring says "mean energy". If ε₀ is a mean energy, v̄ = √(16eε/3πm). Measured ratio **1.2247** (3.666 × 10⁵ vs 2.993 × 10⁵ m/s). P_esc also uses the ejection speed v_inj, not a mean random speed. | Decide and document the convention. If ε₀ is a mean energy, use √(16eε/3πm). Make P_esc's speed explicit. |
| m3 | `shared/cathode.py:109-152`; `shared/config.py:119-132` | (a) The chord source is point-sampled at cell centres. On the coarse stretched outer cells this biases the fraction inside R_elec by **−0.32 %** at t = 0 (2D 0.79747 vs 3D 0.79998). (b) For `ionization_order_m = 2` the spatial profile should follow I² ∝ exp(−16ρ²/D²); the code always uses exp(−8ρ²/D²), so the source is √2 too wide. | (a) Use cell-averaged values (Gauss quadrature per cell). (b) Pass `m` to the source builder and use exp(−8m(…)/D²) together with i0e(4m r²/D²). |
| m4 | `shared/grid.py:186-196` | `w` is clipped to ≤ 0.5, so the radial spacing jumps by a factor **3.17–3.23** at r_core = 1.2 D (dr 0.083 → 0.267 mm at nr = 128). The jump does not shrink with refinement (C⁰ kink). Measured effect: radial diffusion still converges at order 2.01 (L1); Poisson at 1.88–1.99. Risk remains for radial advection under space charge. | Use a smoothly blended map (e.g. geometric stretching matched to dr_core, or a tanh blend) and assert `stretch_ratio_max < 1.3`. |
| m5 | `shared/cathode.py:174-176`, `shared/grid.py:161-162` | `nr = 1` ("1D equivalent mode") spreads electrons uniformly over π R_max², so currents scale by (R_elec/R_max)² = **0.6400** (measured I_e(0): 6.41 × 10⁻⁷ vs 1.0014 × 10⁻⁶ A). `verification.py:276` uses `nr = 1` for Fig. 7. | For `nr == 1`, set the collector weight to 1 (1D semantics), or document it. |
| m6 | `cpu_version/solver.py:356-388` | `_compute_dt` omits the Robin sink rate (see M1) and the mixed-derivative D_rz bound; the diffusion bound uses 0.22/(D_zz/Δz² + D_rr/Δr²) only. | Add \|D_rz\|/(Δr Δz) to the diffusion rate and the Robin rate to the reaction rate. |
| m7 | `shared/config.py:312` | `use_imex_reactions` is never read anywhere (dead flag). The README advertises semi-implicit reactions. | Remove it, or implement it, e.g. a local exact exponential for the δ/σ ion-loss terms. |
| m8 | `cpu_version/numba_kernels.py:64-88` | The MUSCL slope ratio r = (n_m − n_mm)/(n_p − n_m) and the ½ face weight are not metric-weighted. Measured order on the z₀-refined axial grid (max ratio 1.16) is **1.83** vs 1.76 uniform (L1, N = 512), so the effect is small at the current stretching. | Keep, but add metric weights if stretching is increased. |
| m9 | `shared/config.py:173-281, 343-352` | `SwarmConfig` has no `validate()`; zero or negative velocities and coefficients are accepted (mobility = v/E₀, etc.). | Add `SwarmConfig.validate()` and call it from `SimulationConfig.validate()`. |
| m10 | `gui/app.py:483-532` | The GUI rebuilds `SimulationConfig` from widgets, dropping fields it does not expose (`DL/DT_nu`, `DL/DT_ns`, `dt_max_ns`, `snapshot_times_ns`, `beta_z_stretch`, `z_core_frac`, `n_core_override`, `poisson_update_interval`, `max_subcycle_ratio`; `output_samples` forced to 500). `flux_scheme` and `time_integrator` select boxes have no `index=` and reset to defaults after a preset load. The analytic overlay (`_plot_waveforms`) is drawn in transverse/hybrid mode, where the cathode-origin Raether/Brambring formulas do not apply, and uses Brambring for flux-coupled runs (M6). The Robin checkbox is active even in `ideal` mode, where it is ignored. | Start `live_cfg` from `copy.deepcopy(cfg)` and overwrite only the exposed fields. Set `index=` from `cfg`. Guard the overlay with `excitation_mode == "axial_cathode"` and `reaction_mode == "standard_drift"`. Disable the checkbox when it has no effect. |
| m11 | `packaging/installer_gui.py:98-115, 207-240, 47-81` | Shortcuts go to `%USERPROFILE%\Desktop`, which is not the visible desktop under OneDrive Known-Folder-Move (this repository itself lives in `OneDrive\Desktop`). Paths are embedded in single-quoted PowerShell strings, so an apostrophe in a user or folder name breaks the script, and errors are discarded (`stderr=DEVNULL`). `Uninstall_Simav3D.bat` runs `rmdir /s /q` on whatever `--install-dir` was given. Python 3.13/3.14 are accepted without checking that TF/Numba wheels exist for them. The docs name launchers (`simav3d.bat`, `uninstall.bat`, `launch_gpu_docker.bat`) and an offline `wheelhouse` mode that are not generated or implemented. | Resolve the desktop with `[Environment]::GetFolderPath('Desktop')`, pass paths as PowerShell arguments (`-ArgumentList`) instead of string interpolation, and log errors. Refuse install directories that are not empty or not created by the installer. Restrict Python to tested versions. Align the docs with the generated file names. |
| m12 | `cpu_version/solver.py:610-619` vs `cpu_version/tf_xla_solver.py:555` | Numba evaluates the laser rate pointwise at RK stage times (`dt_cur = 0`), TF uses the exact step-average from the CDF. Both are 2nd-order, but they are different schemes, and the docs claim exact CDF injection for both. | Use the same quadrature in both backends. |
| m13 | `shared/verification.py:48-84, 117-121` | `_extract_drift_velocity_midpoints` is ad hoc. Its 5 ns and 15 ns results are 1.2604 × 10⁷ and 1.2640 × 10⁷ cm/s (+0.83 %, +1.12 %), against the paper's 1.256 × 10⁷ (+0.48 %) and 1.242 × 10⁷ (−0.64 %, opposite sign). Neither is tested. | Use the paper's definition (half-maximum of the rising and falling edges) consistently, and test all three pulses. |
| m14 | `shared/circuit.py:381-399`, Manual Thm 1.1 step 4 | Shockley–Ramo with a sharp cut-off at R_elec is exact only for a guarded collector (uniform weighting field under the collector, zero outside). The 3D→2D equivalence still holds, because both share the same axisymmetric weighting field. | State the guard-ring assumption in the manual. Optionally compute the weighting field from a Laplace solve. |

### ENHANCEMENTS

| ID | Suggestion |
|---|---|
| E1 | `np.maximum(0, ·)` clipping is silent. Track the clipped carrier count per run in `metadata` (measured 0 for Figs. 2/3, see §3.6, so a hard assertion is cheap). |
| E2 | When space charge is off, estimate ΔE/E₀ ≈ e·N_ions/(ε₀ π (D/2)² E₀) after the run and warn above 2 %. The current symmetry badge can only fire with Poisson on. |
| E3 | Add the independent 1D reference used here (§3.5) to `shared/` as a verification oracle for drift-only cases (Figs. 4, 6, 7, 8, 9). |
| E4 | Multirate branch (`solver.py:536-557`): apply the same positivity safeguard on `rate_e` as `compute_reactions_2d`. |
| E5 | Store a run manifest (git hash, package versions, full config, backend) inside every NPZ/CSV export, for traceability of published curves. |

---

## 3. Independent verification experiments (measured numbers)

All files below are in `verification_results/audit_2026-12-04/`.

### 3.1 Laser source, constants and escape probability (`analytic_identities.txt`)
* ∫S_r 2πr dr = 1.0 (D = 2, 4, 8 mm, adaptive quadrature). Discrete Σ S̄_r A_i − 1 ≤ 2.2 × 10⁻¹⁶ for D = 1–30 mm (at D = 30 mm the captured fraction 0.99999999978 is renormalised to 1).
* ∫S_t dt = 1.0; `uv_laser_pulse_cdf` max error 2.2 × 10⁻¹⁶; **exact FWHM = 1.154942 T₀** (m1).
* (1/2π)∫exp(−8r² sin²θ/D²)dθ vs `i0e(4r²/D²)`: max abs error **7.2 × 10⁻¹⁶** over 0 ≤ r ≤ 10 D.
* hν(355 nm) = 3.49251 eV; 1.787111 × 10¹⁵ photons/mJ. m = 2 energy scaling is algebraically correct (2 mJ, E_ref = 1 mJ: N₀ ratio m2/m1 = 2.0).
* Default P_esc = 0.6442 (v_inj = 3.249 × 10⁵ m/s, v_e = 1.25 × 10⁵ m/s, R_c = 0.15).

### 3.2 Poisson solvers, manufactured solution (`poisson_mms_convergence.csv`)
φ = J₀(j₁,₁ r/R) sin(πz/d), Neumann at r = 0 and R, Dirichlet at z = 0, d; nr × nz from 16 × 32 to 128 × 256.

| grid | L∞ φ order (last step) | L∞ E_z order | L∞ E_r order | CPU vs TF max rel. diff |
|---|---|---|---|---|
| uniform z (DST-II + Thomas) | 1.88 | 1.88 | 1.99 | ≤ 1.8 × 10⁻¹² |
| z₀-refined z (radial eigenmodes + Thomas) | 1.88 | 1.88 | 1.99 | ≤ 1.8 × 10⁻¹² |

Signs of E_r and E_z are correct (errors converge to zero with the analytic signs); the Dirichlet ghost reflection and the M_r^{1/2} L_r M_r^{−1/2} symmetrisation are correct.

### 3.3 Transport order of accuracy (`transport_convergence_axial.csv`, `transport_convergence_radial.csv`)
Gaussian drift–diffusion with the production Numba kernels and SSPRK2, CFL 0.4.
* Axial, Pe_cell ≫ 2 (MUSCL regime), relative L1 order at N = 256 → 512: uniform **1.76**, z₀-refined **1.83**; pure Scharfetter–Gummel here: 0.73–0.79 (first order, as expected at high Pe).
* Axial, Pe_cell < 2 (SG regime): uniform **1.98**, refined **1.99**.
* Radial pure diffusion on the laser-aware grid (spacing jump 3.2 at r_core): order **2.01** (L1) / 1.99 (L∞); uniform r: 2.02. The `sg_muscl` switch at \|Pe\| = 2 causes one non-monotone step where the grid crosses Pe_cell = 2 (axial SG regime, N = 64 → 128: 3.66 % → 4.34 %); beyond it the order is 1.93–1.98.

### 3.4 Transverse laser: direct 3D (x, y) vs 2D axisymmetric (`transverse_3D_vs_2D_disk_fraction.csv`)
Fraction of carriers inside the collector (R_elec = 4 cm, R_max = 5 cm, D = 4 mm, D_T = 10⁶ cm²/s, 0–300 ns). The 2D value comes from the full Simav solver in `transverse_volume` mode (96 × 64, I_e·d/(e v_e N₀)); the 3D value comes from an independent Cartesian (x, y) diffusion solver with the chord initial condition and a circular zero-flux wall, at h = 0.4 and 0.2 mm (agreeing to 4.9 × 10⁻⁴).
* Max relative difference 2D vs 3D: **0.64 %**; at t = 0: 0.7975 vs 0.7999 (−0.32 %, discretisation of the chord source, m3a).
* Theorem 1.1 holds for the edge cases asked about: the reduction needs only axisymmetric boundaries and linearity, so `outer_radial_bc = "absorbing"`, R_elec < R_max and radial diffusion across r = R_elec all preserve it. It fails (as documented) with space charge, and — strictly — wherever the nonlinear positivity clip or safeguard acts, which was never the case in these runs (§3.6).

### 3.5 de Urquijo (2007) Figs. 6, 8 and 9(b) vs an independent 1D reference (`fig8_fig9b_simav_vs_reference.csv`, `fig8_fig9b_features_vs_paper.csv`, `ref1d/`)
The independent solver (MUSCL-van Leer + SSPRK2; run at N = 400/800/1600, peak currents converged to 0.2 %; the N = 800 curves are in `ref1d/`) was compared with Simav (Numba, nr = 4) on the paper's Dirac cases.

| case | Simav run | rel. RMS of I_tot vs reference | wall time | note |
|---|---|---|---|---|
| Fig. 9(b) α = 4.80, η = 3.96, δ = 40, t_end = 55 µs | nz = 200, multirate | **1.50 %** | 30 s | sub_M = 20 |
| | nz = 200, no multirate | 1.59 % | 266 s | splitting error of multirate: peak diff 0.11 % |
| | nz = 400, multirate | **0.55 %** | 556 s | converging |
| Fig. 8 α = η = 51, δ = 0.5, σ = 0 | nz = 200, multirate | **1.49 %** | 58 s | |
| | nz = 200, no multirate | 1.72 % | 141 s | |
| Fig. 6 α = η = 5.1 (analytic available) | nz = 250 | **0.225 %** vs analytic (ion current, t > 0.5 µs) | — | TF-XLA gives the same 0.225 % |

Against the published curves (values read off the PDF figure; arbitrary units, so only shape features are comparable):

| feature | reference / Simav | published (read-off, ±5 %) |
|---|---|---|
| Fig. 9(b): I_tot peak / I_p plateau | 1.79 | ≈ 1.80 |
| Fig. 9(b): I_e peak / I_p plateau | 1.22 | ≈ 1.25 |
| Fig. 9(b): time of I_tot peak | 2.5 µs | ≈ 2.6 µs |
| Fig. 9(b): I_p half-fall time | 37.3 µs | ≈ 37 µs |
| Fig. 8: time of I_tot half rise | 9.75 µs | ≈ 11.4 µs |
| Fig. 8: time of I_tot half fall | 40.6 µs | ≈ 42.0 µs |
| Fig. 8: I_n peak / I_tot maximum | 0.229 | ≈ 0.126 |
| Fig. 8: I_e peak (t > 1 µs) / I_tot maximum | 0.024 | ≈ 0.045 |
| Fig. 8: I_tot shape | rounded maximum at 18.6 µs, 77 % of maximum at 35 µs | flat top from ≈ 17 to ≈ 35 µs |

![Simav 3D vs independent 1D reference for Figs. 9(b) and 8](../verification_results/audit_2026-12-04/audit_fig9b_fig8_vs_reference.png)

*Figure A. Currents for the de Urquijo (2007) Fig. 9(b) (a) and Fig. 8 (b) presets, Dirac release, N₀ = 10⁶: Simav 3D (Numba, nr = 4, nz = 200, multirate) as solid lines, the independent 1D reference (N = 800) as dashed lines of the same colour. I_n = I_nu + I_ns.*

**Reading of the Fig. 8 result.** Simav and the independent solver agree to 1.5 %, so Simav solves the stated equations correctly. However, neither reproduces the published Fig. 8 shape from the caption parameters (α = η = 51 cm⁻¹, δ = 0.5 cm⁻¹, σ = 0, v_e = 2.2 × 10⁷, v_n = v_p = 6.3 × 10⁴ cm/s, d = 2 cm): the published curve has a flat top and a negative-ion hump about half as large relative to the total. Fig. 9(b), by contrast, matches the published shape on all four features. This points to a difference between the caption and the inputs actually used for the published Fig. 8 (or a plotting/normalisation detail), not to a Simav defect. **Action for the authors:** check the original Fortran input deck for Fig. 8 (δ, σ, v_n, number of cells) before using Fig. 8 as an acceptance benchmark. Until then, use the independent reference, not the published curve, as the Fig. 8 oracle.

### 3.6 Positivity and the flux-coupled reaction projection (`positivity_clipping_audit.csv`)
Instrumented runs (every `np.maximum(0, ·)` call recorded, 16 000 calls per run) for Fig. 2 (Dirac, D_L = 10⁴), Fig. 3 (5 ns, D_L = 5 × 10⁴) and a Dirac variant with D_L = 5 × 10⁴, both reaction modes: **clipped carriers = 0**, **cells with negative ionisation rate = 0**. With Pe_gap = v_e d/D_L ≥ 500, Γ_e·(−Ê) never turns negative at the paper's parameters. The safeguard in `compute_reactions_2d` is therefore inactive here. It becomes relevant only at Pe_gap of order 1 (low pressure or high D_L), where a negative Γ_e would produce negative ionisation — E4 and E1 make that visible.

### 3.7 Paper Eq. (1) consistency (hand algebra, checked by substitution)
Printed: ∂ₜρₑ = Dₑρₑ'' − [vₑ − (α−η)Dₑ]ρₑ' + (α−η)vₑρₑ + δΓ_nu. Conservative (consistent with Eqs. 2–4, the charge-neutral sources, and the FD Eq. 8): ∂ₜρₑ = −Γₑ' + (α−η)Γₑ + δΓ_nu with Γ = vρ − Dρ'. Difference (printed − conservative) = **+2(α−η)Dₑ ∂ρₑ/∂x**. The code (`compute_reactions_2d`, mode 0) implements the conservative form, so the code is right and the printed equation has a sign typo. Consequence for verification: in flux-coupled mode the swarm centroid moves at vₑ + (α−η)D_L, a +0.64 % shift for Fig. 3 (see M6).

### 3.8 Circuit, Sato and space-charge checks (`robin_pesc_double_counting.csv`, `space_charge_backend_parity.csv`, `fig5_anode_bc_comparison.csv`, `fig6_numba_vs_tfxla.csv`)
* RC filter: step response vs 1 − e^{−t/τ} max error 4.2 × 10⁻¹⁶; charge balance ∫I_meas + τ I_meas(end) vs ∫I_Sato: −1.5 × 10⁻⁴ (step) and −4.8 × 10⁻⁵ (Fig. 1a). τ_RC = 0.861 ns for R = 50 Ω, C_stray = 15 pF, R_elec = 4 cm, d = 2 cm.
* Sato face-flux quadrature: the weights ½(Δz_j + Δz_{j+1}) for interior faces and ½Δz for boundary faces equal the time derivative of the discrete dipole moment, so the integral is exact on uniform and z₀-refined grids. Confirmed by I_e(0) = 1.0014 × 10⁻⁶ A = Raether value for the Dirac cell (measured here); the repository's own report gives ∫I dt = e N₀ to 5.7 × 10⁻⁵ (its test passes).
* Repository test suite: **19 / 19 pass** (541 s) with `PYTHONPATH=.`.
* Robin / P_esc: see M1. Space-charge parity: see M2. Fig. 5 anode BC: see M4.

---

## 4. Prioritised action plan (minimal patches before fitting ICF-UNAM data or publishing)

Each patch has an acceptance test that must pass before the next one.

**P1 — C1 (TF ionic phase).** In `tf_xla_solver.py`, when `ionic_phase` becomes true: `ne = tf.zeros_like(ne)`, then call a new `@tf.function(jit_compile=True) _step_ions_xla(nnu, nns, np_i, dt)` that transports only p/nu/ns (and applies σ, δ only if enabled). Add a finite check on `Ie..Ip` each sample.
*Accept:* Fig. 4 preset with `DL_e_cm2s = 1e4` on `tf_xla_cpu` gives ion-current relative RMS < 10⁻³ vs Numba, and all values finite.

**P2 — M1 (Robin double count).** Introduce `back_diffusion_model = "robin"` (P_esc = 1 + sink). Make `validate()` reject `thomson_loeb` with `enable_robin_sink=True`. Add the sink rate to `_compute_dt` (Numba and TF).
*Accept:* collected/N₀ for α = η = 0 equals P_esc (Thomson–Loeb) or the Robin-only value. The Robin-only result changes < 0.1 % between CFL 0.4 and 0.05 for v_e = 1.8 × 10⁶ cm/s.

**P3 — M3 (CLI mesh override).** `p_run.add_argument("--nr", type=int, default=None)` (same for `--nz`). Call `load_preset_by_name(args.preset, **({} if args.nr is None else {"nr": args.nr}), ...)` and override `cfg.mesh` only when given.
*Accept:* `run --preset deUrquijo2007_Fig4_IonDrift` reports 16 × 200; a GUI-exported JSON reproduces the GUI waveform.

**P4 — M4 (ion anode BC + Fig. 5 reference).** Add `positive_ion_anode_bc` (default as decided by the lab; recommendation: `"absorbing"` for a metal anode). Fix `positive_ion_diffusion_analytical` (docstring + D·n(d) term), or replace it by a converged 1D FV reference. Verify Fig. 5 from t = 0, not only for t > 500 ns.
*Accept:* Fig. 5 relative RMS < 0.5 % vs the reference matching the chosen BC, including I(0⁺).

**P5 — M2 (TF space-charge parity).** Port D_rz terms and face-tensor rotation to TF; solve Poisson per RK stage; honour or reject `ssprk3` and `poisson_update_interval`; use `min_dz`.
*Accept:* the space-charge parity test (this audit's `space_charge_backend_parity.csv` setup: SF6 50 Torr, N₀ = 3 × 10⁸, 24 × 128, both swarm-scaling modes) gives Numba vs TF relative RMS < 10⁻³.

**P6 — M6/M8 (verification that cannot hide bugs).** Compare flux-coupled runs against a flux-coupled reference; add Figs. 3 (three D_L), 8 and 9(b) using the independent 1D reference (E3); replace the Poisson self-residual by the manufactured-solution test of §3.2 with an order assertion ≥ 1.8; add a TF test with D_L,e > 0 that crosses into the ionic phase; add a CLI round-trip test. Note the Eq. (1) typo in `docs/ICF_UNAM_TRT2D_Manual.tex`.

**P7 — M7 (reproducibility).** Lock files per edition; pin `numpy/numba/scipy/tensorflow`; `pythonpath` in `pyproject.toml`; pin NumPy in `Dockerfile.gpu` to TF 2.18's supported range; record versions in each result (E5).

**P8 — M5, M9 and the minors.** Batch-sweep validation; cited gas tables; m1–m14 as listed. For experimental fitting specifically, m1 (FWHM), m2 (v_th convention) and m3b (m = 2 profile) change fitted parameters and should precede any fit.

---

## 5. Verification checklist — items verified correct (no change needed)

- [x] Electrode polarity: φ(r,0) = 0, φ(r,d) = V_app > 0, E_z = −V/d < 0 (`poisson_cpu.py:112-113`); electron and negative-ion velocities +z, positive ions −z in all backends.
- [x] Cylindrical FV divergence (1/r)∂(rΓ_r)/∂r + ∂Γ_z/∂z with exact annular volumes r_i Δr_i = (r²_{i+½} − r²_{i−½})/2 (`numba_kernels.py:262-284`).
- [x] Anisotropic tensor D = D_T I + (D_L − D_T) ÊÊ and its Γ_z/Γ_r cross terms in the Numba kernels (`numba_kernels.py:201-257, 350-421`).
- [x] Reaction sources are charge-neutral and match Eqs. (2)–(4) and the conservative form of Eq. (1) in 1D uniform field (projection Γ·(−Ê) = Γ_z) (§3.7).
- [x] No negative fluxes or clipping at the paper's parameters (§3.6).
- [x] S_r(r) normalisation and discrete N₀ invariance vs D (§3.1); the repository's own verification report gives Sato invariance D = 4 vs 8 mm of 2.2 × 10⁻⁵ (not recomputed here; its test passes).
- [x] Eq. (7) pulse normalisation and exact CDF (§3.1). (The FWHM constant is m1.)
- [x] Bessel chord identity and overflow-free `i0e` (§3.1).
- [x] Theorem 1.1 (3D→2D) for the space-charge-free regime, including absorbing outer wall and R_elec < R_max (§3.4).
- [x] 355 nm photon energy and photons per mJ; m = 1/m = 2 energy scaling (§3.1).
- [x] Charge-neutral volume pair creation +S_vol into n_e and n_p (`solver.py:337-346`).
- [x] Sato/Shockley–Ramo face-flux quadrature exact on uniform and refined z, including boundary cells and the Dirac cell (§3.8).
- [x] C_chamber = ε₀πR_elec²/d, τ_RC, exponential RC integrator, charge balance (§3.8).
- [x] Poisson CPU (DST-II/DST-I) and stretched-z eigenmode solvers: 2nd-order convergence, Dirichlet/Neumann BCs, symmetric radial operator, E-field signs; TF Poisson = CPU to 10⁻¹² (§3.2).
- [x] GPU FFT-based orthogonal DST-II/IDST-II matches SciPy (via the CPU/TF parity above).
- [x] Transport order: MUSCL ≈ 1.8, SG ≈ 2.0, radial diffusion 2.0 on the production stretched grids (§3.3).
- [x] Multi-rate ion sub-cycling: ≤ 0.2 % effect on Figs. 8/9(b), 2.4–8.9× faster (§3.5); its guard conditions (`can_subcycle_ions`) correctly exclude space charge, γ_i > 0 and ion diffusion.
- [x] Numba ionic-phase switch: correct (zeros n_e, guarded by δ = 0 and γ_i = 0).
- [x] Figs. 1, 2 and 4: the repository's own benchmarks were rerun here and pass (part of the 19/19). Fig. 5 (t > 0.5 µs, zero-flux anode): 0.13 % vs an independent reference. Figs. 6, 8, 9(b): 0.2–1.5 % vs analytic or independent references; the 9(b) shape matches the published curve. Fig. 8 matches the reference but not the published shape (§3.5, open question for the authors).
- [x] Every numerical parameter in `get_deurquijo_2007_presets()` matches the captions of Figs. 1, 2, 4–9 (α, η, δ, σ, v_e, v_n, v_p, p, d = 2 cm, ionic D_L = 3.8 × 10³ cm²/s, E/N). Fig. 3: caption says "as in Fig. 2"; the figure legend gives D_L = 2 × 10³, 5 × 10⁴ and 0; the preset covers only 5 × 10⁴ (M6c).
- [x] TF-XLA equals Numba without space charge and without electron diffusion in the ionic phase: Fig. 6 identical peak current (relative difference < 10⁻¹⁵), Fig. 4 ion-current relative RMS 2.8 × 10⁻⁵.
- [x] float64 throughout (no float32 leaks found in TF: all constants built with `tf.float64`, the DST uses `complex128`).
- [x] Unit conversions cm↔m, ns↔s, pF↔F, mJ/µJ, Torr↔Pa, Td↔V m² (`constants.py`, `config.py`, `gui/app.py:375-379`).
- [x] Hardware guardrails Green/Amber/Red thresholds as documented.

---

## 6. Antigravity task prompt (copy-paste)

```
You are working in the Simav 3D repository. Read docs/SIMAV3D_AUDIT_REPORT_2026-12-04.md first.
Implement patches P1 to P7 of Section 4 in order, one commit per patch. Rules:
- Do not change physics outside the patch being implemented.
- For each patch, first add the acceptance test listed under it to tests/ (it must fail on the
  current code), then fix the code until it passes, then run the whole suite with
  `python -m pytest -q` (pythonpath configured in pyproject.toml as part of P7, or PYTHONPATH=. before).
- Keep Numba as the reference backend; TF-XLA must match it (relative RMS < 1e-3) on the same configs.
- Where the report says "decide" (P4 anode BC, m2 thermal-speed convention), stop and ask the user;
  do not choose silently.
- After all patches, regenerate verification_results/ with `python simav3d.py verify` and update
  docs/ICF_UNAM_TRT2D_Manual.tex: note the Eq. (1) sign typo, the guard-ring assumption, and the
  Robin/P_esc model choice.
Report back a table: patch ID, files changed, test added, test result.
```
