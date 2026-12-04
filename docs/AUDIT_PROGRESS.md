# SIMAV_AXISIMETRICO (formerly Simav 3D) — Audit Remediation & Upgrade Progress / Progreso de Correcciones de Auditoría

This bilingual log tracks every step of Phases A, B, and C from `docs/ANTIGRAVITY_TASKS.md` and `docs/SIMAV3D_AUDIT_REPORT_2026-12-04.md`.

## Progress Log / Registro de avance

| Date / Fecha | ID | Files changed / Archivos modificados | Test added / Prueba agregada | Result / Resultado |
|---|---|---|---|---|
| 2026-12-04 | Phase 0 | `.gitignore`, `docs/AUDIT_PROGRESS.md` | — | Baseline git repository initialized |
| 2026-12-04 | A1 (P1/C1) | `cpu_version/tf_xla_solver.py`, `tests/test_gpu_and_batch.py` | `test_p1_tf_xla_ionic_phase_with_electron_diffusion` | PASS (20/20 suite green; TF vs Numba < 1e-3 RMS, all finite) |
| 2026-12-04 | A2 (P2/M1, m6-robin) | `shared/config.py`, `shared/cathode.py`, `cpu_version/solver.py`, `cpu_version/tf_xla_solver.py`, `tests/test_physics_core.py` | `test_p2_robin_vs_thomson_loeb_no_double_counting` | PASS (21/21 suite green; Robin CFL diff 1.9e-5 < 1e-3) |
| 2026-12-04 | A3 (P3/M3) | `simav3d.py`, `shared/swarm_presets.py`, `tests/test_cli.py` | `test_p3_cli_preserves_preset_mesh_and_json_roundtrip` | PASS (22/22 suite green; Fig. 4 uses 16x200; JSON round-trip exact) |
| 2026-12-04 | A4 (P4/M4) | `shared/config.py`, `cpu_version/solver.py`, `cpu_version/tf_xla_solver.py`, `gpu_version/batch_sweep.py`, `shared/analytical.py`, `shared/verification.py`, `tests/test_physics_core.py` | `test_p4_positive_ion_anode_bc_and_fig5_reference` | PASS (23/23 suite green; default absorbing, zero_flux selectable; Fig. 5 RMS 0.45%/0.49% from t=0) |
| 2026-12-04 | A5 (P7/M7, E5) | `pyproject.toml`, `requirements-cpu.txt`, `requirements-gpu.txt`, `requirements-cpu.lock`, `requirements-gpu.lock`, `environment-cpu.yml`, `environment-gpu.yml`, `Dockerfile.gpu`, `shared/manifest.py`, `cpu_version/solver.py`, `cpu_version/tf_xla_solver.py`, `gpu_version/batch_sweep.py`, `simav3d.py`, `gui/app.py`, `shared/verification.py`, `tests/test_reproducibility.py` | `test_p7_pytest_collect_without_pythonpath`, `test_p7_lock_files_and_dockerfile_gpu_numpy_pin`, `test_p7_e5_run_manifest_in_result_and_exports` | PASS (26/26 suite green without PYTHONPATH) |

## Active Step Implementation Plans / Planes de implementación

- **A1 (P1 / C1):** Add failing test in `tests/test_gpu_and_batch.py` running `deUrquijo2007_Fig4_IonDrift` with `DL_e_cm2s = 1e4` on `tf_xla_cpu` vs `numba_cpu` (assert all currents finite and ion-current relative RMS `< 1e-3`). Then in `cpu_version/tf_xla_solver.py`, zero `ne` upon entering `ionic_phase`, add `@tf.function(jit_compile=True) _step_ions_xla` (and SC equivalent) transporting only `p/nu/ns` with optional `sigma` reaction, respect `dt_max_ns` and `sigma` in `dt_i_base`, and raise `FloatingPointError` if any sampled current is non-finite.
- **A2 (P2 / M1, m6-robin):** Add failing test `test_p2_robin_vs_thomson_loeb_no_double_counting` in `tests/test_physics_core.py`. Then add `back_diffusion_model="robin"` (`P_esc=1` + Robin sink), reject `thomson_loeb` + `enable_robin_sink=True` in `LaserCathodeConfig.validate()`, update `shared/cathode.py`, and include the Robin sink rate `0.25 * v_th * (1 - R_c) / dz_arr[0]` in `_compute_dt` in both `cpu_version/solver.py` and `cpu_version/tf_xla_solver.py`.
- **A3 (P3 / M3):** Add failing CLI acceptance tests in `tests/test_cli.py` checking that `run --preset deUrquijo2007_Fig4_IonDrift` uses `16x200` and that a JSON config round-trip reproduces the exact waveform. Then set `--nr`, `--nz`, and `--backend` defaults to `None` in `simav3d.py` and make `load_preset_by_name` preserve each preset's native mesh when `nr`/`nz` are `None`.
- **A4 (P4 / M4):** Add failing acceptance test `test_p4_positive_ion_anode_bc_and_fig5_reference` in `tests/test_physics_core.py`. Then add `MeshConfig.positive_ion_anode_bc: Literal["absorbing", "zero_flux"] = "absorbing"` (per user decision), wire it through Numba (`cpu_version/solver.py`), TF-XLA (`cpu_version/tf_xla_solver.py`), and batch sweep (`gpu_version/batch_sweep.py`), replace `positive_ion_diffusion_analytical` in `shared/analytical.py` with a converged 1D Crank–Nicolson FV reference supporting both `"absorbing"` and `"zero_flux"` (including `I(0+)` and optional finite `ve_ms`), and update `shared/verification.py` to verify Fig. 5 from `t = 0` with `< 0.5%` RMS.
- **A5 (P7 / M7, E5):** Add failing test `tests/test_reproducibility.py`. Then add `[tool.pytest.ini_options] pythonpath = ["."]` to `pyproject.toml`, generate `requirements-cpu.lock` and `requirements-gpu.lock` pinned to the tested set, pin core dependencies in `requirements-*.txt`, `environment-*.yml`, and `Dockerfile.gpu` (NumPy `<2.1` compatible with TF 2.18), add `shared/manifest.py` with `build_run_manifest` and `trapezoid_compat` (NumPy 1.26/2.x), and attach run manifests to `SimulationResult.metadata`, CLI `.npz`, and GUI `.csv`/`.npz` exports.

## Pending User Decisions & Follow-ups / Pendientes para el usuario

- **M9 (Gas swarm tables):** Keep numerical values unchanged; tables are marked `source="unverified"` and out-of-range `E/N` warnings are emitted. User to select cited LXCat/literature sources and update values later.
- **Fig. 8 (de Urquijo 2007):** Uses `independent_reference_1d.py` as oracle. User to check original Fortran input deck for Fig. 8 (`delta`, `sigma`, `v_n`, cell count) before adopting the published figure as an acceptance benchmark.
- **Project folder rename:** After closing Antigravity, user to rename `...\OneDrive\Desktop\Simav 3D` to `SIMAV_AXISIMETRICO`.
