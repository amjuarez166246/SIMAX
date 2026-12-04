# SIMAV_AXISIMETRICO (formerly Simav 3D) — Audit Remediation & Upgrade Progress / Progreso de Correcciones de Auditoría

This bilingual log tracks every step of Phases A, B, and C from `docs/ANTIGRAVITY_TASKS.md` and `docs/SIMAV3D_AUDIT_REPORT_2026-12-04.md`.

## Progress Log / Registro de avance

| Date / Fecha | ID | Files changed / Archivos modificados | Test added / Prueba agregada | Result / Resultado |
|---|---|---|---|---|
| 2026-12-04 | Phase 0 | `.gitignore`, `docs/AUDIT_PROGRESS.md` | — | Baseline git repository initialized |
| 2026-12-04 | A1 (P1/C1) | `cpu_version/tf_xla_solver.py`, `tests/test_gpu_and_batch.py` | `test_p1_tf_xla_ionic_phase_with_electron_diffusion` | PASS (20/20 suite green; TF vs Numba < 1e-3 RMS, all finite) |
| 2026-12-04 | A2 (P2/M1, m6-robin) | `shared/config.py`, `shared/cathode.py`, `cpu_version/solver.py`, `cpu_version/tf_xla_solver.py`, `tests/test_physics_core.py` | `test_p2_robin_vs_thomson_loeb_no_double_counting` | PASS (21/21 suite green; Robin CFL diff 1.9e-5 < 1e-3) |
| 2026-12-04 | A3 (P3/M3) | `simav3d.py`, `shared/swarm_presets.py`, `tests/test_cli.py` | `test_p3_cli_preserves_preset_mesh_and_json_roundtrip` | PASS (22/22 suite green; Fig. 4 uses 16x200; JSON round-trip exact) |

## Active Step Implementation Plans / Planes de implementación

- **A1 (P1 / C1):** Add failing test in `tests/test_gpu_and_batch.py` running `deUrquijo2007_Fig4_IonDrift` with `DL_e_cm2s = 1e4` on `tf_xla_cpu` vs `numba_cpu` (assert all currents finite and ion-current relative RMS `< 1e-3`). Then in `cpu_version/tf_xla_solver.py`, zero `ne` upon entering `ionic_phase`, add `@tf.function(jit_compile=True) _step_ions_xla` (and SC equivalent) transporting only `p/nu/ns` with optional `sigma` reaction, respect `dt_max_ns` and `sigma` in `dt_i_base`, and raise `FloatingPointError` if any sampled current is non-finite.
- **A2 (P2 / M1, m6-robin):** Add failing test `test_p2_robin_vs_thomson_loeb_no_double_counting` in `tests/test_physics_core.py`. Then add `back_diffusion_model="robin"` (`P_esc=1` + Robin sink), reject `thomson_loeb` + `enable_robin_sink=True` in `LaserCathodeConfig.validate()`, update `shared/cathode.py`, and include the Robin sink rate `0.25 * v_th * (1 - R_c) / dz_arr[0]` in `_compute_dt` in both `cpu_version/solver.py` and `cpu_version/tf_xla_solver.py`.
- **A3 (P3 / M3):** Add failing CLI acceptance tests in `tests/test_cli.py` checking that `run --preset deUrquijo2007_Fig4_IonDrift` uses `16x200` and that a JSON config round-trip reproduces the exact waveform. Then set `--nr`, `--nz`, and `--backend` defaults to `None` in `simav3d.py` and make `load_preset_by_name` preserve each preset's native mesh when `nr`/`nz` are `None`.

## Pending User Decisions & Follow-ups / Pendientes para el usuario

- **M9 (Gas swarm tables):** Keep numerical values unchanged; tables are marked `source="unverified"` and out-of-range `E/N` warnings are emitted. User to select cited LXCat/literature sources and update values later.
- **Fig. 8 (de Urquijo 2007):** Uses `independent_reference_1d.py` as oracle. User to check original Fortran input deck for Fig. 8 (`delta`, `sigma`, `v_n`, cell count) before adopting the published figure as an acceptance benchmark.
- **Project folder rename:** After closing Antigravity, user to rename `...\OneDrive\Desktop\Simav 3D` to `SIMAV_AXISIMETRICO`.
