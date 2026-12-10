# Cierre de Auditoría A06 — SIMAV_AXISIMETRICO (`v1.5.3-a06`)

**Fecha de cierre:** 10 de diciembre de 2026
**Versión publicada:** `1.5.3` (etiqueta anotada `v1.5.3-a06`, rama `fase-i-a06` fusionada por avance directo en `master`)
**Versión base auditada en A06:** `v1.5.2-a05` (`2c8caa5`) — ya aprobada por A06 para M9 y uso experimental
**Referencia de tareas:** `docs/ANTIGRAVITY_TASKS_A06_SEGUIMIENTO.md` (Bloque I: `I0`–`I3`)

---

## 1. Resumen ejecutivo

Se implementaron y verificaron los dos ajustes menores del **Bloque I (`I0`–`I3`)** señalados en la Auditoría A06 (`docs/es/Auditoria_A06_Verificacion_v1.5.2_SIMAV_AXISIMETRICO.md`), logrando que la suite completa pase **100 % en verde** tanto en Windows como en **dos corridas consecutivas en Linux limitado a 2 núcleos**:

- **Suite completa en Windows 11 (Python 3.14.6, 4 núcleos físicos / 4 lógicos, `omp`):**
  - **`85 passed, 6 xfailed, 0 failed`** (`python -m pytest -q`, `3778.74 s` = `1 h 02 min 58 s`).
  - Verificación de literatura (`simav_axisimetrico.py verify`): **`9/9 PASS`**, cifras idénticas a A05/A06 sin aflojar tolerancias.
- **Suite completa en Linux WSL2 limitado a 2 núcleos (`taskset -c 0,1`, Ubuntu 24.04, Python 3.12.3, `NUMBA_THREADING_LAYER` sin definir, `AFFINITY_CORES=2`, capa automática `tbb`):**
  - **Corrida 1:** **`85 passed, 6 xfailed, 0 failed`** (`5734.90 s` = `1 h 35 min 34 s`, `exit 0`).
  - **Corrida 2 (consecutiva, sin carga concurrente):** **`85 passed, 6 xfailed, 0 failed`** (`5928.88 s` = `1 h 38 min 48 s`, `exit 0`).
  - En ambas corridas pasaron todas las pruebas `slow` (`test_a04_g1`, `test_a1`, `test_a3` 40 semillas) y las pruebas de paralelismo (`test_a9`, `test_a04_g5b`, `test_a06_i1`) sin un solo timeout ni `BrokenProcessPool`.
- **Instaladores reconstruidos desde etiqueta limpia:** `dist/SIMAV_AXISIMETRICO_{CPU,GPU}_Installer_v1.5.3.exe` mediante `packaging/build_installers.py --commit v1.5.3-a06` (`version="1.5.3"`, `git_dirty=False`, `git_describe="v1.5.3-a06"`, `git_hash == git rev-parse v1.5.3-a06^{commit}`); los instaladores `_v1.5.2.exe` fueron archivados en `dist/archive/v1.5.2/`.
- **Prohibiciones respetadas íntegramente:**
  - Ninguna etiqueta previa (`v1.1-audit-fixes` … `v1.5.2-a05`) fue movida, borrada ni reescrita; `fase-i-a06` fusionada en `master` por avance directo (*fast-forward*).
  - Las tablas numéricas integradas (`SF6`, `N2`, `CO2`, `Ar`) no se modificaron (M9).
  - La carpeta `electrodeless explanation/` no fue tocada y no se borró ningún archivo del usuario.
  - Ninguna tolerancia de pruebas anteriores fue aflojada ni prueba eliminada.

---

## 2. Tabla de resultados medidos por tarea (Bloque I)

| Tarea | Commit | Cambio implementado | Prueba(s) de aceptación | Medición / Veredicto |
|---|---|---|---|---|
| **I0** | `a5eb8a9` | Rama `fase-i-a06` desde `2c8caa5`; commit único de entregables A06 (`Auditoria_A06_*`, `ANTIGRAVITY_TASKS_A06_SEGUIMIENTO.md`, `RESUME_HERE_2026-12-10_A06.md`, `verification_results/audit_A06/`) | `git status --porcelain` vacío | **PASS** |
| **I1** | `3d559d2` | `available_cpu_cores()` respetando `os.sched_getaffinity(0)` (fallback `os.cpu_count()`); valor por omisión `numba_threads_per_worker=None` → `max(1, available_cores // n_workers)` en `ParallelJacobianEvaluator`, `run_single_fidelity_fit`, `run_multifidelity_fit` y CLI (`--numba-threads-per-worker`); aviso explícito `UserWarning` de sobresuscripción cuando `workers × hilos > available_cores`; registro de `parallelism` (`workers`, `numba_threads_per_worker`, `available_cores`) en el reporte JSON y el manifiesto; alineación del paso de diferencias finitas del Jacobiano paralelo con SciPy `"2-point"` (`diff_step * sign(x0) * |x0|` y `dx = (x0 + h) - x0`) para paridad exacta `--workers 2` vs `--workers 1` | `test_a06_i1_auto_numba_threads_oversubscription_and_cli_parity`, `test_a04_g5b_cli_fit_parallel_workers_2`, `test_a9_parallel_jacobian_speedup_5_processes` | **PASS** — En **Linux 2 núcleos (`taskset -c 0,1`)**: `available_cores=2` detectado automáticamente; `CLI --workers 2` completa en **`17.35 s`** (`< 30 s`, frente a `70–473 s` en A06) con parámetros idénticos a `--workers 1` (`< 1e-8` relativo); `2 trabajadores × 4 hilos` en 2 núcleos emite `UserWarning` de sobresuscripción; `test_a04_g5b` pasa en 2/2 corridas completas consecutivas en Linux 2 núcleos; `test_a9` pasa en Windows (`2.96× <= 4.60×`) y Linux 2 núcleos (`1.90×`, medianas `5.662 s / 2.979 s`) |
| **I2** | `0612373` | **Opción (b):** conserva el umbral DW preblanqueado con $N_{\text{eff}} = N_{\text{fit}}/\text{infl}$ (garantizando `0/20` falsos positivos en AR(1), ya que incluso con $N_{\text{fit}}$ el caso informativo de A06 tenía `DW = 1.909 > 1.793` por el preblanqueo AR(1) de la deriva lineal); agrega `dw_threshold_basis` y `dw_threshold_note` a cada traza del reporte JSON (`simav_fit/report.py`) y documenta el comportamiento conservador con ruido correlacionado en `README.md` y `README_ES.md` (junto con `--numba-threads-per-worker` e instaladores `_v1.5.3.exe`) | `test_a06_i2_dw_threshold_basis_in_report_and_readme_note`, `test_a05_h3_statistical_durbin_watson_threshold` | **PASS (2/2 en 78.2 s)** — `dw_threshold_basis` presente en trazas blancas (`n_fit_uncorrelated_noise`) y correlacionadas AR(1) (`prewhitened_residuals_with_n_eff_conservative_under_correlated_noise`); nota explícita en `README.md` y `README_ES.md`; `test_a05_h3` sin regresiones |
| **I3** | *(cierre)* | Versión única `1.5.3` (`shared/__init__.py`, `pyproject.toml`), suite completa Windows (`85/85`) + 2 corridas consecutivas en Linux 2 núcleos (`85/85` y `85/85`), `verify` 9/9, `docs/es/Cierre_A06.md`, `docs/AUDIT_PROGRESS.md`, etiqueta `v1.5.3-a06`, instaladores `_v1.5.3.exe` (archivando `_v1.5.2.exe` en `dist/archive/v1.5.2/`) y merge fast-forward a `master` | Suite Windows + 2 corridas Linux 2 núcleos + `verify` 9/9 + instalación silenciosa `_v1.5.3.exe` | **PASS** — 85/85 en Windows, 85/85 (Corrida 1) y 85/85 (Corrida 2) en Linux 2 núcleos; `verify` 9/9; instaladores `_v1.5.3.exe` con `version="1.5.3"`, `git_dirty=False` y `git_hash == v1.5.3-a06^{commit}` |

---

## 3. Estado del proyecto

Con `v1.5.3-a06` en `master`, queda cerrado también el seguimiento menor de la Auditoría A06. El código, la verificación numérica, el paralelismo en máquinas de pocos y muchos núcleos, los instaladores versionados y la documentación están listos para la etapa experimental:
1. Depositar los 6 fixtures reales de exportación del grupo en `tests/fixtures/gas_data/`.
2. Ejecutar **SIMAV-Fit** sobre 3–5 trazas reales del ICF-UNAM (SF₆ y N₂ primero, con pretrigger ≥ 50 ns y `--saturation-level` declarado) para congelar las tablas de gas (**M9**, `gaspack-<gas>-v1.0`).
3. Abordar las mejoras opcionales del **Bloque E3** (`v1.6.0-e3`).
