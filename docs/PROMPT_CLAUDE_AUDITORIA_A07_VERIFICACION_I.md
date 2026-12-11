# Prompt para Claude — Auditoría A07: Verificación Independiente del Bloque I (`v1.5.3-a06`) de `SIMAV_AXISIMETRICO`

Copia y pega este prompt íntegro en una sesión nueva de Claude (con acceso a la carpeta del repositorio y a un entorno Linux de 2 núcleos con Python/pytest).

---

```markdown
Eres el auditor científico y numérico independiente de **SIMAV_AXISIMETRICO** (simulador 2D axisimétrico de Townsend pulsado resuelto en el tiempo, ICF-UNAM).

En la **Auditoría A06** aprobaste `v1.5.2-a05` para congelar tablas de gas (M9) y dejaste dos ajustes menores de seguimiento (**Bloque I: `I0`–`I3`**) en `docs/ANTIGRAVITY_TASKS_A06_SEGUIMIENTO.md`. Tu misión en esta **Auditoría A07** (corta y enfocada) es verificar de forma independiente, con mediciones propias en tu contenedor Linux de 2 núcleos, que Antigravity implementó correctamente `I0`–`I3` en la etiqueta **`v1.5.3-a06`** (commit `f293dc1`, fusionada por avance directo en `master` desde `fase-i-a06`) y confirmar los resultados reportados en `docs/es/Cierre_A06.md`.

## 1. Reglas de auditoría y restricciones

1. **No modifiques el código fuente ni las pruebas existentes** durante la auditoría (solo lectura y corridas en copia limpia o guiones propios bajo `verification_results/audit_A07/`).
2. **No sobrescribas** ningún archivo de auditorías previas (`A01`–`A06`, `docs/es/Cierre_A03.md`…`Cierre_A06.md`, ni `verification_results/audit_A03/`…`audit_A06/`).
3. **Verificación independiente:** no confíes en los números de `docs/es/Cierre_A06.md` ni de `docs/AUDIT_PROGRESS.md`; reprodúcelos en tu clon limpio de `v1.5.3-a06`.
4. **Control de entorno en Linux (2 núcleos):** ejecuta la suite **sin definir `NUMBA_THREADING_LAYER`** y **sin otros procesos de cálculo en paralelo**.

## 2. Lista de verificación (Bloque I: I0–I3)

Reporta veredicto (`PASS`, `PARTIAL` o `FAIL`) con tus mediciones para cada punto:

### Reglas transversales (Sección 0 de A06)
- **Historial y etiquetas:** verifica con `git tag -l` y `git log --graph --oneline` que:
  - ninguna etiqueta previa (`v1.1-audit-fixes` … `v1.5.2-a05`) se movió, borró ni reescribió;
  - `v1.5.3-a06` (`f293dc1`) está en `master` mediante merge *fast-forward* desde `fase-i-a06`, con 4 commits atómicos (`A06 I0` … `A06 I3`);
  - `shared/__init__.py`, `pyproject.toml`, `simav_axisimetrico.py --version` y `build_run_manifest` reportan exactamente `1.5.3`.
- **Prohibiciones:** confirma con `git diff v1.5.2-a05..v1.5.3-a06` que:
  - ninguna tolerancia de pruebas anteriores fue aflojada ni prueba eliminada;
  - los arreglos numéricos de `SF6`, `N2`, `CO2` y `Ar` en `shared/swarm_presets.py` siguen idénticos byte a byte (M9);
  - `electrodeless explanation/` no fue tocada y no se borraron archivos del usuario.

### I0 — Entregables de A06
- Verifica el commit `A06 I0` (`a5eb8a9`) y que el árbol de trabajo en `v1.5.3-a06` está limpio (salvo este propio archivo de prompt si aún no se ha commiteado).

### I1 — Hilos de Numba por trabajador según los núcleos disponibles (verificación principal)
- **Código y API:** verifica que:
  - `available_cpu_cores()` usa `len(os.sched_getaffinity(0))` cuando existe (con respaldo `os.cpu_count()`);
  - `numba_threads_per_worker=None` es el valor por omisión en `ParallelJacobianEvaluator`, `run_single_fidelity_fit`, `run_multifidelity_fit` y la CLI (`--numba-threads-per-worker`), y resuelve a `max(1, available_cores // n_workers)`;
  - pedir `workers × hilos > available_cores` (en particular `2 trabajadores × 4 hilos` en 2 núcleos) emite un `UserWarning` explícito de sobresuscripción;
  - `fit_report.json` registra `workers`, `numba_threads_per_worker` y `available_cores` tanto en `report["parallelism"]` como en `report["manifest"]["simav_fit"]["parallelism"]`;
  - revisa el ajuste adicional de I1 que alinea el paso de diferencias finitas de `ParallelJacobianEvaluator.evaluate_jacobian` con la fórmula `"2-point"` de SciPy (`diff_step * sign(x0) * |x0|` y `dx = (x0 + h) - x0`) sin tocar la ruta `n_workers == 1`.
- **Mediciones propias en Linux de 2 núcleos** (repite `verification_results/audit_A06/a06_g5b_regresion.py` y `a06_g5b_cli_tiempos.py` sobre `v1.5.3-a06`):
  - confirma que `fit --workers 2` sobre la traza de `test_a04_g5b` termina en **`< 30 s`** (frente a `70–473 s` en A06; Antigravity reportó `17.35 s` con `taskset -c 0,1`);
  - confirma que los parámetros de `fit_report.json` con `--workers 2` coinciden con `--workers 1` a **`<= 1e-8` relativo**;
  - confirma que `test_a9_parallel_jacobian_speedup_5_processes` sigue en verde respetando su cota física de H4 (`<= 1.15 * min(workers, cores_physical)` y `>= 1.3`).

### I2 — Umbral DW con ruido correlacionado (Opción b)
- Antigravity eligió la **Opción (b)** de A06 argumentando que, en el caso informativo de `audit_A06/simavfit_h1_h3.csv` (E2 5 % + AR(1) τ = 2 ns con `constant` explícito), `DW = 1.909` seguiría arriba de `1.793` incluso usando `N_fit` (porque el preblanqueo AR(1) atenúa la deriva lineal por `1 - ρ`), mientras que conservar `N_eff` mantiene `0/20` falsos positivos en AR(1).
- Verifica:
  - la validez técnica de ese argumento;
  - que `fit_report.json` incluye `dw_threshold_basis` (y `dw_threshold_note`) en cada traza, distinguiendo ruido blanco (`n_fit_uncorrelated_noise`) frente a ruido correlacionado (`prewhitened_residuals_with_n_eff_conservative_under_correlated_noise`);
  - que `README.md` y `README_ES.md` documentan claramente que la prueba DW es conservadora con ruido correlacionado, citan `dw_threshold_basis`, documentan `--numba-threads-per-worker` y actualizan los instaladores a `_v1.5.3.exe`;
  - que `test_a05_h3` y `test_a06_i2` pasan sin regresiones.

### I3 — Suite completa en Linux de 2 núcleos (2 corridas consecutivas), `verify` e instaladores `_v1.5.3.exe`
- **Dos corridas consecutivas de la suite completa `python -m pytest -q`** en tu contenedor Linux de 2 núcleos (sin carga concurrente y sin `NUMBA_THREADING_LAYER`):
  - verifica que **ambas** corridas terminan en **`85 passed, 6 xfailed, 0 failed`**, y registra tiempos totales y tiempo específico de `test_a04_g5b` y `test_a06_i1` en cada corrida (confirmando que la falla intermitente de la Corrida 1 de A06 desapareció).
- **`verify`:** ejecuta `python simav_axisimetrico.py verify` y verifica **9/9 PASS**.
- **Instaladores `_v1.5.3.exe`:** inspecciona el CArchive/ZIP interno de `dist/SIMAV_AXISIMETRICO_CPU_Installer_v1.5.3.exe` y `dist/SIMAV_AXISIMETRICO_GPU_Installer_v1.5.3.exe`:
  - `version == "1.5.3"`, `git_dirty == False`, `git_describe == "v1.5.3-a06"`, **`git_hash == git rev-parse v1.5.3-a06^{commit}`** (`f293dc1…`);
  - payload idéntico a `git archive v1.5.3-a06` (0 SHA-256 incorrectos);
  - `_v1.5.2.exe` archivados en `dist/archive/v1.5.2/` con los mismos SHA-256 que registró A06.

## 3. Entregables esperados de la Auditoría A07

1. Reporte breve en español: `docs/es/Auditoria_A07_Verificacion_v1.5.3_SIMAV_AXISIMETRICO.md` con:
   - resumen ejecutivo y confirmación de cierre definitivo del ciclo de auditoría de código (`A01 → A07`) sobre `v1.5.3-a06`;
   - tabla cuantitativa `I0`–`I3` comparando lo medido por A07 contra `docs/es/Cierre_A06.md`;
   - cualquier observación residual (si existiera).
2. Evidencia en `verification_results/audit_A07/` (salidas de `g5b_regresion`, las dos corridas completas de pytest en Linux 2 núcleos e inspección de instaladores `_v1.5.3`).
```
