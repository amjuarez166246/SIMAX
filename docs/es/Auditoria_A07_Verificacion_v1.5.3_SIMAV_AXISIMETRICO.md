# Auditoría A07 — Verificación independiente del Bloque I de SIMAV_AXISIMETRICO v1.5.3

**Fecha:** 10 de diciembre de 2026
**Versión auditada:** `v1.5.3-a06`. Objeto de etiqueta `5824734…`; commit `f293dc1`; `master` = `fase-i-a06`.
**Referencias:**
- `docs/ANTIGRAVITY_TASKS_A06_SEGUIMIENTO.md` (Bloque I: I0–I3)
- `docs/es/Cierre_A06.md`

**Entorno de medición:**
- Contenedor Linux de 2 núcleos (`os.sched_getaffinity` = 2), Python 3.13.18, Numba 0.68.1, SciPy 1.18.1, pytest 9.1.1.
- `NUMBA_THREADING_LAYER` sin definir. Ningún otro proceso de cálculo corrió durante la suite.
- Clon limpio de un `git bundle --all` del repositorio del usuario.

**Alcance:**
- No se modificó código ni pruebas.
- Los guiones propios y su evidencia están en `verification_results/audit_A07/`.

---

## 1. Resumen ejecutivo

**Veredicto: el Bloque I queda verificado (I0–I3 PASS) y el ciclo de auditoría del código de SIMAV_AXISIMETRICO queda cerrado (A01 → A07) sobre `v1.5.3-a06`.** A07 no deja hallazgos que pidan una acción; solo dos observaciones informativas.

**I1, el único hallazgo con efecto práctico de A06, quedó corregido.**
- En este mismo contenedor de 2 núcleos, `fit --workers 2` sobre la traza de `test_a04_g5b` termina en **4.8 s**; en A06 tardaba de 70 a 473 s.
- Sus parámetros coinciden con los de `--workers 1` con diferencia relativa **0** (exactos a doble precisión).
- La suite completa corrió dos veces seguidas en Linux de 2 núcleos:
  - Corrida 1: **85 passed, 6 xfailed, 0 failed** en 22 min 10 s.
  - Corrida 2: **85 passed, 6 xfailed, 0 failed** en 20 min 58 s.
- La falla intermitente de `test_a04_g5b` en la Corrida 1 de A06 no se repitió.

**I2 (Opción b) es técnicamente correcta.**
- Con el umbral basado en N_fit (Opción a), el caso informativo de A06 seguiría sin aviso, porque DW = 1.909 > 1.793.
- Además, la Opción (a) habría dado **2 falsos positivos en 20** trazas AR(1) sin deriva.
- El JSON registra `dw_threshold_basis` y `dw_threshold_note` en cada traza.

**El resto de la verificación también pasa.**
- `verify` da 9/9, con las 45 cifras del reporte idénticas a A06.
- Los instaladores `_v1.5.3.exe` son idénticos a `git archive v1.5.3-a06`.
- Ninguna regla transversal se violó: etiquetas, tablas M9, pruebas, carpeta `electrodeless explanation/` y archivos del usuario.

**Estado del proyecto.** Con esto, el objetivo planteado en A01 queda cumplido en **6 de 7 hitos obligatorios**. Solo falta M9, que depende de trazas experimentales del grupo y no de código. El documento `docs/es/Evolucion_y_Convergencia_A01_A07.md` lo muestra con gráficas.

---

## 2. Tabla de verificación: lo reportado en `Cierre_A06.md` frente a lo medido por A07

| Punto | Reportado en `Cierre_A06.md` | Medido por A07 | Evidencia | Veredicto |
|---|---|---|---|---|
| Historial y etiquetas | Etiquetas previas intactas; *fast-forward* desde `fase-i-a06`; 4 commits | Las 10 etiquetas previas apuntan a los mismos objetos que en A06. `v1.5.3-a06` → `f293dc1` = `master` = `origin/fase-i-a06`. Hay 4 commits (`a5eb8a9`, `3d559d2`, `0612373`, `f293dc1`) y 0 merges | Este reporte, §3 | **PASS** |
| Versión única | 1.5.3 | `pyproject.toml`, `shared.__version__`, `--version` y `build_run_manifest` dan 1.5.3 | `reglas_transversales.csv` | **PASS** |
| Prohibiciones | Sin tolerancias aflojadas ni pruebas eliminadas; M9 intacto | De 84 a 86 funciones de prueba, ninguna eliminada; 0 líneas quitadas en `tests/`. SF₆, N₂, CO₂ y Ar: 12 campos iguales bit a bit cada uno. `git diff` de `swarm_presets.py` vacío. `electrodeless explanation/` sin cambios; 0 archivos borrados o renombrados | `reglas_transversales.csv` | **PASS** |
| I0 | Commit `a5eb8a9`; `git status` vacío | Los 32 archivos de `a5eb8a9` son idénticos a los entregados en A06 (comparación sin CR). Ningún commit posterior los toca. `git status --porcelain` limpio en el clon. En la carpeta del usuario solo aparece sin seguimiento el prompt de A07 | Este reporte, §3 | **PASS** |
| I1, código y API | `available_cpu_cores()` con `sched_getaffinity`; valor por omisión `None`; aviso; `parallelism` | Se confirma `len(os.sched_getaffinity(0))` con respaldo en `os.cpu_count()`. El valor por omisión es `None` en `ParallelJacobianEvaluator`, `run_single_fidelity_fit`, `run_multifidelity_fit` y la CLI. Se resuelve a `max(1, núcleos // workers)`: 2 trabajadores en 2 núcleos → 1 hilo; 2 en 16 → 8. Con 2 × 4 en 2 núcleos hay `UserWarning` en la API y en el stderr de la CLI. `parallelism` coincide en `report` y en `manifest.simav_fit` | `g5b_i1_v1.5.3.txt` | **PASS** |
| I1, paso de diferencias finitas | Paridad con SciPy `"2-point"` | La fórmula `diff_step·sign(x0)·|x0|` con `dx = (x0+h) − x0` coincide con `scipy.optimize._numdiff._compute_absolute_step` (SciPy 1.18.1). La ruta `n_workers == 1` no cambió: sigue con `jac="2-point"`. Diferencia menor solo si x0 = 0 exacto (observación O1) | Este reporte, §4 | **PASS** |
| I1, tiempos (2 núcleos) | `--workers 2` en 17.35 s (`taskset`) | `--workers 2`: **4.8 s** con línea base `auto` y 2.7 s con `constant`; `--workers 1`: 2.9 s y 1.9 s. Banco de 2 trabajadores: 0.21 s con 1 hilo (automático). Siguen en verde `test_a9` (13.48 s y 12.26 s) y `test_a04_g5b` (4.80 s y 4.39 s) en ambas corridas. Que `test_a9` pase implica que su aceleración quedó entre 1.3× y 2.30× (cota de H4) | `g5b_i1_v1.5.3.txt`, `pytest_full_corrida*` | **PASS** |
| I1, paridad | < 1e-8 relativo | `ve` y `net` iguales a 10 cifras con `--workers 2` y `--workers 1` (rel. 0.00e+00), con línea base `auto` y `constant` | `g5b_i1_v1.5.3.txt` | **PASS** |
| I2, argumento técnico | DW = 1.909 > 1.793 aun con N_fit | Se confirman ρ = 0.8825 y atenuación 1 − ρ = 0.1175. Caso informativo: DW preblanqueado 1.909, DW crudo 0.141, umbral implementado 1.180, umbral con N_fit = 841 de **1.793** → sin aviso con ambas opciones. Sobre las 40 semillas de A06: Opción (b) 0/20 avisos en AR(1) y 0/20 en blanco; Opción (a) **2/20** en AR(1) y 0/20 en blanco | `i2_dw_threshold_basis.txt` | **PASS** |
| I2, JSON y README | `dw_threshold_basis` y nota | Ruido blanco → `n_fit_uncorrelated_noise`; AR(1) → `prewhitened_residuals_with_n_eff_conservative_under_correlated_noise`; `dw_threshold_note` presente en los 3 casos. `README.md` y `README_ES.md` explican el comportamiento conservador, citan `dw_threshold_basis`, documentan `--numba-threads-per-worker` y nombran `_v1.5.3.exe` | `i2_dw_threshold_basis.txt`, `git diff` | **PASS** |
| I2, pruebas | `test_a05_h3` y `test_a06_i2` en verde | `test_a05_h3`: 12.03 s y 11.31 s; `test_a06_i2`: 9.66 s y 9.07 s. Ambas pasan en las dos corridas, sin fallas | `pytest_full_corrida*` | **PASS** |
| I3, suite completa | 85 passed, 6 xfailed (×2) en WSL2 2 núcleos | Corrida 1: **85 passed, 6 xfailed, 0 failed**, 1 330.7 s (22 min 10 s). Corrida 2: **85 passed, 6 xfailed, 0 failed**, 1 258.4 s (20 min 58 s). Tiempos por corrida: `test_a04_g5b` 4.80 s y 4.39 s (en A06: timeout de 180 s y 54.7 s); `test_a06_i1` 13.30 s y 11.29 s; `test_a04_g1` 110.5 s y 105.8 s; `test_a1` 38.3 s y 37.0 s | `pytest_full_corrida1_v1.5.3.txt`, `pytest_full_corrida2_v1.5.3.txt` | **PASS** |
| I3, `verify` | 9/9 | **9/9 PASS** en 113.6 s. Las 45 cifras de `verification_report.json` son idénticas a A06 (se excluyeron tiempos, rutas y versiones) | `verify_v1.5.3/` | **PASS** |
| I3, instaladores `_v1.5.3.exe` | `version`, `git_dirty`, `git_describe`, `git_hash` | CPU y GPU: `version` 1.5.3, `git_dirty` false, `git_describe` `v1.5.3-a06`, `git_hash` = commit `f293dc1…` (no el objeto de etiqueta). Payload de 130 archivos: 0 SHA-256 incorrectos y 0 distintos de `git archive`. SHA-256 del CPU: `f9f3aa24…`; del GPU: `9205a7b1…` | `instaladores_v1.5.3.txt` | **PASS** |
| I3, archivo `_v1.5.2.exe` | En `dist/archive/v1.5.2/` | CPU `29afb403…` y GPU `6c546c27…`: idénticos a los que registró A06 | `instaladores_v1.5.3.txt` | **PASS** |

---

## 3. Notas de la verificación

**Tiempos frente a `Cierre_A06.md`.**
- Antigravity reportó 17.35 s para `fit --workers 2` y de 95 a 99 min por corrida de la suite en WSL2 con `taskset -c 0,1`.
- En este contenedor, A07 midió 4.8 s y 21–22 min por corrida de la suite.
- La diferencia se explica por el entorno: WSL2 con afinidad limitada frente a un contenedor dedicado. El criterio de aceptación (< 30 s y suite en verde) se cumple en ambos.

**Variabilidad de la sobresuscripción.**
- En A06, 2 trabajadores × 2 hilos tardaron 117 s por 6 evaluaciones; hoy, en el mismo contenedor, 1.11 s.
- La contención de OpenMP depende del planificador del sistema en cada momento y por eso no es reproducible.
- La corrección de I1 elimina la condición: con la resolución automática no hay más hilos que núcleos. Por eso la medición de hoy no cambia el diagnóstico de A06.

**I0.** La carpeta del usuario tenía un solo archivo sin seguimiento, `docs/PROMPT_CLAUDE_AUDITORIA_A07_VERIFICACION_I.md`, que es el prompt de esta auditoría. El clon de la etiqueta está limpio.

---

## 4. Observaciones residuales (informativas, sin acción requerida)

| ID | Observación | Efecto | ¿Acción? |
|---|---|---|---|
| O1 | Cuando un parámetro transformado vale **exactamente 0**, el paso de respaldo de `ParallelJacobianEvaluator` es `diff_step·max(1, |x0|)` (10⁻³). En SciPy es `√ε·max(1, |x0|)` (≈ 1.5 × 10⁻⁸). En ese caso, `--workers 2` y `--workers 1` usarían pasos distintos | No ocurre en las pruebas ni en los ajustes medidos: la paridad fue exacta. Solo importaría con un parámetro libre iniciado en 0 exacto | Opcional, en E3: usar `np.sqrt(np.finfo(float).eps)` en el respaldo |
| O2 | Con ruido correlacionado, la prueba DW sobre residuos preblanqueados es **estructuralmente poco sensible a una deriva lenta**: el preblanqueo la atenúa por 1 − ρ ≈ 0.12. En el caso informativo, con `constant` explícito, α−η queda a z = 3.1 sin aviso | La defensa real es `--baseline auto`, que ya es el valor por omisión y que A06 verificó (20/20 derivas detectadas). Los README lo dicen explícitamente | No; mantener `--baseline auto` en M9 |

---

## 5. Convergencia del ciclo de auditoría (A01 → A07)

| Auditoría | Versión revisada | Hallazgos con acción | Gravedad máxima | Cerrados hoy |
|---|---|---|---|---|
| A01 | base | 29 | Crítica | 28; M9 espera datos |
| A02 | `v1.2` | 8 | Alta | 8 |
| A03 | `v1.3.1` | 6 | Alta | 6 |
| A04 | `v1.5.0` | 19 | Alta | 19 |
| A05 | `v1.5.1` | 6 | Alta | 6 |
| A06 | `v1.5.2` | 2 | Media | 2 (verificados aquí) |
| **A07** | **`v1.5.3`** | **0** | **—** | — |

**Lectura:**
- Quedan cerrados 69 de 70 hallazgos con acción.
- La gravedad máxima bajó de crítica a solo observaciones informativas.
- A05, A06 y A07 no encontraron errores de física, de tablas ni de procedencia.

**Confirmo el cierre definitivo del ciclo de auditoría del código sobre `v1.5.3-a06`.** No hace falta un Bloque J ni un archivo de tareas A07 para Antigravity: no hay hallazgos bloqueantes. El detalle gráfico está en `docs/es/Evolucion_y_Convergencia_A01_A07.md`.

---

## 6. Siguiente paso

1. **M9.** Ajustar de 3 a 5 trazas reales por gas (SF₆ y N₂ primero) con:
   - `v1.5.3-a06`;
   - pretrigger de al menos 50 ns;
   - `--saturation-level` declarado;
   - `--baseline auto`.

   Publicar `gaspack-<gas>-v1.0` según `docs/es/Criterios_Tablas_de_Gas.md`.
2. **Bloque E3** (`v1.6.0-e3`), opcional. Puede incluir O1.
3. Cualquier cambio futuro de código conviene verificarlo con la misma suite en Linux de 2 núcleos. Los guiones de `audit_A06/` y `audit_A07/` sirven tal cual.

---

## 7. Evidencia (`verification_results/audit_A07/`)

| Archivo | Contenido |
|---|---|
| `a07_prohibiciones.py`, `reglas_transversales.csv` | Versión única, tablas M9 bit a bit, pruebas, carpeta `electrodeless explanation/` y archivos borrados |
| `a07_g5b_i1.py`, `g5b_i1_v1.5.3.txt` | I1: API, CLI `--workers 1` y `2`, paridad, aviso de sobresuscripción y banco de trabajadores |
| `a07_i2_dw.py`, `i2_dw_threshold_basis.txt` | I2: `dw_threshold_basis`, umbrales con N_eff y N_fit, avisos de la Opción (a) sobre las semillas de A06 |
| `a07_instaladores.py`, `instaladores_v1.5.3.txt` | Instaladores `_v1.5.3.exe` frente a `git archive` y SHA-256 de `_v1.5.2.exe` archivados |
| `pytest_full_corrida1_v1.5.3.txt`, `pytest_full_corrida2_v1.5.3.txt` | Las dos corridas completas, con `--durations=0` |
| `verify_v1.5.3/` | `verify` 9/9: JSON, salida y 7 figuras |
| `hallazgos_por_auditoria.csv`, `versiones_tags.csv`, `a07_figuras_convergencia.py` | Datos y código de las gráficas de convergencia |

---

## 8. Acciones sugeridas

1. **Hacer commit** de los entregables de A07: este reporte, el documento de convergencia con sus figuras, `verification_results/audit_A07/` y el archivo de memoria. Etiquetarlo es opcional; por ejemplo, `v1.5.3-a07-docs` sin cambiar el código.
2. **Iniciar M9** con las primeras trazas de SF₆ y N₂.
3. **Decidir si E3 se aborda** antes o después de M9. O1 cabe ahí como cambio menor.
