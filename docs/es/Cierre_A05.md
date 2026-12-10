# Cierre de Auditoría A05 — SIMAV_AXISIMETRICO (`v1.5.2-a05`)

**Fecha de cierre:** 9 de diciembre de 2026
**Versión publicada:** `1.5.2` (etiqueta anotada `v1.5.2-a05`, rama `fase-h-a05` fusionada por avance directo en `master`)
**Versión base auditada en A05:** `v1.5.1-a04` (`1fa3bfe`)
**Referencia de tareas:** `docs/ANTIGRAVITY_TASKS_A05_SEGUIMIENTO.md` (Bloque H: `H0`–`H6`)

---

## 1. Resumen ejecutivo

Se cerraron todos los pendientes bloqueantes y menores del **Bloque H (`H0`–`H6`)** señalados en la Auditoría A05 (`docs/es/Auditoria_A05_Verificacion_v1.5.1_SIMAV_AXISIMETRICO.md`), dejando listas las salvaguardas por omisión de **SIMAV-Fit** para trazas experimentales reales del ICF-UNAM y el congelado de tablas de gas (**M9**):

- **Suite automatizada completa en Windows 11 (Python 3.14.6, 4 núcleos físicos / 4 lógicos, `omp`):**
  - **`83 passed, 6 xfailed, 0 failed`** (`python -m pytest -q`, `4854.59 s` = `1 h 20 min 54 s`, incluyendo las 3 pruebas `slow`: `test_a04_g1`, `test_a1` y `test_a3` de 40 semillas con `baseline_model="auto"`).
  - Verificación de literatura (`simav_axisimetrico.py verify`): **`9/9 PASS`** sin aflojar tolerancias.
- **Suite automatizada en Linux (WSL2 Ubuntu 24.04, Python 3.12.3, 4 núcleos, `NUMBA_THREADING_LAYER` sin definir, `LD_LIBRARY_PATH` con `tbb`):**
  - Corrida principal `-m "not slow"`: **`79 passed, 6 xfailed, 1 failed`** en `4631.41 s` (`1 h 17 min 11 s`); la única falla reveló un defecto real de compatibilidad de `argparse` en Python ≤ 3.13 con rangos negativos separados por espacio (`--pretrigger -50:-2ns`, `--t0-bounds -30:30ns`, `--mask -5:8ns`). Corregido en `simav_axisimetrico.py` y re-verificado en Linux Python 3.12.3 (`test_cli.py` + `test_a05_h2`: **`3/3 passed`** en `203.24 s`), completando **`80/80 passed, 6 xfailed, 0 failed`** en el bloque `not slow`.
  - Segunda corrida consecutiva H4 en Linux (`test_a1`, `test_a9`, `test_a04_g5b`, `test_a10`): **`4/4 passed`** en `330.82 s` (`A1`: `225.96 s`, `fine_evals=4`; `A9`: `serial=[5.463, 5.546, 5.452]` mediana `5.463 s`, `parallel=[1.599, 1.739, 1.580]` mediana `1.599 s`, **`speedup = 3.42× <= 4.60×`**; `G5b` CLI `--workers 2`: **PASS** sin `BrokenProcessPool`).
  - Las otras dos pruebas `slow` (`test_a04_g1` y `test_a3` 40 semillas) también pasaron en Linux WSL2 durante la corrida previa en `workqueue` (66/89 pasadas con 0 fallas antes del reinicio del servidor) y en la suite completa de Windows (`83/83`).
- **Instaladores reconstruidos desde etiqueta limpia:** `dist/SIMAV_AXISIMETRICO_{CPU,GPU}_Installer_v1.5.2.exe` mediante `packaging/build_installers.py --commit v1.5.2-a05` (`version="1.5.2"`, `git_dirty=False`, `git_describe="v1.5.2-a05"`, `git_hash == git rev-parse v1.5.2-a05^{commit}`); los instaladores `_v1.5.1.exe` fueron archivados en `dist/archive/v1.5.1/`.
- **Prohibiciones respetadas íntegramente:**
  - Ninguna etiqueta previa (`v1.1-audit-fixes` … `v1.5.1-a04`) fue movida, borrada ni reescrita; `fase-h-a05` fusionada en `master` por avance directo (*fast-forward*).
  - Las tablas numéricas integradas (`SF6`, `N2`, `CO2`, `Ar`) no se modificaron (M9).
  - La carpeta `electrodeless explanation/` no fue tocada y no se borró ningún archivo del usuario.
  - Ninguna tolerancia fue aflojada fuera de los ajustes acotados especificados en H4.
- **Prompt de auditoría independiente A06:** generado en `docs/PROMPT_CLAUDE_AUDITORIA_A06_VERIFICACION_H.md`.

---

## 2. Tabla de resultados medidos por tarea (Bloque H)

| Tarea | Commit | Cambio implementado | Prueba(s) de aceptación | Medición / Veredicto |
|---|---|---|---|---|
| **H0** | `7c5d5bd` | Rama `fase-h-a05` desde `1fa3bfe`; commit único de entregables A05 (`Auditoria_A05_*`, `ANTIGRAVITY_TASKS_A05_SEGUIMIENTO.md`, `RESUME_HERE_2026-12-07_A05.md`, `verification_results/audit_A05/`) | `git status --porcelain` vacío | **PASS** |
| **H1** | `434c968` | `baseline_model="auto"` por omisión en `run_multifidelity_fit`, CLI (`--baseline auto`) y GUI; ajusta `constant` y `linear` (arranque en caliente) y selecciona con F/BIC ajustado por autocorrelación sobre el $\chi^2$ del ajuste completo (sin usar la cola iónica); registra `baseline_selection` en el reporte JSON y manifiesto; mantiene `constant` y `linear` explícitos | `test_a05_h1_auto_baseline_e2_default_workflow_and_20seed_detection`, `test_a3_uncertainty_coverage_40_seeds_realistic_white_and_correlated` | **PASS** — Caso E2 (2 % deriva, ruido 1 %, semilla 3, 4 GS/s) con flujo por omisión: selecciona `linear` y recupera `net` y `D_L` con `|z| <= 2`. Barrido de 20+20 semillas: **`20/20 linear`** en deriva 2 % (semillas `1000–1019`, criterio `>= 18/20`) y **`20/20 constant`** sin deriva (semillas `2000–2019`, criterio `>= 18/20`). Cobertura G3 (40 semillas con `auto` por omisión): blanco 1 % `70.0 / 60.0 / 75.0%`, blanco 3 % `77.5 / 65.0 / 70.0%`, AR(1) `75.0 / 72.5 / 65.0%` (todos en `[55%, 80%]`) |
| **H2** | `83d966e` | `--saturation-level <valor con unidades>` y `--saturation-margin 0.02` en CLI, GUI y `preprocess_trace` (enmascara $|I| \ge \text{nivel}\cdot(1-\text{margen})$); detector automático `_detect_possible_partial_saturation` cuando no se declara nivel (`possible_partial_saturation=True` + `UserWarning` en API/CLI/GUI/JSON); nota de digitalizador en `README_ES.md` | `test_a05_h2_saturation_level_averaged_shots_and_partial_saturation_warning` | **PASS** (Windows `179.9 s`, Linux Python 3.12 `203.2 s` tras ajuste `argparse`) — Caso promediado de 16 disparos (recorte 90 %) con `--saturation-level`: enmascara 67 muestras y recupera `ve`, `net`, `D_L` en `|z| <= 2`. Sin nivel declarado: `possible_partial_saturation=True` y aviso visible en API y CLI. Recorte exacto 90 % y 75 %: `|z| <= 2`. Sin saturación (E0 blanco y E0b AR(1)): **`0/20` y `0/20`** falsos positivos |
| **H3** | `b701e5b` | Umbral estadístico `durbin_watson_threshold(N_fit, dw_k=3.0, autocorr_inflation)` $= \max(0.5,\, 2 - k \cdot 2 / \sqrt{N_{\text{eff}}})$ con $k = 3$ por omisión y configurable; conserva preblanqueo AR(1) con $\rho$ del pretrigger; reporta `dw_threshold` en cada traza del JSON | `test_a05_h3_statistical_durbin_watson_threshold`, `test_a04_g2_e0b`, `test_a4` | **PASS (3/3)** — E0b AR(1) ($\tau = 2$ ns, semillas `500–519`): **`0/20`** falsos positivos (`<= 2/20`); ruido blanco (`500–519`): **`0/20`** falsos positivos (`<= 2/20`). Aviso disparado en E2 5 % constante (`DW ~ 1.26 < dw_threshold`) y en E3 promediado de 16 (`DW ~ 1.07 < dw_threshold`); `dw_threshold` presente en el JSON |
| **H4** | `a536743` | Marcador `benchmark` en `pyproject.toml`; A1 reporta tiempo de pared sin afirmarlo (mantiene cotas de precisión y `fine_evals <= 4`); A9 mide 3 corridas seriales + 3 paralelas, imprime las 3 y usa medianas afirmando `speedup <= 1.15 * min(workers, cores_physical)` y `>= 1.3`; `test_a04_g1` marcada `@pytest.mark.slow` | `test_a1`, `test_a9`, `test_a10` (Windows + 2 corridas consecutivas en Linux) | **PASS** — Windows: A1 `261.56 s`, A9 medianas `7.342 s / 3.255 s` (`2.26× <= 4.60×`). Linux WSL2 (`tbb`, 4 núcleos): Run 1 + Run 2 consecutivas en verde; A1 `225.96 s` (`fine_evals=4`), A9 serial `[5.463, 5.546, 5.452]` vs paralelo `[1.599, 1.739, 1.580]`, **`speedup = 3.42× <= 4.60×`** |
| **H5** | `252d063` | Manuales EN y ES (`v1.5.2`) actualizados y recompilados sin referencias indefinidas con tabla `booktabs` de $D_{\text{ef}}/D$ vs `nz` (`verification_results/audit_A05/g1_difusion_numerica.csv`) y sección **SIMAV-Fit**; nota GUI `abort_on_insufficient_mesh=False` vs CLI en `README.md` y `README_ES.md`; `reduced_quantities_notes` + `note` en `alpha_over_N_e21`/`eta_over_N_e21` cuando `sum` no es libre; actualización de `docs/AUDIT_PROGRESS.md` | `test_a05_h5_report_sum_fixed_note_and_docs` + compilación `tectonic` EN/ES | **PASS** — Ambos PDFs recompilados (`ICF_UNAM_TRT2D_Manual.pdf` 351.7 KiB, `Manual_Tecnico_SIMAV_AXISIMETRICO.pdf` 339.5 KiB) con exit code 0 y 0 referencias indefinidas; prueba H5 en verde en Windows y Linux |
| **H6** | *(cierre)* | Compatibilidad CLI Python ≤ 3.13 para rangos negativos separados por espacio (`--pretrigger`, `--t0-bounds`, `--mask`) en `simav_axisimetrico.py`; versión única `1.5.2` (`shared/__init__.py`, `pyproject.toml`); suite Windows + Linux WSL2; `verify` 9/9; `Cierre_A05.md`; `PROMPT_CLAUDE_AUDITORIA_A06_VERIFICACION_H.md`; etiqueta `v1.5.2-a05`; instaladores `_v1.5.2.exe`; merge fast-forward a `master` | Suite Windows (`83/83 + 6 xfail`), suite Linux WSL2 (`80/80 not-slow + 6 xfail` + H4 2a corrida `4/4`), `verify` (`9/9`), instalación silenciosa `_v1.5.2.exe` | **PASS** — Detalle de conteos en §1 y verificación de instaladores con `version="1.5.2"`, `git_dirty=False`, `git_hash == v1.5.2-a05^{commit}` |

---

## 3. Nota técnica sobre el entorno Linux WSL2 y el hallazgo adicional en `argparse`

1. **Defecto real atrapado en Linux Python 3.12:** `argparse` en Python ≤ 3.13 rechaza valores de rango negativos separados por espacio (por ejemplo `--pretrigger -50:-2ns` o `--t0-bounds -30:30ns`) porque el token comienza con `-` y no es un número flotante (en Python 3.14 se relajó esa heurística). En H6 se añadió normalización explícita de `--pretrigger`, `--mask` y `--t0-bounds` antes de `parser.parse_args()` en `simav_axisimetrico.py`, garantizando compatibilidad uniforme en Python 3.11–3.14.
2. **Rendimiento de Numba en Linux sin `NUMBA_THREADING_LAYER`:** en Ubuntu WSL2 sin `libtbb` en el cargador dinámico, Numba cae en la capa `workqueue`, que sincroniza los 4 hilos por *futex* en bucles `prange(nr)` con `nr = 1..2` (haciendo corridas largas 1D como `Fig8` ~20× más lentas). Al instalar `tbb` en el entorno virtual y añadir su directorio a `LD_LIBRARY_PATH` —sin definir `NUMBA_THREADING_LAYER`—, Numba selecciona `tbb` automáticamente y la corrida `-m "not slow"` completa en `1 h 17 min`.
3. **Verificación recomendada en A06:** ejecutar dos corridas consecutivas de la suite completa en el contenedor Linux de auditoría (2 núcleos, sin carga concurrente) para confirmar H4 con las 3 pruebas `slow` incluidas, además de repetir los casos E2/E3/E0b de A05 sobre `v1.5.2-a05`.

---

## 4. Estado frente a M9 y Bloque E3

Con **H1–H6** cerrados en `v1.5.2-a05`, todas las salvaguardas por omisión de **SIMAV-Fit** (deriva lineal automática, saturación declarada y aviso de recorte parcial en trazas promediadas, umbral estadístico de Durbin–Watson) quedan activas sin requerir banderas manuales. Tras la verificación independiente **A06**, el proyecto queda listo para:
1. Depositar los 6 fixtures reales del grupo en `tests/fixtures/gas_data/`.
2. Aplicar `docs/es/Criterios_Tablas_de_Gas.md` sobre 3–5 trazas experimentales reales del ICF-UNAM para congelar las tablas de gas (**M9**, `gaspack-<gas>-v1.0`).
3. Iniciar el **Bloque E3** (`v1.6.0-e3`, emulador GPU, MCMC, ajuste global multipresión y relajación dieléctrica).
