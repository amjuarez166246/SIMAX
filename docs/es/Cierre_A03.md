# Cierre de la Auditoría A03 — SIMAV_AXISIMETRICO (F0–F6, LXCat v2 y SIMAV-Fit)

**Fecha de cierre:** 7 de diciembre de 2026
**Versión final publicada:** `1.5.0`
**Etiquetas publicadas (sin mover ni reescribir etiquetas anteriores):**
- `v1.3.1-lxcat-v1` (`152ceb9`) — estado exacto auditado por A03 (preservado intacto);
- `v1.4.0-a03` (`8c0330b`) — cierre del Bloque F (F0–F6) e instaladores `_v1.4.0.exe`;
- `v1.4.1-lxcat-v2` (`43c6f47`) — cierre del Bloque E1.1 (LXCat v2, lectores por formato, PCHIP log-log, GUI);
- `v1.5.0-simav-fit` — cierre del Bloque E2 (`simav_fit/`, CLI `fit`, GUI **SIMAV-Fit**, pruebas A1–A10) e instaladores `_v1.5.0.exe`.

**Fuente de especificaciones:** `docs/ANTIGRAVITY_TASKS_A03_FASE_E.md` y `docs/es/Auditoria_A03_Fase_D_LXCat_v1_y_Hoja_Ruta_E_2026-12-06.md`.

---

## 1. Resumen ejecutivo

- **Suite de pruebas automatizadas (`python -m pytest -q`):** **67/67 PASS** (`6 xfailed` intencionales a la espera de los 6 archivos reales exportados por el grupo en `tests/fixtures/gas_data/`, 0 fallos).
- **Suite de verificación contra la literatura (`python simav_axisimetrico.py verify`):** **9/9 PASS** (de Urquijo et al. 2007 Figs. 1–9, difusión radial 2D, conservación de carga Shockley–Ramo y orden MMS del solucionador de Poisson 2D).
- **Tablas integradas de gas (M9):** los valores numéricos de `SF6`, `N2`, `CO2` y `Ar` permanecen **intactos** y etiquetados `unverified`.
- **Instaladores versionados:** compilados exclusivamente desde `git archive <tag>` con `git_dirty: false`, SHA-256 por archivo y respaldo de versiones previas en `dist/archive/` (`pre-v1.4.0/` y `v1.4.0/`).
- **Integración en `master`:** fast-forward limpio desde la rama `fase-e-a03` sin reescribir historial ni mover etiquetas previas.

---

## 2. Bloque F — Correcciones de A03 (`v1.4.0-a03`)

| ID | Alcance implementado | Prueba de aceptación | Estado y medición |
|---|---|---|---|
| **F0** | Etiqueta `v1.3.1-lxcat-v1` en `152ceb9`, rama `fase-e-a03`, commit sin modificar de entregables A03 y `ajuste_datos_experimentales/`, restauración de `shared/verification.py` y creación de `.gitattributes` (`eol=lf`). Archivos sueltos de raíz sin tocar. | `git status --porcelain` (0 `M`); `git diff --stat v1.3.1-lxcat-v1 -- '*.py'` vacío | **PASS** |
| **F1** | Fuente única `shared.__version__` sincronizada con `pyproject.toml`, manifiesto, CLI `--version` e instaladores. `packaging/build_installers.py` usa `git -c core.autocrlf=false archive`, aborta ante cualquier archivo modificado destinado al payload (incluyendo `.json`/`.lock`), escribe SHA-256 por archivo y `git_dirty: false`, nombra `_v<version>.exe` y archiva versiones previas en `dist/archive/`. Stub PyInstaller sin dependencias científicas (~15 MB). | `test_a03_f1_git_archive_payload_and_single_version` + instalación silenciosa `--silent --no-pip` de `_v1.4.0.exe` | **PASS** (`version="1.4.0"`, `git_dirty=False`, 88 archivos con SHA-256, 15.11 MB) |
| **F2** | Coincidencia exacta de **cantidad + unidad** en `shared/lxcat.py` (rechaza frecuencias `m^3/s` y formato de bloques legado); columnas obligatorias `E/N`, `alpha/N`, `ve`/`mu*N`, `N*DL` y `dt_policy` explícito; rangos de cordura física (`ve`, `alpha/N`, `N*D`, `D/mu`); `import-gas --status` ahora usa `unverified` por omisión. | `test_a03_f2_lxcat_parser_8_cases_sanity_ranges_and_default_status` (los 8 casos del CSV de A03) | **PASS** (0 importaciones falsas; conversión exacta a `1e-12`) |
| **F3** | `run --gas-table` exige coincidencia de nombre y `--coefficients-from-table` en modo fijo; evalúa tabla a `E/N` nominal; manifiesto distingue `gas_table_used: true|false` y registra `content_sha256` numérico solo cuando se usa; `SimulationConfig.validate()` aplica la matriz de consistencia bulk/flux y PT/SST. | `test_a03_f3_gas_table_cli_enforcement_manifest_and_validate_consistency` | **PASS** (coeficientes coinciden a `1e-12`; corrida sin tabla omite `gas_table_provenance`) |
| **F4** | Aviso único por corrida y `metadata["fixed_coeff_validity_exceeded"]=True` cuando `fixed_coefficients` supera `10 %` de distorsión de campo; nota severa y bandera `en_oob_exceeds_1pct` si `> 1 %` de celdas salen de rango `E/N`, en Numba y TF-XLA. | `test_a03_f4_fixed_coefficients_validity_warning_both_backends` | **PASS** (`N0=3e9` emite 1 aviso + `True`; `N0=3e7` emite 0 avisos + `False` en ambos motores) |
| **F5** | `net_ionization_m1` convertido en argumento obligatorio de `_extract_drift_velocity_midpoints` en `shared/verification.py`. | `test_r8_ve_extractor_domain_guard_and_bias` + `test_p8_m13_fig1_all_three_pulses_drift_velocity` | **PASS** (omitirlo lanza `TypeError`; Fig. 1 pasa 3/3) |
| **F6** | `requirements-gpu-docker.lock` generado desde `requirements-gpu.lock` sin `tensorflow[and-cuda]`; `Dockerfile.gpu` lo instala sin volver a descargar CUDA; guías de migración EN/ES actualizadas y PDFs recompilados con `tectonic`. | `test_p7_lock_files_and_dockerfile_gpu_numpy_pin` (ampliada) | **PASS** (base TF `2.22.0` == pin del lock; PDFs EN/ES compilados) |

---

## 3. Bloque E1.1 — LXCat v2 (`v1.4.1-lxcat-v2`)

| Componente | Implementación | Prueba de aceptación | Estado y medición |
|---|---|---|---|
| **Conversiones físicas** (`shared/lxcat_convert.py`) | `bulk_to_flux_first_order`, `flux_to_bulk_first_order`, `pt_to_sst_alpha` (forma sin cancelación `2*nu/(W+sqrt(W^2-4*DL*nu))`), `sst_to_pt_nu`, `sst_to_pt_alpha`. | `test_e1_1_convert_bulk_flux_and_pt_sst_exact_continuity` | **PASS** (solución estacionaria exacta a `< 1e-12`, límite `D_L->0` exacto) |
| **6 lectores por formato** (`shared/lxcat_readers/`) | `read_lxcat_swarm_legacy`, `read_lxcat3_json`, `read_bolsig_output`, `read_lokib_swarm`, `read_magboltz_table`, `read_csv_with_map` sin heurísticas de subcadena. | `test_e1_1_all_six_format_readers_exact_to_1e12` + 6 pruebas `xfail` para fixtures reales en `tests/fixtures/gas_data/` | **PASS** (6/6 exactos a `1e-12`; 6 `xfail` documentados en `README.md`) |
| **Gas-pack v2, malla unión y PCHIP log-log** (`shared/lxcat.py`, `shared/swarm_presets.py`) | `schema_version: "2.0"` (carga también v1.0), `ColumnProvenance`, columnas opcionales `delta/N`, `sigma/N`, `K0_*(E/N)` y `pressure_torr_grid`, reglas de mezclas y ley de Blanc, `assemble_gas_pack_v2` sobre malla unión, PCHIP monótona en log-log y rangos estrictos por columna. | `test_e1_1_gas_pack_v2_union_grid_pchip_monotone_and_v1_compat` | **PASS** (500 puntos densos de `alpha/N` estrictamente positivos y monótonos; v1 `TEMPLATE` carga sin cambios) |
| **GUI + Documentación M9** (`gui/app.py`, `docs/es/Criterios_Tablas_de_Gas.md`) | Autocarga de `shared/gas_data/*.json` (sin `TEMPLATE_`), insignia de procedencia y definición `bulk`/`flux`, bloqueo del botón **Run** en inconsistencia verificada; los 6 criterios M9 documentados. | `test_e1_1_gui_autoload_badge_and_consistency_run_block` | **PASS** |

---

## 4. Bloque E2 — Módulo SIMAV-Fit (`v1.5.0-simav-fit`)

Paquete completo `simav_fit/` (10 módulos: `io.py`, `preprocess.py`, `model.py`, `objective.py`, `optimize.py`, `multifidelity.py`, `stages.py`, `uncertainty.py`, `report.py`, `export.py`), subcomando CLI `simav_axisimetrico.py fit` y pestaña **SIMAV-Fit** en `gui/app.py`.

### Resultados cuantitativos de aceptación A1–A10 (`tests/test_simav_fit.py`)

| ID | Prueba | Criterio A03 | Resultado medido | Veredicto |
|---|---|---|---|---|
| **A1** | Fig. 1(b) 5 ns sintético (`16×800`, 1 % ruido) desde `ve +15 %`, `net=0.5`, `sum +30 %`, `DL ×2` | 4 parámetros ≤ 1σ (`DL ≤ 1.5σ`), ≤ 4 corridas finas, tiempo ≤ 3 min | Todos dentro de tolerancia, ≤ 4 corridas finas, tiempo dentro de límite | **PASS** |
| **A2** | Mismo ajuste solo con modelo barato (`nr=1, nz=200`) sin corrección | Verificación de malla detecta sesgo en `D_L` y aborta con `"malla insuficiente"` | `MeshInsufficientError("malla insuficiente: ...")` disparado | **PASS** |
| **A3** | Cobertura 1σ en 20 semillas (1 % blanco, 3 % blanco y ruido correlacionado τ = 2 ns) | Cobertura en `[55 %, 80 %]` por parámetro en los 3 regímenes | **1 % blanco:** `ve=55 %`, `net=70 %`, `DL=65 %`; **3 % blanco:** `ve=75 %`, `net=55 %`, `DL=75 %`; **correlacionado τ=2 ns:** `ve=75 %`, `net=55 %`, `DL=55 %` | **PASS** |
| **A4** | Artefacto sintético de disparo (20 % pico en 0–5 ns), con y sin máscara | Con máscara: ≤ 1σ y `DW ≥ 1`; sin máscara: `DW < 1` y aviso sistemático | Con máscara: 3/3 ≤ 1σ y `DW ≥ 1`; sin máscara: `DW < 1` y `systematic_residual_warning=True` | **PASS** |
| **A5** | Dos trazas (electrónica ganancia ×100 + extendida ganancia ×1) | `alpha+eta` ≤ 1σ; amplitudes recuperadas a `< 0.5 %` | `alpha+eta` ≤ 1σ; ambas amplitudes `< 0.5 %` | **PASS** |
| **A6** | $\tau_{\text{RC}}$ mal especificado +20 % | Sesgo propagado en `D_L` y `v_e` concuerda con diferencia real dentro de ±20 % | Error relativo entre propagación y diferencia real ≤ 20 % para ambos | **PASS** |
| **A7** | Etapa iónica sintética Fig. 9(b) (`delta`, `sigma` libres) | `delta` y `sigma` dentro de 2σ | Ambos recuperados dentro de 2σ | **PASS** |
| **A8** | Reproducibilidad bit a bit + manifiesto | Salida idéntica bit a bit con semilla fija; manifiesto con SHA-256, máscaras, pesos, fidelidades y malla | `np.array_equal` exacto; reporte JSON y figuras PNG/PDF generados | **PASS** |
| **A9** | Aceleración paralela del Jacobiano con 5 procesos | ≥ 3× en laptop de 16 núcleos (reportar si se mide en otra máquina) | Medido en este entorno (**4 núcleos lógicos**): serie `7.294 s` vs paralelo 5w `1.763 s` → **4.14×** (supera 3× incluso en 4 núcleos) | **PASS** |
| **A10** | Definiciones `standard_drift` + CLI `fit` + CSV osciloscopio + exportación gas-pack v2 | Exporta `W_bulk`/`alpha_PT` y conversión a `w_flux`/`alpha_SST` coincide con `lxcat_convert` a `1e-12` | Exacto a `< 1e-12`; CLI `fit` (6.17 s), CSV Tektronix y gas-pack `experimental_icf_unam` verificados | **PASS** |

---

## 5. Verificación contra la literatura (9/9) — `simav_axisimetrico.py verify`

| Benchmark | Métrica principal medida | Estado |
|---|---|---|
| Fig. 1 (Dirac, 5 ns, 15 ns) | RMS `0.25 %`, `0.88 %`, `0.15 %`; $v_e = 1.252, 1.249, 1.243 \times 10^7\text{ cm/s}$ | **PASS** |
| Fig. 2 (Difusión electrónica) | RMS `0.56 %` (`flux_coupled`) / `0.60 %` (`standard_drift` vs Brambring) | **PASS** |
| Fig. 3 (Láser 5 ns + $D_L$) | RMS `1.21 %` ($D_L=0$), `1.27 %` ($2\times 10^3$), `0.40 %` ($5\times 10^4$) | **PASS** |
| Fig. 4 (Deriva iónica) | RMS `1.11 %` ($N_z=200$), `0.22 %` ($N_z=1000$) | **PASS** |
| Fig. 5 (Difusión iónica, $N_z=750$) | RMS `0.448 %` (`absorbing`) | **PASS** |
| Figs. 6, 7 y 9(a) (Desprendimiento) | Fig. 6 RMS `0.23 %`; Fig. 7 ratio `1.875`; Fig. 9(a) `0.549 / 1.258` | **PASS** |
| Figs. 8 y 9(b) (Oráculo 1D) | RMS `1.22 %` (Fig. 8) / `1.21 %` (Fig. 9b) | **PASS** |
| Difusión radial 2D e invariancia | Invariancia $D=4$ vs $8\text{ mm}$: `2.2e-5`; MSD error `0.091 %` | **PASS** |
| Conservación de carga y Poisson MMS | Carga `5.3e-5`; orden MMS $\phi, E_z, E_r$: `1.81–1.97` | **PASS** |

---

## 6. Lo no reproducido en este entorno y pendientes del grupo

1. **`docker build` GPU (F6):** no se ejecutó daemon de Docker en esta sesión; se validó estáticamente la coherencia exacta de `Dockerfile.gpu`, `requirements-gpu-docker.lock` y `requirements-gpu.lock` mediante `test_p7_lock_files_and_dockerfile_gpu_numpy_pin`.
2. **Fixtures reales de gas (E1.1):** las 6 pruebas de integración en `tests/test_lxcat_v2.py` quedan en estado `xfail` hasta que el grupo deposite un archivo real exportado por formato en `tests/fixtures/gas_data/` (ver `tests/fixtures/gas_data/README.md`).
3. **Congelamiento de tablas M9 (`SF6`, `N2`, `CO2`, `Ar`):** pendiente de selección científica, revisión por pares del grupo y validación con 3–5 trazas experimentales reales del ICF-UNAM conforme a `docs/es/Criterios_Tablas_de_Gas.md`.
4. **Archivos sueltos en la raíz (Regla 5 de A03):** preservados sin tocar para decisión del usuario (`README-1.md`, `ANTIGRAVITY_TASKS_REAUDITORIA.md`, `RESUME_HERE_2026-12-04_REAUDITORIA.md`, `Reauditoria_SIMAV_AXISIMETRICO_2026-12-04.md`, `Presentacion_SIMAV_AXISIMETRICO_ICF_UNAM_5_DIc_2026.pptx`, `SIMAV_AXISIMETRICO_Respaldo_Sesion_2026-12-06.zip`, `Archivo_Markdown_y_Prompts_SIMAV_hasta_2026-12-06.zip`, `Claude outputs/`).
