# Memoria de Continuidad — SIMAV_AXISIMETRICO (`2026-12-05`)

> **Propósito:** Punto de reanudación para futuras sesiones de Antigravity (y contexto rápido para auditorías de Claude). Leer este archivo junto con `docs/AUDIT_PROGRESS.md` y `docs/es/Cierre_Fase_D.md` antes de iniciar una nueva fase.

---

## 1. Estado del repositorio y etiquetas de Git

- **Carpeta actual del workspace:** `c:\Users\unam1\OneDrive\Desktop\Simav 3D` (pendiente que el usuario la renombre a `SIMAV_AXISIMETRICO` con Antigravity cerrado).
- **Rama activa:** `master`.
- **Etiquetas hitos verificadas:**
  - `v1.1-audit-fixes` (`5c09b04`) — Cierre Fase A (A1–A9: C1, M1–M9, m1–m14, E1–E5; 38/38 pruebas, 9/9 `verify`).
  - `v1.2-rename` (`ead761d`) — Cierre Fase B (renombramiento a `SIMAV_AXISIMETRICO` con shim `simav3d.py`; 39/39 pruebas, 9/9 `verify`).
  - `v1.2-es-docs` (`c86b11c`) — Cierre Fase C (6 documentos espejo en español técnico mexicano + PDFs compilados con `tectonic`).
  - `v1.3-reaudit-fixes` (`998a1df`) — Cierre Fase D (todas las recomendaciones sustantivas de la reauditoría **R1–R8** cerradas; **46/46 pruebas `pytest`**, **9/9 `verify`**).
  - **HEAD actual (post-`v1.3-reaudit-fixes`):** Fase E1 — **LXCat v1** (`shared/lxcat.py`, `shared/gas_data/TEMPLATE_lxcat_gas.json`, integración en `shared/manifest.py` y CLI `simav_axisimetrico.py`, 3 pruebas nuevas en `tests/test_lxcat_tables.py` → **49 pruebas totales**).

---

## 2. Entorno local verificado (Windows 10/11)

- **Intérprete Python del proyecto (SIEMPRE usar esta ruta, evitar el stub `WindowsApps\python`):**
  `C:\Users\unam1\simav3d_env\Scripts\python.exe` (Python 3.14.6, NumPy 2.5.1, SciPy 1.18.0, Numba 0.68.1, TensorFlow 2.22.0, PyInstaller 6.22.3).
- **Compilador LaTeX:** `C:\Users\unam1\tectonic_bin\tectonic.exe`.
- **Redirección de corridas largas en PowerShell:** usar `cmd /c """C:\Users\unam1\simav3d_env\Scripts\python.exe"" -m pytest -q > logs\<nombre>.txt 2>&1"` (evita bloqueos de stderr nativo de TensorFlow con `*>`).
- **Tiempos de referencia en esta máquina:**
  - `pytest` completo (46–49 pruebas): ~21–28 min (el paso más pesado es `test_r6_fig5_native_preset_converged_both_bcs` con `16×750` × 2 BCs ≈ 3.9 min, más TF-XLA y `test_literature_benchmarks.py`).
  - `python simav_axisimetrico.py verify`: ~6 min (9/9 benchmarks).
  - `python packaging/build_installers.py`: ~60 s (genera ambos `.exe` en `dist/`).

---

## 3. Qué se completó en la sesión 2026-12-05

### 3.1 Fase D — Reauditoría (`v1.3-reaudit-fixes`, detalle en `docs/es/Cierre_Fase_D.md`)
- **D0:** Commits separados de normalización BOM/LF (`393f2d2`) y entrega de reauditoría (`87660a0`).
- **D1 (R1):** `packaging/build_installers.py` ahora escribe `git_hash` y `git_dirty` en `installer_variant.json` (→ `.simav_installed`) y en `installer_build_meta.json` dentro del payload ZIP, y aborta si hay `.py` empaquetados/rastreables sin commit. Instaladores viejos movidos a `dist/_to_delete/`; nuevos `dist/SIMAV_AXISIMETRICO_{CPU,GPU}_Installer.exe` compilados y verificados con `--silent --no-pip`.
- **D2 (R2):** `estimated_sc_field_distortion` en Numba y TF-XLA usa el pico de portadores a lo largo de toda la corrida (`Fig. 4`: `1.2385e-2` a 110 ns vs. `1.2385e-2` a 24 000 ns, diff 0.0025 %; `n0=2e6` dispara aviso en ambas duraciones).
- **D3 (R3):** Se comprobó que `field_dependent_table` + `pui=4` diverge en **ambos** motores en el paso 308–309 (`69.7 ns`: Numba `peak_dist=1.11e60`/NaN, TF `FloatingPointError`). `SpaceChargeConfig.validate()` ahora rechaza `field_dependent_table` con `pui > 1` en ambos motores; además se agregó guarda `FloatingPointError` en `cpu_version/solver.py`. `fixed_coefficients` + `pui=4` conserva paridad `< 1e-3`.
- **D4 (R4):** `GasSwarmTable.evaluate_si(..., warn_out_of_range=True)` reporta `out_of_range_fraction`; ambos motores acumulan `en_out_of_range_fraction_max` (`6.51e-4` en SF₆ SC `pui=1`) y `en_out_of_range_time_s` (`7.22e-9 s`) en `metadata` y emiten **exactamente 1 aviso** resumen por corrida.
- **D5 (R5):** `LaserCathodeConfig.robin_thermal_energy_ev: Optional[float] = None` separa $k_B T_e$ de Robin de $\varepsilon_0$ de Thomson–Loeb; manifiesto registra `cathode_back_diffusion` con `effective_speed_ms`; expuesto en GUI solo en modo `robin`; documentado en manuales EN/ES (PDFs recompilados).
- **D6 (R6):** `deUrquijo2007_Fig5_IonDiff` actualizado a malla nativa `nz = 750` (0.448 % `absorbing` / 0.485 % `zero_flux` desde $t=0$); eliminada sobrescritura `c5.mesh.nz = 750` en `shared/verification.py`.
- **D7 (R7):** `Dockerfile.gpu` alineado a `FROM tensorflow/tensorflow:2.22.0-gpu` instalando directamente `pip install -r requirements-gpu.lock` (opción a); prueba ampliada y guías de migración EN/ES recompiladas.
- **D8 (R8):** `_extract_drift_velocity_midpoints` acepta `net_ionization_m1` opcional, lanza `ValueError` si `net_ionization_m1 * d_m <= 0`, documenta sesgo medido y advierte explícitamente no usarlo en ajustes experimentales.

### 3.2 Fase E1 — LXCat v1 (tablas de gas con procedencia y mezclas)
- **`shared/lxcat.py`:**
  - `GasProvenance`: metadatos científicos completos (`verification_status`, `source_database`, `cross_section_set`, `boltzmann_solver`, `transport_definition` [`flux`/`bulk`/`mixed`/`unspecified`], `townsend_definition` [`pulsed_townsend`/`steady_state_townsend`/`unspecified`], `citation_doi`, `lxcat_download_date`, `temperature_k`, `ion_mobility_source`, `detachment_stabilization_source`, `gas_mixture`, `raw_file_sha256`).
  - `parse_bolsig_swarm_table()`: importa archivos tabulares de BOLSIG+ / Magboltz / CSV (auto-detección de columnas y unidades SI o escaladas, cálculo de SHA-256).
  - `validate_gas_table()`: valida monotonicidad de $E/N$, no-negatividad, suma de fracciones molares de mezclas (= 1.0), y exige metadatos obligatorios si `verification_status="verified_lxcat"`.
  - `check_table_model_consistency()`: advierte si una tabla `bulk` se usa con `reaction_mode="flux_coupled_2007"` o si se usa definición SST.
  - `load_gas_table_json()`, `save_gas_table_json()`, `register_gas_table()`, `load_gas_directory()`.
- **`shared/gas_data/TEMPLATE_lxcat_gas.json`:** plantilla lista para clonar (ejemplo mezcla 10 % SF₆ / 90 % N₂).
- **`shared/manifest.py`:** agrega `gas_table_provenance` al manifiesto de cada simulación.
- **`simav_axisimetrico.py`:** nuevos subcomandos `gas-tables`, `validate-gas`, `import-gas` y bandera `--gas-table <archivo.json>` en `run`.
- **Tablas integradas actuales (`SF6`, `N2`, `CO2`, `Ar`):** sus valores numéricos permanecen **100 % intactos** con `source="unverified"` (M9).

---

## 4. Archivos del usuario presentes en el workspace (NO modificar sin instrucción)

- `electrodeless explanation/` — intocable por regla estricta.
- `ajuste_datos_experimentales/` — prueba de concepto y análisis de ajuste de datos experimentales (`README.md`, `scripts/prueba_ajuste_sintetico.py`, `resultados/*.csv`).
- Copias de presentación/docs en la raíz del proyecto colocadas por el usuario (`Presentacion_SIMAV_AXISIMETRICO_ICF_UNAM_5_DIc_2026.pptx`, etc.).

---

## 5. Siguientes pasos propuestos (próxima sesión)

1. **Auditoría de Claude sobre `v1.3-reaudit-fixes` + LXCat v1** y actualización de la presentación PowerPoint.
2. **Poblar `shared/gas_data/` con tablas LXCat reales** (SF₆, N₂, CO₂, Ar y mezclas ICF-UNAM) generadas con BOLSIG+/Magboltz + movilidades iónicas citadas, tras decisión del grupo sobre definición `flux` vs. `bulk`.
3. **Fase E2 — Módulo de ajuste a datos experimentales (`fit/` + `simav_axisimetrico.py fit` + pestaña GUI):** implementar el esquema híbrido CPU/GPU de dos fidelidades con `scipy.optimize.least_squares(..., method='trf')`, proyección variable de amplitud/línea base/$t_0$, parametrización $(v_e, \alpha-\eta, \alpha+\eta, D_L)$, ajuste por etapas (electrónica → iónica), verificación automática de malla y reporte de covarianza/correlaciones (ver borrador D9 en `ajuste_datos_experimentales/README.md`).
4. **Recuperar archivo Fortran original de Fig. 8** (decisión del grupo) y **renombrar carpeta** `Simav 3D` → `SIMAV_AXISIMETRICO` con Antigravity cerrado.
