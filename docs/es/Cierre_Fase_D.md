# Cierre de Fase D — Correcciones de Reauditoría (`v1.3-reaudit-fixes`)

**Fecha:** 2026-12-05  
**Base de partida:** `c86b11c` (`v1.2-es-docs`) + commits D0 (`393f2d2`, `87660a0`)  
**Fuente de verdad:** `docs/es/Reauditoria_SIMAV_AXISIMETRICO_2026-12-04.md` y `docs/ANTIGRAVITY_TASKS_REAUDITORIA.md`  
**Resultado final:** **46/46 pruebas `pytest` en verde** y **9/9 benchmarks de `python simav_axisimetrico.py verify` en PASS**.

---

## 1. Resumen de lo implementado (D0–D8)

Todas las recomendaciones **R1–R8** fueron reproducidas antes de corregirse y verificadas con pruebas de aceptación escritas primero (ciclo rojo → corrección → verde → suite completa → commit individual). **Ninguna** recomendación fue marcada como «No reproducido» ni rechazada sin causa; en **R3** se aplicó el rechazo explícito en `validate()` (opción 4 del brief) al confirmarse divergencia física/numérica en **ambos** motores.

| Tarea | Recomendación | Estado | Resumen de implementación | Números medidos de aceptación |
|---|---|---|---|---|
| **D0** | Estado inicial limpio | **PASS** | Commits separados `chore: normalize line endings/BOM` (`393f2d2`) y `docs: add independent re-audit (2026-12-04)` (`87660a0`). | `git diff --ignore-all-space` mostró solo eliminación de BOM en `install_{cpu,gpu}.ps1`. |
| **D1** | **R1** — Regenerar instaladores con trazabilidad | **PASS** | En `packaging/build_installers.py`: se agregaron `get_git_status()`, `assert_clean_python_tree()` (aborta el build si hay `.py` sin commit) y `build_variant_meta()` escribiendo `git_hash` y `git_dirty` en `installer_variant.json` (→ `.simav_installed`) y en `installer_build_meta.json` dentro del ZIP. Se movieron `dist/Simav3D_*.exe` a `dist/_to_delete/` y se recompilaron `SIMAV_AXISIMETRICO_CPU_Installer.exe` y `SIMAV_AXISIMETRICO_GPU_Installer.exe`. | `test_r1_installer_payload_git_hash_and_dirty_guard` PASS; ejecutables de 13.72 MB; instalación `--silent --no-pip` devolvió código `0` con `simav_axisimetrico.py`, `shared/reference_1d.py` y `.simav_installed["git_hash"]` idénticos a `HEAD`. |
| **D2** | **R2** — Estimador de distorsión usando pico durante la corrida | **PASS** | En `cpu_version/solver.py` y `cpu_version/tf_xla_solver.py` se acumula el máximo de $\max(\int n_p\,dV, \int (n_\nu+n_s)\,dV, \int n_e\,dV)$ en cada muestra de salida, al inicio, al cambio a fase iónica y al cierre, sin alterar la fórmula ni el umbral de 2 %. | `deUrquijo2007_Fig4_IonDrift` sin Poisson: `1.2385e-2` (110 ns) vs. `1.2385e-2` (24 000 ns) — diferencia relativa **0.0025 %** (< 5 %; antes 98.74 % / 79.6×). Con `n0_electrons = 2e6`, el aviso se dispara en ambas duraciones en Numba y TF-XLA (`test_r2_peak_distortion_estimator_across_full_run`). |
| **D3** | **R3** — Modo tabla con `poisson_update_interval > 1` | **PASS** (rechazo explícito en ambos motores) | Al reproducir el caso SF₆ (`24×128`, `N0=3e8`, `field_dependent_table`, `pui=4`), se confirmó que **ambos** motores divergen en el mismo paso (paso 308–309, `t = 69.701 ns`): Numba alcanzó `peak_dist = 1.11e+60`, `max_Isato = 7.31e+50` y `NaN` sin lanzar excepción, mientras TF-XLA lanzó `FloatingPointError` (frente a `peak_dist = 0.7831` con `pui = 1`). Congelar $\alpha(E/N)$ exponencial entre pasos de Poisson produce inestabilidad de avalancha desbocada. Se agregó `SpaceChargeConfig.validate()` rechazando `field_dependent_table` con `pui > 1` en ambos motores, y una guarda `FloatingPointError` en `cpu_version/solver.py` equivalente a la de TF-XLA. | `test_r3_field_dependent_table_pui_gt_1_rejected_both_backends` PASS: ambos motores lanzan `ValueError`; `pui = 1` sigue válido; `fixed_coefficients` + `pui = 4` conserva paridad TF/Numba `< 1e-3` RMS. |
| **D4** | **R4** — Telemetría de $E/N$ fuera de rango y un solo aviso | **PASS** | `GasSwarmTable.evaluate_si(..., warn_out_of_range=True)` ahora devuelve `out_of_range_fraction`, `en_min_queried` y `en_max_queried`. Ambos motores invocan con `warn_out_of_range=False`, acumulan `en_out_of_range_fraction_max` y `en_out_of_range_time_s` en `result.metadata` y emiten **exactamente 1 aviso** resumen por corrida. No se tocó ningún valor numérico de las tablas. | SF₆ SC `pui=1`: `en_out_of_range_fraction_max = 6.51e-4` (0.07 %), `en_out_of_range_time_s = 7.22e-9 s`, **1 aviso/corrida** en Numba y TF-XLA (antes 34+ avisos). Sin carga espacial: `0.0`, `0.0` y **0 avisos** (`test_r4_en_out_of_range_telemetry_and_single_warning`, `test_m9` preservado). |
| **D5** | **R5** — Separar convención de $\varepsilon_0$ entre Thomson–Loeb y Robin | **PASS** | Se agregó `LaserCathodeConfig.robin_thermal_energy_ev: Optional[float] = None` (si `None`, conserva comportamiento idéntico). `compute_escape_probability` usa ese valor para $v_{\mathrm{th}}$; `shared/manifest.py` registra `cathode_back_diffusion` (`back_diffusion_model`, `epsilon_0_ev`, `robin_thermal_energy_ev`, `v_inj_ms`, `v_th_ms`, `effective_speed_ms`, `p_esc_effective`); `gui/app.py` lo expone solo cuando el modelo es `robin`; se documentaron ambas convenciones en los manuales EN/ES y se recompilaron los PDFs. | `test_r5_separate_robin_thermal_energy_and_manifest` PASS: identidad bit a bit con `None` vs. `0.30`; $k_B T_e = (\pi/4)\varepsilon_0$ iguala $v_{\mathrm{th}} = v_{\mathrm{inj}}$ a `< 1e-12`; `0.05 eV` incrementa carga colectada > 8 %; manifiesto verificado. |
| **D6** | **R6** — Convergencia de malla nativa en Fig. 5 | **PASS** | Se midió el error RMS desde $t = 0$ en `deUrquijo2007_Fig5_IonDiff` para `nz = 250, 500, 750, 1000` en ambas fronteras de ánodo. Se fijó `nz = 750` (mínimo < 0.5 %) en el preset nativo y se eliminó la sobrescritura `c5.mesh.nz = 750` en `shared/verification.py`. | `nz=250`: 1.382 % / 1.349 %; `nz=500`: 0.680 % / 0.705 %; **`nz=750`: 0.448 % (`absorbing`) / 0.485 % (`zero_flux`)**; `nz=1000`: 0.332 % / 0.374 %. `verify` completó en ~6 min (sin incremento respecto a 1.0×). |
| **D7** | **R7** — `Dockerfile.gpu` alineado con el lockfile | **PASS** | Opción **(a)**: `Dockerfile.gpu` actualizado a `FROM tensorflow/tensorflow:2.22.0-gpu` instalando directamente `pip install --no-cache-dir -r requirements-gpu.lock` (`numpy==2.5.1`, `scipy==1.18.0`, `numba==0.68.1`, `tensorflow==2.22.0`). Documentado en las guías de migración EN/ES con PDFs recompilados. | `test_p7_lock_files_and_dockerfile_gpu_numpy_pin` ampliada en PASS: comprueba correspondencia exacta entre la imagen base de TensorFlow y todos los pines del lockfile instalado. |
| **D8** | **R8** — Guarda de dominio y sesgo del extractor de $v_e$ | **PASS** | Se agregó `net_ionization_m1: float | None = None` a `_extract_drift_velocity_midpoints`, lanzando `ValueError` si `net_ionization_m1 * d_m <= 0`, se actualizó el docstring con el dominio, tabla de sesgo medida y advertencia de no usarlo en ajustes experimentales, y se pasó `alpha_m1 - eta_m1` en las llamadas de Fig. 1. | `test_r8_ve_extractor_domain_guard_and_bias` PASS: lanza `ValueError` para $\alpha - \eta \in \{-2.0, -0.5, 0.0\}\text{ cm}^{-1}$; sesgo `< 1 %` para $0 < \alpha - \eta \le 0.8\text{ cm}^{-1}$ y $\mathrm{FWHM} \le 15\text{ ns}$ (0.00 %, −0.054 %, −0.567 %). |

---

## 2. Verificación final de cierre (`v1.3-reaudit-fixes`)

- **Suite de pruebas (`python -m pytest -q`):** **46/46 PASS** (`logs/phaseD_R8_pytest.txt`).
- **Benchmarks de literatura (`python simav_axisimetrico.py verify`):** **9/9 PASS** (`logs/phaseD_verify.txt`):
  - Fig. 1 (Dirac / 5 ns / 15 ns): RMS `0.25 %` / `0.88 %` / `0.15 %`; $v_e = 1.2516, 1.2493, 1.2428 \times 10^7\text{ cm/s}$.
  - Fig. 2 (flux-coupled / Brambring): RMS `0.56 %` / `0.60 %`.
  - Fig. 3 ($D_L = 0, 2\times 10^3, 5\times 10^4\text{ cm}^2/\text{s}$): RMS `1.21 %` / `1.27 %` / `0.40 %`.
  - Fig. 4 ($N_z = 200$ / $1000$): RMS `1.11 %` / `0.22 %`.
  - Fig. 5 (malla nativa $N_z = 750$, `absorbing`): RMS `0.45 %` (`0.004481`).
  - Figs. 6, 7 y 9(a): Fig. 6 RMS `0.23 %` (solapamiento `0.45 %`), Fig. 7 crecimiento `1.875×`, Fig. 9(a) caída `0.549×` y repunte `1.258×`.
  - Figs. 8 y 9(b) vs. oráculo 1D independiente: RMS `1.22 %` / `1.21 %`.
  - Difusión radial 2D e invariancia en $D$: invariancia de Sato `2.24e-5`; $\langle r^2 \rangle = 4.404\text{ mm}^2$ vs. $4.400\text{ mm}^2$ (`0.091 %`).
  - Conservación de carga y Poisson MMS: error de carga `5.29e-5`; órdenes MMS `1.81–1.97` ($\ge 1.8$).
- **Instaladores Windows:** recompilados al cierre sobre `v1.3-reaudit-fixes` en `dist/SIMAV_AXISIMETRICO_CPU_Installer.exe` y `dist/SIMAV_AXISIMETRICO_GPU_Installer.exe`.
- **`electrodeless explanation/`:** sin modificación alguna.

---

## 3. Pendientes fuera del alcance de Fase D (decisión del grupo)

1. **Fuentes LXCat para las tablas de gas (M9):** los valores numéricos de las 4 tablas integradas (`SF6`, `N2`, `CO2`, `Ar`) permanecen intactos con `source="unverified"` hasta que el grupo elija las referencias LXCat/bibliográficas definitivas (el cargador/esquema LXCat v1 se incorpora en la fase siguiente como módulo separado).
2. **Archivo de entrada Fortran original de la Fig. 8:** recuperar parámetros originales ($\delta$, $\sigma$, $v_n$, número de celdas) si se desea adoptar la curva publicada como benchmark de aceptación.
3. **Renombrar la carpeta local del proyecto:** renombrar `...\OneDrive\Desktop\Simav 3D` a `SIMAV_AXISIMETRICO` con Antigravity cerrado.
