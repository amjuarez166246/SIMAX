# Cierre de Auditoría A04 — SIMAV_AXISIMETRICO (`v1.5.1-a04`)

**Fecha de cierre:** 7 de diciembre de 2026
**Versión publicada:** `1.5.1` (etiqueta anotada `v1.5.1-a04`, rama `fase-g-a04` fusionada por avance directo en `master`)
**Versión base auditada en A04:** `v1.5.0-simav-fit` (`d93bd18`)
**Referencia de tareas:** `docs/ANTIGRAVITY_TASKS_A04_MEJORAS.md` (Bloque G: `G0`–`G10` y `G5b`)

---

## 1. Resumen ejecutivo

Se implementaron y verificaron con pruebas *test-first* (una prueba reproducible por hallazgo, un commit atómico por tarea) todas las correcciones necesarias del **Bloque G (`G0`–`G10` y `G5b`)** identificadas en la Auditoría A04:

- **Suite automatizada en Windows:** **79 passed, 6 xfailed, 0 failed** (`python -m pytest -q`, incluyendo la prueba `slow` de 40 semillas de G3 y la convergencia numérica de `D_L` de G1). *(Los 6 `xfail` corresponden exclusivamente a los fixtures reales de gas pendientes del grupo en `tests/fixtures/gas_data/`).*
- **Verificación de literatura (`simav_axisimetrico.py verify`):** **9/9 PASS** con el nuevo esquema por omisión `muscl_koren`, sin aflojar ninguna tolerancia (con mejora de 5× en Fig. 3 `D_L=5×10⁴`: `0.405% → 0.080%`).
- **Instaladores reconstruidos desde etiqueta limpia:** `dist/SIMAV_AXISIMETRICO_{CPU,GPU}_Installer_v1.5.1.exe` generados mediante `packaging/build_installers.py --commit v1.5.1-a04` (`git_dirty=False`, `version="1.5.1"`, `git_hash` igual al SHA del commit `git rev-parse v1.5.1-a04^{commit}`, no al objeto de etiqueta anotada); los instaladores `_v1.5.0.exe` fueron archivados en `dist/archive/v1.5.0/`.
- **Prohibiciones respetadas íntegramente:**
  - Ninguna etiqueta previa (`v1.1-audit-fixes` … `v1.5.0-simav-fit`) fue movida, borrada ni reescrita.
  - Los arreglos numéricos de las 4 tablas integradas (`SF6`, `N2`, `CO2`, `Ar`) permanecen sin cambios (M9).
  - La carpeta `electrodeless explanation/` no fue tocada.
  - Ninguna tolerancia de pruebas anteriores fue aflojada (solo se actualizó el valor de prueba distinto al default en `test_p8_m5_batch_sweep_validation` para reflejar el nuevo default `muscl_koren` vs `sg_muscl`).
- **Prompt de auditoría independiente A05:** generado en `docs/PROMPT_CLAUDE_AUDITORIA_A05_VERIFICACION_G.md` para que Claude verifique todo el Bloque G de manera independiente (en particular la corrida en Linux/Docker de G5b y la suite completa).

---

## 2. Tabla de resultados medidos por tarea (Bloque G)

| Tarea | Commit | Cambio implementado | Prueba(s) de aceptación | Medición / Veredicto |
|---|---|---|---|---|
| **G0** | `69d84f8` | Commit de la reorganización de la raíz (`archivo_historico/`, `explicacion/`, `ESTRUCTURA_DEL_PROYECTO.md`, `README_ES.md`, `.gitignore`, docs y evidencia A04) en rama `fase-g-a04` desde `d93bd18` | `git status --porcelain` vacío | **PASS** |
| **G1** | `e635892` | `NumericsConfig.flux_scheme` cambia por omisión a `"muscl_koren"` (manteniendo `"sg_muscl"` seleccionable); manuales EN y ES actualizados y recompilados con la tabla A04 | `tests/test_numerical_diffusion.py` + `verify` (9/9) + `test_r6_fig5_native_preset_converged_both_bcs` | **PASS** — `|D_ef/D - 1| <= 1%` estrictamente decreciente para `nz >= 800`; sesgo directo SIMAV-Fit de `D_L <= 2%` en `1×800` y `1×1600`; `verify` **9/9 PASS** (Fig. 3 `DL=5e4` `0.080%`, Fig. 5 `0.489%`) |
| **G2** | `2492d6f` | Línea base lineal por proyección variable (`--baseline linear`) + aviso de deriva `>3σ` en modo constante; detección y enmascaramiento automático de saturación (`n_saturated_points`); búsqueda gruesa (41 puntos) + Brent para `t0` (`--t0-bounds`) con bandera/aviso al 2 % del borde; Durbin–Watson preblanqueado $\tilde r_i = (r_i - \rho r_{i-1})/\sqrt{1-\rho^2}$ | `tests/test_simav_fit_robustez.py` (`E2`, `E3`, `E1`, `E0b`) | **PASS (4/4 en 81.9 s)** — E2 deriva 2 % (`net`, `DL <= 2σ`); E3 saturación 90 % (65 muestras enmascaradas, `ve/net/DL <= 2σ`); E1 `t0=+20 ns` (`ve <= 2σ` en `±30 ns`, aviso en `±5 ns`); E0b AR(1) falsos positivos `<= 20%` (20 semillas) |
| **G3** | `ce08d71` | Ampliación de `test_a3` (`@pytest.mark.slow`) a **40 semillas** sobre malla independiente de osciloscopio 4 GS/s (`dt=0.25 ns`) usando flujo por omisión ($\sigma$ del pretrigger, `fit_baseline=True`, `f_rel=0.005`, sin `sigma_override_a`) | `test_a3_uncertainty_coverage_40_seeds_realistic_white_and_correlated` | **PASS** — cobertura 1σ en `[55%, 80%]` en los 3 regímenes: blanco 1 % (`72.5 / 60.0 / 75.0%`), blanco 3 % (`77.5 / 65.0 / 70.0%`), AR(1) `τ=2 ns` (`75.0 / 75.0 / 65.0%`) |
| **G4** | `8d43415` | Propagación analítica de $\delta p/p$, $\delta T/T$ (y $\delta d/d$) a cantidades reducidas (`E/N`, `α/N`, `η/N`, `(α-η)/N`, `N·D_L`) en reporte JSON y exportación Gas-Pack v2; reajuste no lineal automático para `d` y `τ_RC` cuando el desplazamiento lineal supera `1σ` | `test_a04_g4_calibration_propagation_reduced_pt_and_nonlinear_d`, `test_a6_tau_rc_misspecified_20pct_propagation` | **PASS (43.1 s)** — `d+1%` corrige desplazamiento de `D_L` de `-29.8%` (lineal) a coincidencia exacta con el reajuste no lineal (`<= 25%`); `reduced_quantities` y Gas-Pack v2 propagan `p` y `T` exactamente |
| **G5** | `3cfbc22` | `ForwardModel.evaluate` captura y deduplica avisos con `warnings.catch_warnings(record=True)` y propaga banderas del solucionador (`fixed_coeff_validity_exceeded`, OOB, simetría) al resultado, reporte JSON, manifiesto, CLI y GUI (`st.warning`) | `test_a04_g5_solver_warnings_and_f4_flags_propagated_to_report` | **PASS (6.94 s)** — ajuste con carga espacial `fixed_coefficients` a $N_0 = 3\times10^9$ expone el aviso F4 deduplicado y `fixed_coeff_validity_exceeded=True` en reporte y manifiesto |
| **G5b** | `72d8e8a` | `mp_context=multiprocessing.get_context("spawn")` explícito en `ParallelJacobianEvaluator` en todas las plataformas; referencia serial de A9 con calentamiento idéntico y mismos hilos Numba; prueba CLI `fit --workers 2`; nota en `README_ES.md` | `test_a9_parallel_jacobian_speedup_5_processes`, `test_a04_g5b_cli_fit_parallel_workers_2` | **PASS en Windows** — `physical_cores=4, logical_cores=4, workers=5, numba_threads=1, serial=5.712s, parallel=1.886s, speedup=3.03x <= 4`; CLI `fit --workers 2` exit 0 en 14.76 s *(pendiente confirmación nativa en Linux en Auditoría A05)* |
| **G6** | `3294889` | **Opción (a):** $\delta(E/N)$, $\sigma(E/N)$ locales y tablas 2D en presión (`eta_over_N_e21_2d`, `delta_over_N_e21_2d`) integradas en modo `field_dependent_table` en **Numba** y **TF-XLA**, más `make_gas_default_config` | `test_a04_g6_field_dependent_delta_sigma_and_pressure_table_both_backends` | **PASS** — $\delta/N = \sigma/N = 5\times10^{-21}\,\text{m}^2$ modifica la corriente y puebla `I_ns > 0`; tablas 2D cambian `η(E/N, p)` entre 20 y 100 Torr; paridad Numba vs TF-XLA `< 1e-10` |
| **G7** | `55a1ee8` | `_LogLogPchip` por tramos (PCHIP log-log en tramos positivos, lineal monótono solo en segmentos que tocan `<= 0`); telemetría por columna `column_oob_fractions_max` con 1 aviso resumen por corrida en Numba y TF-XLA | `test_a04_g7_piecewise_loglog_pchip_and_per_column_oob_telemetry` | **PASS (26.1 s)** — error L2 con cero en 100 Td baja de `15.43%` a `<= 1%` arriba de 150 Td; L7 emite 1 aviso por corrida y reporta `column_oob_fractions_max['ve_ms'] > 0.99` en Numba y TF-XLA |
| **G8** | `1aa1735` | `flux + pulsed_townsend` con `flux_coupled_2007`: aviso en `unverified`, `ValueError` en verificado salvo `flux_pt_justification`; mezclas con `mixture_electron_source=""`: error en verificado y aviso+recomendación en `unverified`; `lxcat_convert`: `UserWarning` cuando $4D_L\nu/W^2 > 0.2$ | `test_a04_g8_flux_pt_consistency_mixtures_and_convert_warning` | **PASS (10/10 pruebas LXCat en 7.60 s)** — L3, L4 y L5 cumplen exactamente el comportamiento especificado sin falsos positivos en Fig. 1(b) |
| **G9** | `054978c` | `get_git_status` resuelve `git rev-parse <commit>^{commit}` (SHA del commit, no objeto de etiqueta); `gui/app.py::_autoload_gas_tables` reporta gas-packs fallidos en la barra lateral sin abortar el resto; `ForwardModel` en geometría transversal usa `couple_dt_to_dl=False` por omisión con aviso; actualización de `README.md`, `README_ES.md` y `Criterios_Tablas_de_Gas.md` | `test_a04_g9_commit_sha_gui_autoload_errors_and_transverse_dt` | **PASS (7/7 pruebas de reproducibilidad y GUI en 22.2 s)** — `v1.5.0-simav-fit` resuelve a `d93bd18...` en lugar de `b6ec478...` |
| **G10** | *(commit de cierre)* | Versión única `1.5.1` (`shared/__init__.py`, `pyproject.toml`), suite completa `pytest -q`, `verify` 9/9, instaladores `_v1.5.1.exe`, `Cierre_A04.md`, `AUDIT_PROGRESS.md`, `PROMPT_CLAUDE_AUDITORIA_A05_VERIFICACION_G.md`, etiqueta `v1.5.1-a04` y merge fast-forward a `master` | Suite completa + `verify` 9/9 + instalación silenciosa `_v1.5.1.exe` | **PASS** — 79 passed, 6 xfailed, 0 failed; `verify` 9/9 PASS; instaladores `_v1.5.1.exe` verificados con `git_dirty=False` y `git_hash == v1.5.1-a04^{commit}` |

---

## 3. Lo no reproducido localmente (verificación delegada a Auditoría A05 en Linux)

Esta estación de desarrollo corre en **Windows 11** (4 núcleos físicos / 4 lógicos, sin contenedor Linux activo en esta sesión). En consecuencia:

- Se verificó en Windows que `ParallelJacobianEvaluator` pasa explícitamente `mp_context=multiprocessing.get_context("spawn")`, que `A9` logra `3.03×` (`<= 4` núcleos físicos `<= 5` procesos) con calentamiento e hilos Numba idénticos, y que `simav_axisimetrico.py fit --workers 2` termina con código 0.
- La **ejecución nativa en Linux sin variables de entorno** (confirmando ausencia de `BrokenProcessPool` / `fork() called from a process already using GNU OpenMP` en la suite completa `pytest -q`) queda explícitamente verificada como tarea prioritaria en `docs/PROMPT_CLAUDE_AUDITORIA_A05_VERIFICACION_G.md`.

---

## 4. Próximos pasos (Bloque E3 — fuera del alcance de `v1.5.1-a04`)

Una vez que la Auditoría A05 valide `v1.5.1-a04` en Linux:
1. Depositar los 6 archivos reales de exportación del grupo en `tests/fixtures/gas_data/` para activar las 6 pruebas `xfail`.
2. Ejecutar **SIMAV-Fit** sobre 3–5 formas de onda experimentales reales del ICF-UNAM (SF₆ y N₂ primero) para cerrar **M9** bajo `docs/es/Criterios_Tablas_de_Gas.md` y etiquetar `gaspack-<gas>-v1.0`.
3. Abordar las mejoras opcionales del Bloque E3 (`v1.6.0-e3`): emulador GPU, inferencia bayesiana MCMC, ajuste global multipresión y paso de relajación dieléctrica en modo de coeficientes fijos con `pui > 1`.
