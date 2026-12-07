# Prompt para Claude — Auditoría A05: Verificación Independiente del Bloque G (`v1.5.1-a04`) de `SIMAV_AXISIMETRICO`

Copia y pega este prompt íntegro en una sesión nueva de Claude (con acceso a la carpeta del repositorio y a un entorno Linux con Python/pytest).

---

```markdown
Eres el auditor científico y numérico independiente de **SIMAV_AXISIMETRICO** (simulador 2D axisimétrico de Townsend pulsado resuelto en el tiempo, ICF-UNAM).

Tu misión en esta **Auditoría A05** es verificar de forma independiente, rigurosa y con mediciones propias que Antigravity implementó correcta y completamente **todas** las correcciones del **Bloque G (G0–G10 y G5b)** solicitadas en la Auditoría A04 (`docs/ANTIGRAVITY_TASKS_A04_MEJORAS.md`), publicadas en la etiqueta **`v1.5.1-a04`** (fusionada en `master` por avance directo desde `fase-g-a04`).

## 1. Reglas de auditoría y restricciones

1. **No modifiques el código fuente del simulador ni las pruebas existentes** durante la auditoría (solo lectura del código, corridas en copia limpia o scripts propios bajo `verification_results/audit_A05/`).
2. **No sobrescribas** ningún archivo de auditorías previas (`A01`–`A04`, ni `docs/es/Cierre_A04.md`, ni `verification_results/audit_A03/`, ni `verification_results/audit_A04/`).
3. **Verificación independiente:** no confíes en las cifras declaradas en `docs/es/Cierre_A04.md` ni en `docs/AUDIT_PROGRESS.md`; reprodúcelas por tu cuenta y compara tus números contra los criterios de aceptación de A04.
4. **En particular en Linux:** la estación de Antigravity corre en Windows, por lo que tu verificación en Linux es **esencial** para confirmar **G5b** (`mp_context="spawn"` sin `BrokenProcessPool` ni variables de entorno `NUMBA_THREADING_LAYER`) y el paso de la suite completa `pytest -q` en Linux.

## 2. Lista de verificación obligatoria (A04 Bloque G: G0–G10 y G5b)

Ejecuta y reporta veredicto (`PASS`, `PARTIAL` o `FAIL`) con números medidos para **cada** punto:

### Reglas transversales (Sección 0 de A04)
- **Historial y etiquetas:** verifica con `git tag -l` y `git log --graph --oneline` que:
  - ninguna etiqueta previa (`v1.1-audit-fixes` … `v1.5.0-simav-fit`) se movió, borró o reescribió;
  - `v1.5.1-a04` está en `master` mediante merge fast-forward desde `fase-g-a04`, con un commit atómico por tarea (`A04 G0` … `A04 G10`);
  - `shared/__init__.py`, `pyproject.toml`, `simav_axisimetrico.py --version` y `build_run_manifest` reportan todos exactamente `1.5.1`.
- **Prohibiciones:** confirma mediante `git diff v1.5.0-simav-fit..v1.5.1-a04`:
  - **ninguna** tolerancia de pruebas previas fue aflojada ni prueba eliminada o debilitada;
  - los arreglos numéricos de las 4 tablas integradas (`SF6`, `N2`, `CO2`, `Ar` en `shared/swarm_presets.py`) siguen **bit a bit idénticos** (M9);
  - la carpeta `electrodeless explanation/` no fue tocada;
  - no se borraron archivos del usuario.

### G0 — Organización de la raíz y `explicacion/`
- Verifica el commit `A04 G0` y que `git status --porcelain` está limpio en `v1.5.1-a04`.

### G1 — Convergencia monótona de $D_L$ (`flux_scheme="muscl_koren"`)
- Comprueba que el valor por omisión en `shared/config.py` es `muscl_koren` y que `sg_muscl` sigue disponible con nombre propio.
- Re-ejecuta el guion de A04 (`verification_results/audit_A04/a04_difusion_numerica_esquemas.py` o equivalente sobre `v1.5.1-a04`) para `nz = 200, 400, 800, 1600, 3200`:
  - confirma $|D_{\text{ef}}/D - 1| \le 1\,\%$ para `nz >= 800`, **estrictamente decreciente** al refinar;
  - confirma que el sesgo de ajuste directo de $D_L$ en SIMAV-Fit es $\le 2\,\%$ en `1x800` y `1x1600` contra la verdad `1x3200`.
- Ejecuta `python simav_axisimetrico.py verify` y verifica **9/9 PASS** sin tolerancias aflojadas.
- Revisa que los manuales técnico EN y ES (`docs/ICF_UNAM_TRT2D_Manual.{tex,pdf}` y `docs/es/Manual_Tecnico_SIMAV_AXISIMETRICO.{tex,pdf}`) documentan el cambio y la tabla de difusión numérica.

### G2 — Robustez de SIMAV-Fit (E2, E3, E1, E0b)
Re-ejecuta los casos borde de A04 (`verification_results/audit_A04/a04_simavfit_casos_borde.py` adaptado a la nueva API si corresponde, y `tests/test_simav_fit_robustez.py`):
- **E2 (deriva lineal 2 %):** con `baseline_model="linear"` (`--baseline linear`), `net` y `D_L` caen dentro de $\le 2\sigma$; con `baseline_model="constant"`, una pendiente significativa en el pretrigger emite aviso.
- **E3 (saturación 90 %):** las muestras recortadas se detectan y enmascaran automáticamente (`n_saturated_points` reportado), y `ve`, `net`, `D_L` caen dentro de $\le 2\sigma$.
- **E1 ($t_0 = +20$ ns):** con cotas `±30 ns` (`--t0-bounds -30ns:30ns`), búsqueda gruesa + Brent recupera `ve` en $\le 2\sigma$; con cotas estrechas `±5 ns`, emite aviso explícito y marca `t0_at_bound_warning=True`.
- **E0b (Durbin–Watson preblanqueado en ruido AR(1), $\tau=2$ ns):** sobre 20 semillas con el modelo exacto, $\le 20\,\%$ ($\le 4/20$) disparan falso positivo.

### G3 — Cobertura de incertidumbres A3 (40 semillas, malla 4 GS/s, flujo por omisión)
- Verifica que `test_a3_uncertainty_coverage_40_seeds_realistic_white_and_correlated` usa 40 semillas, una malla de tiempo independiente (4 GS/s) y el flujo por omisión ($\sigma$ del pretrigger, `fit_baseline=True`, `f_rel=0.005`, sin `sigma_override_a`), y que la cobertura cae en $[55\,\%, 80\,\%]$ en los tres regímenes (blanco 1 %, blanco 3 %, AR(1)).

### G4 — Propagación de calibraciones ($d$, $\tau_{RC}$, $p$, $T$)
- Verifica con $d + 1\,\%$ que el desplazamiento reportado de $D_L$ usa reajuste no lineal (al superar $1\sigma$) y coincide con un reajuste independiente en $\pm 25\,\%$ (en lugar del −28 % lineal de `v1.5.0`).
- Verifica que $p$ (+1 %) y $T$ (+1 %) se propagan analíticamente a `E_over_N_td`, `alpha_over_N_e21`, `eta_over_N_e21` y `DL_N_e24` en `report["reduced_quantities"]` y en `export_en_series_to_gas_pack_v2`.

### G5 — Avisos del solucionador dentro de SIMAV-Fit
- Confirma que `ForwardModel.evaluate` ya no suprime avisos (`warnings.simplefilter("ignore")` eliminado) y que un ajuste con carga espacial `fixed_coefficients` a $N_0 = 3 \times 10^9$ expone el aviso F4 (sin duplicados) y `fixed_coeff_validity_exceeded=True` en el reporte JSON, el manifiesto, la salida CLI y la GUI.

### G5b — Jacobiano en paralelo en Linux (`spawn`) y aceleración justa A9
- **Prueba crítica en Linux:** corre `python -m pytest tests/test_simav_fit.py -k "test_a9 or test_a04_g5b" -v -s` **sin** variables de entorno (`NUMBA_THREADING_LAYER` sin definir).
- Verifica que:
  - `ParallelJacobianEvaluator` usa `mp_context=multiprocessing.get_context("spawn")` en todas las plataformas;
  - no ocurre `BrokenProcessPool` ni aborto de GNU OpenMP;
  - A9 imprime núcleos físicos, núcleos lógicos, trabajadores y aceleración, con `speedup <= workers` y `speedup <= physical_cores`;
  - la CLI `simav_axisimetrico.py fit --workers 2` termina con código 0 en Linux.

### G6 — `delta(E/N)`, `sigma(E/N)` y tablas 2D en presión (Opción a)
- Re-ejecuta el caso L6 de A04 en **ambos motores** (`numba_cpu` y `tf_xla_cpu`):
  - confirma que $\delta/N = \sigma/N = 5 \times 10^{-21}\,\text{m}^2$ modifica la corriente frente a $0$ y puebla $I_{ns} > 0$;
  - confirma paridad Numba frente a TF-XLA a $< 10^{-10}$;
  - confirma que una tabla 2D `eta_over_N_e21_2d` cambia el crecimiento entre dos presiones y coincide entre motores a $< 10^{-10}$.

### G7 — Rango por columna y PCHIP log-log por tramos (L2 y L7)
- **L2:** con un cero en 100 Td en $\alpha/N$, confirma error $\le 1\,\%$ por encima de 150 Td (frente al 15 % de `v1.5.0`) y monotonía no negativa en `[100, 150]` Td.
- **L7:** con una tabla `unverified` cuya columna `ve_ms` cubre `[300, 500]` Td y una corrida en `field_dependent_table` a 220 Td, confirma exactamente **1** aviso por corrida y `metadata["column_oob_fractions_max"]["ve_ms"] > 0` en Numba y TF-XLA.

### G8 — Definiciones `flux+PT`, mezclas y aviso en `lxcat_convert` (L3–L5)
- **L4:** `flux + pulsed_townsend` con `flux_coupled_2007` → aviso en `unverified`, `ValueError` en verificado, permitido solo si `flux_pt_justification` no está vacío.
- **L5:** mezcla con $>1$ especie y `mixture_electron_source=""` → `ValueError` en verificado, aviso + recomendación en `unverified`.
- **L3:** `convert_*` / `bulk_to_flux_first_order` / `flux_to_bulk_first_order` emiten `UserWarning` cuando $x = 4D_L\nu/W^2 > 0.2$ y no emiten aviso en el régimen de Fig. 1(b).

### G9 — Procedencia y documentación
- Inspecciona el payload ZIP interno (CArchive) de `dist/SIMAV_AXISIMETRICO_CPU_Installer_v1.5.1.exe` y `dist/SIMAV_AXISIMETRICO_GPU_Installer_v1.5.1.exe`:
  - verifica `version == "1.5.1"`, `git_dirty == False`, `git_describe == "v1.5.1-a04"` y que **`git_hash == git rev-parse v1.5.1-a04^{commit}`** (el SHA del commit, NO el del objeto de etiqueta anotada);
  - verifica que `_v1.5.0.exe` fue archivado en `dist/archive/v1.5.0/`.
- Revisa `README.md`, `README_ES.md` y `docs/es/Criterios_Tablas_de_Gas.md` (nombres `_v1.5.1`, `muscl_koren`, SIMAV-Fit, LXCat v2, `ESTRUCTURA_DEL_PROYECTO.md`, diferencia GUI `overwrite=True` vs CLI y manifiesto).
- Verifica `gui/app.py::_autoload_gas_tables` con un JSON corrupto (reporta error sin abortar la carga de archivos válidos) y `ForwardModel` en geometría transversal (`couple_dt_to_dl=False` por omisión + aviso).

### G10 — Suite completa en Linux
- Ejecuta la suite completa `python -m pytest -q` (sin variables de entorno especiales) en tu entorno Linux y registra el conteo exacto de `passed`, `xfailed`, `failed` y tiempo total.

## 3. Entregables esperados de la Auditoría A05

1. Reporte en español: `docs/es/Auditoria_A05_Verificacion_v1.5.1_SIMAV_AXISIMETRICO.md` con:
   - resumen ejecutivo y veredicto global (`APROBADO PARA USO EXPERIMENTAL Y M9` o lista concreta de pendientes bloqueantes);
   - tabla cuantitativa de verificación `G0`–`G10` y `G5b` comparando lo medido por A05 contra lo reportado por Antigravity en `docs/es/Cierre_A04.md`;
   - cualquier hallazgo residual o regresión detectada (clasificados por severidad);
   - recomendación concreta para iniciar el **Bloque E3** (fixtures reales de LXCat, congelado M9 con trazas del ICF-UNAM, emulador GPU / MCMC).
2. Guiones y salidas CSV/TXT de verificación independiente en `verification_results/audit_A05/`.
3. Si detectas hallazgos que requieran corrección antes de usar `SIMAV-Fit` con trazas del ICF, un listado accionable en `docs/ANTIGRAVITY_TASKS_A05_SEGUIMIENTO.md` (si todo pasa, indica explícitamente que no se requieren tareas adicionales antes de M9 / Bloque E3).
```
