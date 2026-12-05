# Prompt para Antigravity — Fase D: recomendaciones de la reauditoría (2026-12-04)

> Copie todo el bloque siguiente en Antigravity, en modo Planning.

---

Eres el responsable de implementar las recomendaciones sustantivas de la reauditoría de SIMAV_AXISIMETRICO. Trabaja de forma autónoma, una tarea a la vez, con estas reglas.

## Reglas generales

1. **Lee primero**, completos y en este orden:
   - `docs/es/Reauditoria_SIMAV_AXISIMETRICO_2026-12-04.md` (fuente de verdad de esta fase);
   - `docs/AUDIT_PROGRESS.md`;
   - `docs/RESUME_HERE_2026-12-04_REAUDITORIA.md`.

   **Revisa cada recomendación antes de implementarla.** Reproduce el problema con el script indicado. Si no lo reproduces, o si el criterio de aceptación es incompatible con el código actual, no lo implementes: regístralo como "No reproducido" en `docs/AUDIT_PROGRESS.md` con la evidencia y pasa a la siguiente tarea.

2. **D0 — Estado inicial limpio.** Ejecuta `git status`. Lo esperado es:
   - **Cambios de solo espacios en blanco** en:
     - `docs/ICF_UNAM_TRT2D_Manual.tex`;
     - `packaging/install_cpu.ps1`;
     - `packaging/install_gpu.ps1`.

     Verifícalo con `git diff --ignore-all-space` y haz un commit `chore: normalize line endings/BOM`.
   - **Archivos nuevos de la reauditoría:**
     - `docs/es/Reauditoria_SIMAV_AXISIMETRICO_2026-12-04.md`;
     - `docs/es/Presentacion_SIMAV_AXISIMETRICO_ICF_UNAM.pptx`;
     - `docs/es/presentacion_fuente/`;
     - `docs/ANTIGRAVITY_TASKS_REAUDITORIA.md`;
     - `docs/RESUME_HERE_2026-12-04_REAUDITORIA.md`;
     - `verification_results/reaudit_2026-12-04/`.

     Haz un commit `docs: add independent re-audit (2026-12-04)` sin modificarlos.

   Si hay cualquier otro cambio, detente y repórtalo.

3. **Prueba antes de corregir.** Por cada tarea:
   1. escribe primero la prueba de aceptación que falla;
   2. corrige el código;
   3. corre la prueba nueva y luego `python -m pytest -q`;
   4. haz un commit por tarea: `Phase D: Rk <resumen>`.

4. **Prohibido:**
   - aflojar tolerancias existentes;
   - borrar o debilitar pruebas;
   - cambiar valores numéricos de las tablas de gas;
   - tocar `electrodeless explanation/`;
   - borrar archivos del usuario (muévelos a `_to_delete/`);
   - hacer cambios cosméticos o de estilo fuera de lo que pide cada tarea.

5. **Bitácora.** Después de cada tarea, agrega una fila a `docs/AUDIT_PROGRESS.md` con: fecha, ID, archivos, prueba agregada y resultado.

6. **Reanudación.** Si te interrumpes, al volver:
   1. ejecuta `git log --oneline -15` y `git status`;
   2. lee la bitácora;
   3. descarta trabajo parcial no committeado con `git stash` (no lo borres);
   4. continúa en la primera tarea sin fila "PASS".

7. **Al final de la fase:**
   1. corre `python simav_axisimetrico.py verify` (debe dar 9/9) y la suite completa;
   2. actualiza la sección de pendientes de `docs/AUDIT_PROGRESS.md`;
   3. crea la etiqueta `v1.3-reaudit-fixes`.

## Tareas (en este orden)

### D1 — R1: regenerar los instaladores (prioridad alta)

- **Problema:** `dist/Simav3D_CPU_Installer.exe` y `dist/Simav3D_GPU_Installer.exe` son anteriores a las correcciones. El `.exe` incrusta `simav_axisimetrico_payload.zip` con el código viejo.
- **Hacer:**
  - En `packaging/build_installers.py`:
    - usar los nombres `SIMAV_AXISIMETRICO_CPU_Installer.exe` y `SIMAV_AXISIMETRICO_GPU_Installer.exe`;
    - escribir el `git_hash` de `HEAD` (y si hay cambios sin commit) en `bundle_meta` y en el marcador `.simav_installed`;
    - abortar el build si hay cambios sin commit en archivos `.py`.
  - Regenerar ambos instaladores.
  - Mover los `.exe` viejos a `dist/_to_delete/`.
- **Aceptación:**
  - Una prueba en `tests/test_reproducibility.py` construye el payload (sin PyInstaller) y comprueba que contiene `simav_axisimetrico.py`, `shared/reference_1d.py` y el `git_hash` actual.
  - Los nombres de los instaladores en los manuales (en inglés y en español) coinciden con los archivos generados.
  - Si puedes ejecutar el instalador con `--silent --no-pip` en una carpeta temporal, verifica que el código extraído coincide con `HEAD`.

### D2 — R2: el estimador de distorsión debe usar el máximo durante la corrida (prioridad alta)

- **Problema:** `cpu_version/solver.py` (cerca de la línea 728) y `cpu_version/tf_xla_solver.py` (cerca de la 1136) calculan `estimated_sc_field_distortion` con los portadores **al final** de la corrida.
  - Preset `deUrquijo2007_Fig4_IonDrift` sin Poisson: con `t_end_ns=110` da 1.24 × 10⁻²; con `t_end_ns=24000` da 1.56 × 10⁻⁴. Subestima 79×.
- **Hacer:** en ambos motores, acumular en cada muestra de salida el máximo de `max(∫n_p dV, ∫(n_ν+n_s) dV, ∫n_e dV)` y usar ese máximo en la fórmula existente. No cambies la fórmula ni el umbral de 2 %.
- **Aceptación:**
  - Las estimaciones con 110 ns y con 24 000 ns coinciden dentro de 5 % en Numba y en TF.
  - Con `n0_electrons = 2e6`, el aviso se dispara en ambas duraciones.
  - Prueba en `tests/test_audit_p8.py`.

### D3 — R3: TF diverge en modo tabla con `poisson_update_interval > 1` (prioridad media)

- **Reproducción:**
  - `make_gas_default_config("SF6", pressure_torr=50, en_td=361, gap_d_cm=2)`;
  - malla 24 × 128, `pulse_type="dirac_delta"`, `n0_electrons=3e8`, `back_diffusion_model="ideal"`;
  - `space_charge.enabled=True`, `swarm_scaling_mode="field_dependent_table"`, `poisson_update_interval=4`;
  - `t_end_ns=140`, `output_samples=200`.

  Con `tf_xla_cpu` lanza `FloatingPointError` a 69.7 ns; `numba_cpu` termina. Con `fixed_coefficients` y `pui=4`, la paridad es 8 × 10⁻¹⁶.
- **Hacer:**
  1. Encontrar qué cantidad de modo tabla (coeficientes, movilidades, tensores o paso de tiempo) usa TF con campos o coeficientes desfasados entre resoluciones de Poisson, y compararlo con `_run_numba`.
  2. Corregirlo para que TF haga lo mismo que Numba.
  3. Revisar que la corrida de Numba sea físicamente razonable: finita, con distorsión pico comparable a la de `pui=1`.
  4. Si no se puede igualar, rechazar `field_dependent_table` con `pui>1` en `SpaceChargeConfig`/`SimulationConfig.validate()` para **ambos** motores, con un mensaje claro.
- **Aceptación:**
  - Paridad de I_Sato TF/Numba < 1e-3 RMS en ese caso, o rechazo explícito en ambos motores.
  - Prueba en `tests/test_gpu_and_batch.py`.

### D4 — R4: E/N fuera de rango en las tablas (prioridad media)

- **Problema:** con carga espacial fuerte en SF6, el E/N local baja a 137–145 Td y la tabla empieza en 150 Td; los valores se recortan en silencio. Además el `UserWarning` se emite en cada resolución de Poisson.
- **Hacer:**
  - En `GasSwarmTable.evaluate_si`, devolver o contar la fracción de puntos fuera de rango sin emitir el aviso en cada llamada.
  - En ambos motores:
    - acumular la fracción máxima de celdas fuera de rango y el tiempo total con alguna celda fuera de rango;
    - guardarlos en `metadata['en_out_of_range_fraction_max']` y `metadata['en_out_of_range_time_s']`;
    - emitir **un** aviso por corrida.
  - No cambies los valores de las tablas.
- **Aceptación:**
  - En el caso SF6 de D3 con `pui=1`, la métrica es mayor que 0 y hay exactamente un aviso por corrida.
  - En un caso sin carga espacial, la métrica es 0.
  - Prueba en `tests/test_physics_core.py`.

### D5 — R5: separar la convención de ε₀ entre Thomson–Loeb y Robin (prioridad media)

- **Problema:** con los mismos parámetros, los dos modelos dan distinta carga colectada:

  | Caso | Thomson–Loeb (`v_inj = √(2eε₀/m)`) | Robin (`v_th = √(8eε₀/πm)`) |
  |---|---|---|
  | SF6 | 0.644 | 0.616 |
  | Ar | 0.207 | 0.188 |

  Un parámetro ajustado con un modelo no se transfiere al otro.
- **Hacer:**
  - Agregar `LaserCathodeConfig.robin_thermal_energy_ev: float | None = None`. Si es `None`, usar el comportamiento actual (ε₀ como k_BT) para no cambiar resultados.
  - Usar ese valor en `compute_escape_probability` / `v_th`.
  - Registrar `back_diffusion_model`, `epsilon_0_ev`, `robin_thermal_energy_ev` y la velocidad efectiva en el manifiesto.
  - Documentar ambas convenciones en la sección de retrodifusión del manual (inglés y español).
  - Exponerlo en la GUI solo cuando el modelo sea `robin`.
- **Aceptación:**
  - Con `None`, los resultados son idénticos a los actuales (prueba de regresión).
  - Con un valor explícito, cambia v_th como se espera.
  - El manifiesto contiene los campos.

### D6 — R6: error de malla en el preset de la Fig. 5 (prioridad media)

- **Problema:** con la malla nativa (nz = 250), I_p tiene 1.38 % RMS contra `positive_ion_diffusion_analytical`; `verify` solo pasa (0.45 %) porque fuerza nz = 750.
- **Hacer:**
  1. Medir el error con nz de 250, 500, 750 y 1000.
  2. Fijar en el preset la nz mínima que dé < 0.5 %.
  3. Hacer que `verify` use la malla nativa del preset (sin sobrescribirla).
- **Aceptación:**
  - `deUrquijo2007_Fig5_IonDiff` con su malla nativa da < 0.5 % desde t = 0 con ambas condiciones de frontera en el ánodo.
  - Prueba en `tests/test_physics_core.py`.
  - El tiempo de `verify` aumenta como máximo 2×.

### D7 — R7: imagen Docker GPU alineada con el lockfile (prioridad media)

- **Problema:** `Dockerfile.gpu` usa `tensorflow:2.18.0-gpu` con `numpy<2.1`; `requirements-gpu.lock` fija TF 2.22.0 y NumPy 2.5.1.
- **Hacer:** una de dos opciones.
  - **(a)** Usar la imagen base de TF del mismo número que el lock e instalar con `pip install -r requirements-gpu.lock`.
  - **(b)** Crear `requirements-docker-gpu.lock` con la pila real de la imagen (TF 2.18 y NumPy < 2.1) y probar la suite con ella.

  Documentar la opción elegida en ambas guías.
- **Aceptación:** la prueba `test_p7_lock_files_and_dockerfile_gpu_numpy_pin` (ampliada) comprueba que cada versión fijada en el Dockerfile coincide con el lock que este instala.

### D8 — R8: dominio del extractor de v_e (prioridad baja)

- **Problema:** `_extract_drift_velocity_midpoints` da +225 % a +477 % de error si α < η, y −0.05 % a −3.8 % para (α−η) entre 0.8 y 8 cm⁻¹ con FWHM de 5 a 15 ns (medido sobre formas de onda analíticas exactas).
- **Hacer:**
  - Agregar el parámetro `net_ionization_m1` (opcional).
  - Lanzar `ValueError` si `net_ionization_m1 * d <= 0`.
  - Documentar en el docstring el dominio y el sesgo medido.
  - No usar esta función en un ajuste a datos experimentales.
- **Aceptación:** una prueba con formas de onda analíticas exige el error con α < η y un sesgo < 1 % para (α−η) ≤ 0.8 cm⁻¹ con FWHM ≤ 15 ns.

## Entrega

- Un commit por tarea.
- La bitácora actualizada.
- Etiqueta `v1.3-reaudit-fixes`.
- Un resumen final en `docs/es/Cierre_Fase_D.md` con:
  - qué se implementó;
  - qué se marcó como "No reproducido" o "Rechazado" y por qué;
  - los números de aceptación medidos.

Pendientes que **no** son de esta fase (decisión del grupo):
- elegir fuentes LXCat para las tablas de gas (M9);
- recuperar el archivo de entrada Fortran de la Fig. 8;
- renombrar la carpeta del proyecto.
