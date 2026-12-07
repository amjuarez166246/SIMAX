# Prompt para Antigravity — Auditoría A03: correcciones F1–F6, LXCat v2 (E1.1) y SIMAV-Fit (E2)

> Pegar todo el bloque siguiente en Antigravity, en modo Planning.
> Fuente de verdad: `docs/es/Auditoria_A03_Fase_D_LXCat_v1_y_Hoja_Ruta_E_2026-12-06.md`.
> Estado auditado: `HEAD = 152ceb9` (Fase E1, LXCat v1) sobre `v1.3-reaudit-fixes` (`998a1df`).

---

Eres el responsable de implementar las recomendaciones de la **Auditoría A03** de SIMAV_AXISIMETRICO. Trabaja de forma autónoma, una tarea a la vez, siguiendo estas reglas.

## 0. Reglas generales

1. **Preserva la versión anterior; no la reescribas.**
   - Antes de cualquier cambio, crea la etiqueta `v1.3.1-lxcat-v1` sobre `152ceb9`. Es el estado que auditó A03.
   - Trabaja en la rama nueva `fase-e-a03`, creada desde `152ceb9`.
   - **No muevas, borres ni reescribas** las etiquetas existentes (`v1.1-audit-fixes`, `v1.2-rename`, `v1.2-es-docs`, `v1.3-reaudit-fixes`, `v1.3.1-lxcat-v1`) ni el historial de `master`.
   - Al cerrar F0–F6 crea la etiqueta `v1.4.0-a03`; al cerrar E2, `v1.5.0-simav-fit`. Haz merge a `master` solo con fast-forward desde la rama.
2. **Una sola fuente para el número de versión.** Define `__version__` en `shared/__init__.py`, sincronizado con `pyproject.toml`. Debe leerse en:
   - el manifiesto de cada corrida;
   - `installer_variant.json` y `installer_build_meta.json`;
   - `simav_axisimetrico.py --version`.
   
   Hoy los instaladores dicen `"version": "1.2.0"` aunque contienen el código de `152ceb9`.
3. **Primero la prueba, después la corrección.** Por cada tarea:
   1. reproduce el problema con una prueba que falle;
   2. corrige;
   3. corre la prueba nueva y luego `python -m pytest -q`;
   4. haz **un commit por tarea**, con el mensaje `A03 F<n>: <resumen>` o `A03 E1.1-<n>` / `A03 E2-<n>`.
4. **Prohibido:**
   - aflojar tolerancias existentes;
   - borrar o debilitar pruebas;
   - cambiar valores de las tablas de gas integradas;
   - tocar `electrodeless explanation/`;
   - borrar archivos del usuario (muévelos a `_to_delete/` solo si esta guía lo pide);
   - hacer cambios cosméticos o de estilo fuera de lo que pide cada tarea.
5. **Archivos sueltos en la raíz** (`README-1.md`, `Presentacion_..._5_DIc_2026.pptx`, `ANTIGRAVITY_TASKS_REAUDITORIA.md`, `RESUME_HERE_2026-12-04_REAUDITORIA.md`, `Reauditoria_...md`): **no los toques**. Lístalos en la bitácora y deja que el usuario decida.
6. **Bitácora.** Agrega una fila por tarea en `docs/AUDIT_PROGRESS.md` con: fecha, ID, archivos, prueba y números medidos.
7. **Si te interrumpes:**
   1. revisa `git log --oneline -15`, `git status` y la bitácora;
   2. guarda el trabajo parcial con `git stash` (no lo borres);
   3. retoma en la primera tarea sin "PASS".
8. **Cierre:**
   1. `python -m pytest -q` en verde y `python simav_axisimetrico.py verify` en 9/9;
   2. recompila los PDF EN/ES si tocaste los manuales;
   3. escribe `docs/es/Cierre_A03.md` con lo hecho, lo no reproducido y los números de aceptación.

---

## F — Correcciones de la Auditoría A03 (etiqueta `v1.4.0-a03`)

### F0 — Higiene del repositorio (prioridad alta, previa a todo)

- Haz commit, sin modificarlos, de:
  - `ajuste_datos_experimentales/`;
  - `docs/RESUME_HERE_2026-12-04_REAUDITORIA.md` (ya modificado);
  - la versión reparada de `docs/es/Presentacion_SIMAV_AXISIMETRICO_ICF_UNAM.pptx` con su fuente;
  - los archivos A03 que dejó Claude en `docs/es/` y `docs/`.
  
  Mensaje: `docs: add audit A03 deliverables and pending session files`.
- `shared/verification.py` aparece modificado solo por finales de línea (CRLF), a las 22:15 del 6 de diciembre.
  - Verifica con `git diff --ignore-cr-at-eol --stat` que no hay cambio de contenido y restáuralo con `git checkout -- shared/verification.py`.
  - Agrega un `.gitattributes` con `*.py text eol=lf`, `*.md text eol=lf`, `*.json text eol=lf` y `*.tex text eol=lf`, para que un editor de Windows no vuelva a "ensuciar" el árbol. Esto afectaría la guarda de F1.
- **Aceptación:** `git status --porcelain` sin entradas `M`; `git diff --stat v1.3.1-lxcat-v1 -- '*.py'` vacío.

### F1 — Instaladores construidos desde el commit exacto (prioridad alta)

**Hallazgo A03.** Los `.exe` de `dist/` contienen el código de `152ceb9` (los 55 `.py` son idénticos), pero:
- dicen `"git_dirty": true` y `"version": "1.2.0"`;
- el ZIP se arma con archivos del **árbol de trabajo**, no del commit;
- la guarda solo revisa archivos `.py`. Datos que cambian resultados (`shared/gas_data/*.json`, `requirements-*.lock`, `docs/`) pueden quedar sin commit dentro del instalador sin que nada lo detecte.

**Hacer** en `packaging/build_installers.py`:
- Construir el payload con `git archive <commit>` (por defecto, la etiqueta o `HEAD`), nunca desde el árbol de trabajo.
- Abortar si **cualquier** archivo que va al payload tiene cambios sin commit. No limitarlo a `.py`.
- Escribir en `installer_build_meta.json`:
  - `version` (de `__version__`);
  - `git_describe`;
  - `git_hash`;
  - `git_dirty=false`;
  - SHA-256 de cada archivo del payload.
- Nombre versionado: `dist/SIMAV_AXISIMETRICO_{CPU,GPU}_Installer_v<version>.exe`. Los instaladores anteriores van a `dist/archive/<version_anterior>/`, sin borrarlos.

**Aceptación:**
- Una prueba nueva construye el payload desde un commit, modifica un `.json` de `shared/gas_data/` en el árbol de trabajo y comprueba que el payload **no** contiene esa modificación y que el build aborta.
- Al extraer el ZIP de los `.exe` nuevos, `installer_build_meta.json` dice `git_dirty: false` y la versión es `1.4.0`.

### F2 — LXCat v1: errores silenciosos del lector (prioridad alta; corrección mínima antes de E1.1)

**Hallazgo A03** (`verification_results/audit_A03/tarea2_parser_lxcat_v1.csv`): con 8 archivos de formato representativo, el lector actual:
- **rechaza** un CSV con encabezado `ve (m/s)` o `W (m/s)`: solo acepta "Drift velocity";
- **rechaza** la salida estilo BOLSIG+, que trae `Mobility *N` en lugar de velocidad;
- **rechaza** el formato por bloques de LXCat y la salida de LoKI-B;
- **importa con valores falsos sin avisar** cuando la tabla trae una columna "Total ionization freq. /N (m3/s)" antes de alpha/N: toma la frecuencia (m³/s) como α/N y α/N sale **1.17 × 10⁵ veces mayor**;
- **pone D_L = D_T = 0 sin error** cuando faltan las columnas de difusión.

**Hacer (corrección mínima):**
1. Asignación de columnas por coincidencia **exacta de cantidad y unidad**, no por subcadenas ("ionization" no debe capturar frecuencias). Una columna ambigua es error.
2. Las columnas obligatorias son E/N, α/N (o α_eff/N), v_e (o μN, que se convierte con v = μN·(E/N)·10⁻²¹) y N·D_L. Si falta una, es error. N·D_T solo puede faltar si la procedencia lo declara explícitamente (`dt_policy: "copy_DL" | "isotropic_D" | "missing"`).
3. **Rangos físicos de cordura** por cantidad, para detectar errores de unidad. Fuera de rango es error:

   | Cantidad | Rango aceptado |
   |---|---|
   | v_e | 10³–10⁷ m/s |
   | α/N, η/N | 10⁻²⁸–10⁻¹⁸ m² |
   | N·D | 10²⁰–10²⁸ m⁻¹ s⁻¹ |
   | D/μ | 0.01–100 V |

4. `import-gas --status` debe tener `unverified` por defecto (hoy es `verified_lxcat`).

**Aceptación:** una prueba parametrizada con los 8 casos del CSV de A03 da:
- error explícito o importación correcta en cada caso;
- **ningún** caso importado con valores falsos;
- α/N exacta en el caso "BOLSIG+ con Drift velocity".

### F3 — `--gas-table` y manifiesto: que la tabla registrada sea la que se usa (prioridad alta)

**Hallazgo A03:**
- `run --gas-table` registra la tabla con `overwrite=True` por su **nombre**.
- El solucionador solo la consulta en modo `field_dependent_table`, buscándola por `space_charge.gas_table_name` o `swarm.gas_name`.
- En modo `fixed_coefficients` (el de todos los presets) la tabla no se usa, pero el manifiesto igual escribe `gas_table_provenance`, lo cual es una procedencia falsa.
- Si el nombre no coincide, la importación se ignora sin aviso.
- `check_table_model_consistency` no se llama en ninguna parte del flujo de ejecución (solo en pruebas).

**Hacer:**
- `run --gas-table` debe fallar si:
  - el nombre de la tabla no coincide con el gas de la configuración; o
  - el modo es `fixed_coefficients` sin la opción explícita `--coefficients-from-table`. Con esa opción se evalúa la tabla en el E/N de la configuración, se escriben α, η, v_e, D_L y D_T en `SwarmConfig` y se registra en el manifiesto.
- El manifiesto distingue `gas_table_used: true|false` y guarda el SHA-256 del **contenido numérico** de la tabla (no solo del archivo de origen).
- Llamar a la verificación de consistencia en `validate()` (ver la matriz de E1.1-4).

**Aceptación:**
- Tres pruebas: nombre que no coincide → error; `fixed_coefficients` sin la opción → error; con la opción → los coeficientes usados coinciden con la tabla a 10⁻¹².
- El manifiesto de una corrida `fixed_coefficients` sin tabla no contiene procedencia de tabla.

### F4 — Validez física del modo `fixed_coefficients` con carga espacial fuerte (prioridad media)

**Hallazgo A03** (`r3_casos_borde_carga_espacial.csv`, `r3_convergencia_dt_carga_espacial.csv`):
- Con N₀ = 3 × 10⁹ y 10¹⁰, ambos motores terminan sin error y convergen en Δt: CFL 0.4 contra 0.1 difiere < 0.5 %.
- La distorsión de pico llega a ΔE/E₀ = 6.3 y 20. Con esa distorsión, coeficientes fijos al E/N nominal no tienen sentido físico, y el código no lo advierte.

**Hacer:**
- Si `swarm_scaling_mode == "fixed_coefficients"` y la distorsión de pico supera 0.10, emitir **un** aviso por corrida y escribir `metadata["fixed_coeff_validity_exceeded"] = True`.
- Si la telemetría de E/N fuera de rango de la tabla (R4) supera 1 % de las celdas, también avisar.

**Aceptación:** una prueba con N₀ = 3 × 10⁹ en SF₆ (24 × 128) dispara el aviso en Numba y TF; con N₀ = 3 × 10⁷ no lo dispara.

### F5 — Guarda del extractor de v_e (prioridad baja)

**Hacer:** convertir `net_ionization_m1` en argumento **obligatorio** de `_extract_drift_velocity_midpoints`. Hoy la guarda solo actúa si quien llama lo pasa.

**Aceptación:** llamar sin ese argumento da `TypeError`; las llamadas de la Fig. 1 siguen pasando.

### F6 — `Dockerfile.gpu`: sin duplicar TensorFlow/CUDA (prioridad baja)

**Hacer:** como la imagen base ya trae `tensorflow==2.22.0` con CUDA, instalar desde el lock **excluyendo** la línea de `tensorflow[and-cuda]` (por ejemplo, con un `requirements-gpu-docker.lock` generado del lock sin esa línea). Que la prueba compruebe que la versión de TF de la imagen base y la del lock coinciden.

**Aceptación:** `docker build` (si hay Docker disponible) sin descargar wheels de CUDA; la prueba P7 ampliada en verde.

---

## E1.1 — LXCat v2 (etiqueta parcial `v1.4.1-lxcat-v2`)

**Objetivo:** que el grupo pueda importar, sin editar a mano, las fuentes reales que usará para cerrar M9:
- la base UNAM de LXCat (Townsend pulsado);
- BOLSIG+;
- Magboltz;
- LoKI-B;
- CSV propios.

En todos los casos, con procedencia por columna y definición física explícita.

1. **Lectores por formato** (`shared/lxcat_readers/`), sin heurísticas de subcadena:
   - `read_lxcat_swarm_legacy(path)`: archivo de bloques (`DATABASE:`, `SPECIES:`, `PROCESS:`, `COLUMNS:` y datos entre líneas de guiones). Cada bloque trae su propia malla de E/N.
   - `read_lxcat3_json(path)`: formato JSON de LXCat 3.
   - `read_bolsig_output(path, run_block=...)`: salida de BOLSIG+ con varios bloques; convierte μN → v_e y reconoce α/N y η/N de Townsend frente a frecuencias de colisión.
   - `read_lokib_swarm(path)`: salida de LoKI-B (campos reducidos tipo `RedField`, `RedMob`, `RedDiff`, `RedTow`, `RedAtt`).
   - `read_magboltz_table(path)`: tabla transcrita con incertidumbres (±%).
   - `read_csv_with_map(path, map.yaml)`: CSV con un archivo de mapeo explícito (columna → cantidad, unidad, definición).
   
   **Fixtures:** el grupo debe aportar **archivos reales** exportados (uno por formato) en `tests/fixtures/gas_data/`. Mientras no existan, las pruebas de cada lector se marcan `xfail` con un mensaje que lo pida. No inventes formatos.
2. **Esquema de gas-pack v2** (`schema_version: "2.0"`; carga también la v1):
   - **Procedencia por columna:** fuente, DOI, fecha de descarga, SHA-256 del archivo, definición (`bulk|flux`, `PT|SST`) e incertidumbre (columna o porcentaje).
   - **Columnas opcionales dependientes de E/N:** `delta_over_N` y `sigma_over_N` (desprendimiento y estabilización, hoy constantes), `K0_p(E/N)`, `K0_nu(E/N)` y `K0_ns(E/N)`. Las movilidades iónicas hoy son constantes; a 361 Td eso no es adecuado para SF₆.
   - **Dependencia en presión** opcional (`pressure_torr` como segundo índice) para gases con captura a tres cuerpos o dependiente de la presión.
   - **Mezclas:** las tablas electrónicas deben ser **de la mezcla** (medida o calculada con Boltzmann para esa composición); nunca promedio de gases puros. Las movilidades iónicas pueden usar la ley de Blanc **solo** si se declara la especie iónica.
3. **Malla unión e interpolación:**
   - combinar columnas con mallas de E/N distintas en la unión de las mallas;
   - cada columna conserva su propio rango válido;
   - fuera del rango de **una** columna, error en modo `verified` y aviso en modo `unverified`;
   - interpolación PCHIP en log-log para cantidades positivas, en lugar de spline cúbica natural con recorte a cero.
4. **Matriz de consistencia aplicada en `validate()`.** Es error en modo `verified` y aviso en `unverified`:

   | Tabla | Modo SIMAV compatible | Conversión disponible |
   |---|---|---|
   | `bulk` + `PT` (W, D_L, α_PT = ν/W) | `standard_drift` | a flux, para `flux_coupled_2007`: w ≈ W − (α−η)D_L (primer orden) |
   | `flux` + `SST` (w, α_SST) | `flux_coupled_2007` | a PT: ν = α_SST·W − D_L·α_SST² |
   | mezclada o sin especificar | ninguno en modo `verified` | — |
   
   Implementa las conversiones en `shared/lxcat_convert.py`, con pruebas contra la solución estacionaria exacta de la ecuación de continuidad: α_SST = [W − √(W² − 4D_Lν)]/(2D_L).
5. **GUI:**
   - al iniciar, cargar automáticamente `shared/gas_data/*.json` (sin `TEMPLATE_`);
   - mostrar una insignia de procedencia (unverified / verified / experimental_icf_unam) y la definición bulk/flux de cada tabla;
   - bloquear el botón "Correr" si la matriz de consistencia falla en modo `verified`.

**Aceptación de E1.1:**
- Cada lector, con su fixture real, reproduce los valores del archivo a 10⁻¹².
- Las conversiones bulk↔flux y PT↔SST reproducen la solución exacta a 10⁻¹⁰ con coeficientes constantes.
- Un gas-pack v2 de SF₆ con columnas de fuentes distintas se carga, valida e interpola sin valores negativos ni oscilaciones (prueba de monotonía en α/N).
- Cargar un gas-pack v1 sigue funcionando.

**Criterios para congelar las tablas de SF₆, N₂, CO₂ y Ar (cierre de M9)** — documentarlos en `docs/es/Criterios_Tablas_de_Gas.md`. El grupo decide; tú solo implementas los chequeos:
1. **Jerarquía de fuentes:**
   1. mediciones de Townsend pulsado de la base UNAM (W, D_L, α, η o α_eff);
   2. otra base medida (ETHZ, Dutton, LAPLACE) para llenar huecos;
   3. BOLSIG+ o Magboltz con un conjunto de secciones eficaces citado, solo para D_T y para extender el rango.
2. **Rango mínimo de E/N:** SF₆ 100–600 Td, N₂ 50–400 Td, CO₂ 50–400 Td, Ar 10–300 Td.
3. **Contraste independiente:** en ≥ 80 % de los puntos, W y α−η concuerdan con una segunda fuente dentro de la incertidumbre combinada; las diferencias se documentan.
4. **Prueba de cierre:** SIMAV-Fit con la tabla reproduce 3–5 formas de onda medidas en el ICF con χ²/gl ≤ 2 (ver E2).
5. **Congelado:**
   - `verification_status` en `verified_lxcat` o `experimental_icf_unam`;
   - revisión por dos personas del grupo (nombres y fecha en la procedencia);
   - etiqueta `gaspack-<gas>-v1.0`;
   - el SHA-256 del contenido, fijado en una prueba;
   - cualquier cambio exige una versión nueva del gas-pack.
6. **Citación y permisos de LXCat:** citar la base, el URL y la fecha. Si las tablas van dentro del instalador, permiso escrito del dueño de la base (UNAM) y aviso a LXCat.

---

## E2 — Módulo de ajuste SIMAV-Fit (etiqueta `v1.5.0-simav-fit`)

**Nombre:** paquete `simav_fit/` (no `fit/`, para evitar choques de importación con un nombre tan genérico); subcomando `simav_axisimetrico.py fit`; pestaña **SIMAV-Fit** en la GUI. Todo dentro del mismo repositorio y usando el mismo `run_cpu_simulation`, para que el modelo directo y el de ajuste no se separen.

### E2-1 Estructura

```
simav_fit/
  io.py            # lectura de trazas: CSV genérico (t, I), CSV de osciloscopio con encabezado (Tektronix/Keysight/LeCroy exportado a CSV), .npz; unidades explícitas
  preprocess.py    # línea base y sigma del pretrigger, autocorrelación del ruido, máscaras (artefacto de disparo), resta de disparo en blanco, remuestreo por décadas
  model.py         # parámetros físicos -> SimulationConfig; niveles de fidelidad; caché de simulaciones por (parámetros, fidelidad)
  objective.py     # residuos ponderados; proyección variable (amplitud y línea base por traza); t0 por búsqueda 1D sobre interpolación
  optimize.py      # scipy.optimize.least_squares(method="trf", x_scale="jac"); Jacobiano en paralelo (ProcessPoolExecutor, NUMBA_NUM_THREADS limitado)
  multifidelity.py # corrección de defecto amortiguada (barato + fino), criterio de parada, verificación de malla duplicada
  stages.py        # etapa electrónica (ns) -> etapa iónica (µs) -> ajuste conjunto opcional
  uncertainty.py   # covarianza (J^T J)^-1 escalada por chi2/gl e inflada por correlación del ruido; propagación de calibraciones (tau_RC, d, p, T)
  report.py        # JSON + figuras (datos/modelo/residuo, correlaciones) + manifiesto
  export.py        # serie de ajustes en E/N -> gas-pack v2 con status "experimental_icf_unam"
```

### E2-2 Algoritmo (requisitos)

1. **Parámetros por defecto, transformados:**
   - etapa electrónica: (ln v_e, α−η, ln(α+η), ln D_L);
   - etapa iónica: (ln K0_p, ln K0_n, δ/N, σ/N).
   
   La lista de parámetros libres o fijos es configurable.
2. **Proyección variable:**
   - amplitud A_k y línea base b_k **por traza**, por mínimos cuadrados lineales en cada evaluación;
   - t0 por traza con búsqueda 1D (Brent) sobre la interpolación del modelo, **sin** volver a simular.
3. **Ruido y ponderación:**
   - σ por traza se estima del pretrigger;
   - residuo = (I − A·m − b)/√(σ² + (f_rel·m)²), con f_rel configurable (por omisión 0.5 %);
   - remuestreo con igual número de puntos por década de tiempo, o un peso por fase normalizado, para que la fase iónica (µs, muchas muestras, corriente 10²–10⁴ veces menor) no domine ni desaparezca;
   - se aceptan **varias trazas** (por ejemplo, fase electrónica con ganancia alta y fase iónica con ganancia baja) que comparten parámetros físicos y tienen amplitud y t0 propios.
4. **Artefacto de disparo del láser:**
   - máscara configurable [t_trig − a, t_trig + b];
   - opcional: restar un disparo en blanco (alto voltaje apagado) alineado;
   - el reporte muestra los residuos dentro de la máscara.
5. **Circuito:**
   - τ_RC **fijo** desde la calibración (respuesta al escalón);
   - si no hay calibración, τ_RC puede ajustarse como parámetro de estorbo con un residuo de prior gaussiano;
   - respuesta adicional del amplificador como polo de primer orden opcional;
   - la FWHM del láser se fija desde la medición.
6. **Semilla analítica:**
   - v_e = d/T_e (tránsito);
   - α−η, de la pendiente de ln I;
   - D_L, del ancho de la caída.
   
   Además, 3 arranques múltiples baratos (nr = 1) para detectar mínimos locales; se conserva el de menor χ².
7. **Dos fidelidades:**
   - modelo barato `nr=1, nz=200` (geometría axial) o 2D grueso (láser transversal);
   - corrección con el modelo fino, con amortiguamiento 0.5–1 configurable, hasta que el cambio de parámetros sea < 0.3σ o hasta 4 correcciones;
   - al final, una corrida con la malla duplicada; si D_L cambia > 1σ, error con el mensaje "malla insuficiente".
8. **Paralelismo:**
   - las p + 1 evaluaciones del Jacobiano en procesos paralelos;
   - `workers = min(p + 1, núcleos // 2)` y `NUMBA_NUM_THREADS = 2` por proceso;
   - GPU opcional solo para bibliotecas o emuladores (`run_gpu_parameter_sweep`); **no** es requisito.
9. **Definición física de los resultados.** El reporte declara:
   - con `standard_drift`: W bulk y α efectiva de Townsend pulsado;
   - con `flux_coupled_2007`: w flux y α de tipo estacionario (SST);
   - además, los valores convertidos con `shared/lxcat_convert.py`, para comparar contra tablas LXCat del otro tipo.

### E2-3 Interfaz

- **CLI:**
  ```
  simav_axisimetrico.py fit --data shot.csv [--data shot_ion.csv] --config base.json --free ve,net,sum,DL --mask -5:8ns --pretrigger -200:-20ns --tau-rc 0.86ns --out fit_out/
  ```
- **GUI SIMAV-Fit:**
  1. carga de CSV y `.npz` (arrastrar);
  2. vista de la traza con la selección de pretrigger y máscara;
  3. selección de parámetros fijos y libres con valores y unidades;
  4. botón "Semilla analítica";
  5. ajuste en segundo plano con progreso (número de simulaciones y χ²);
  6. pestaña de resultados (parámetros ± σ, correlaciones, residuos y verificación de malla);
  7. exportar JSON, PDF y gas-pack.

### E2-4 Criterios de aceptación cuantitativos (pruebas en `tests/test_simav_fit.py`)

| ID | Prueba | Criterio |
|---|---|---|
| A1 | Datos sintéticos de la Fig. 1(b), 5 ns, generados con 16×800, ruido 1 %. Parámetros (v_e, α−η, α+η, D_L), partiendo de v_e +15 %, D_L ×2 y α+η +30 % (caso de `ajuste_datos_experimentales/`) | Los 4 dentro de 1σ (D_L ≤ 1.5σ). ≤ 4 corridas finas. Tiempo ≤ 3 min en 16 núcleos (prueba `slow`) |
| A2 | La misma prueba con el modelo barato y sin corrección | La verificación de malla **detecta** el sesgo de D_L (−37 % con nz = 200) y aborta con "malla insuficiente" |
| A3 | 20 semillas de ruido (1 % y 3 %) | Cobertura de los intervalos 1σ entre 55 % y 80 % por parámetro, también con ruido correlacionado (ruido blanco filtrado con τ = 2 ns): incertidumbres bien calibradas |
| A4 | Artefacto sintético de disparo (oscilación amortiguada de 20 % del pico en 0–5 ns) | Con máscara: parámetros dentro de 1σ. Sin máscara: el reporte marca residuo sistemático (Durbin–Watson < 1) |
| A5 | Dos trazas (electrónica con ganancia ×100 e iónica con ganancia ×1) | α+η dentro de 1σ; las amplitudes por traza se recuperan a 0.5 % |
| A6 | τ_RC mal especificado +20 % | El reporte cuantifica el sesgo inducido en D_L y v_e por propagación (diferencia contra un ajuste con τ correcto: ±20 %) |
| A7 | Etapa iónica sintética tipo Fig. 9(b) (δ, σ libres) | δ y σ dentro de 2σ |
| A8 | Reproducibilidad | La misma entrada da el mismo resultado bit a bit (semillas fijas). El manifiesto incluye el SHA-256 de los datos, máscaras, pesos, fidelidades y la verificación de malla |
| A9 | Paralelismo | Aceleración del Jacobiano ≥ 3× con 5 procesos frente a serie en la laptop de 16 núcleos (reportar si se mide en otra máquina) |
| A10 | Definiciones | Un ajuste con `standard_drift` exporta W bulk y α_PT. La conversión a w flux y α_SST coincide con `lxcat_convert` a 10⁻¹² |

**Fuera de alcance de E2** (fase E3): emulador entrenado con biblioteca GPU, inferencia bayesiana (MCMC) y ajuste global multi-presión.

---

## Entrega final

- Commits por tarea; etiquetas `v1.4.0-a03`, `v1.4.1-lxcat-v2` y `v1.5.0-simav-fit`, sin tocar las anteriores.
- Instaladores versionados `_v1.4.0` (y `_v1.5.0` al cerrar E2); los anteriores en `dist/archive/`.
- `docs/es/Cierre_A03.md` con la tabla de tareas, el estado y los números de aceptación medidos.
- La bitácora `docs/AUDIT_PROGRESS.md` actualizada.
