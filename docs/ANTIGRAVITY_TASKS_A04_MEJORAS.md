# Prompt para Antigravity — Auditoría A04: correcciones y mejoras sobre v1.5.0

> Pegar todo el bloque siguiente en Antigravity, en modo Planning.
> Fuente de verdad: `docs/es/Auditoria_A04_Final_v1.5.0_SIMAV_AXISIMETRICO.md`.
> Estado auditado: `v1.5.0-simav-fit` (commit `d93bd18`).
> Evidencia: `verification_results/audit_A04/`.

---

Eres responsable de implementar las recomendaciones de la **Auditoría A04** de SIMAV_AXISIMETRICO. No hay fallas bloqueantes en la simulación directa. Las tareas se dividen en:

- **Correcciones necesarias (bloque G):** antes de usar SIMAV-Fit con trazas reales del ICF y antes de congelar tablas de gas (M9).
- **Mejoras opcionales (bloque E3):** para la fase siguiente.

## 0. Reglas

1. **Versiones.**
   - No muevas, borres ni reescribas ninguna etiqueta existente (`v1.1-audit-fixes` … `v1.5.0-simav-fit`) ni el historial de `master`.
   - Crea la rama `fase-g-a04` desde `d93bd18`.
   - Al cerrar el bloque G, etiqueta `v1.5.1-a04`. Al cerrar E3 (si se aborda), `v1.6.0-e3`.
   - Haz merge a `master` solo con avance directo (fast-forward).
2. **Primero la prueba.** Por cada tarea:
   1. escribe la prueba que reproduce el hallazgo con los números de A04 y comprueba que falla;
   2. corrige;
   3. corre la prueba nueva y después `python -m pytest -q`;
   4. haz un commit por tarea: `A04 G<n>: <resumen>`.
3. **Prohibido:**
   - aflojar tolerancias o borrar o debilitar pruebas;
   - cambiar los valores numéricos de las tablas integradas `SF6`, `N2`, `CO2` y `Ar` (M9);
   - tocar `electrodeless explanation/`;
   - borrar archivos del usuario: lo que sobre se mueve a `archivo_historico/`;
   - hacer cambios cosméticos fuera de cada tarea.
4. **Fuente única de versión:** `shared/__init__.py` y `pyproject.toml` pasan a `1.5.1` en el último commit del bloque G.
5. **Instaladores:** reconstruye desde la etiqueta nueva con `packaging/build_installers.py --commit v1.5.1-a04`. Los `_v1.5.0.exe` pasan a `dist/archive/v1.5.0/`.
6. **Bitácora:**
   - una fila por tarea en `docs/AUDIT_PROGRESS.md`;
   - al final, `docs/es/Cierre_A04.md` con lo hecho, lo no reproducido y los números de aceptación medidos.

### Antes de empezar (tarea G0, sin código)

El usuario debe hacer commit de los cambios de organización que dejó A04. Si no lo ha hecho, hazlo tú en un único commit, `A04 G0: reorganización de la raíz y material de explicacion/`, después de revisar con `git status` que solo incluye:
- `.gitignore`;
- el movimiento de `deurquijo2007.pdf` a `archivo_historico/referencias/`;
- `archivo_historico/` (sin `respaldos_zip/`, que está ignorada);
- `explicacion/`;
- `ESTRUCTURA_DEL_PROYECTO.md` y la línea nueva de `README_ES.md`;
- `docs/es/Auditoria_A04_*`, `docs/ANTIGRAVITY_TASKS_A04_MEJORAS.md` y `docs/RESUME_HERE_2026-12-07_A04.md`;
- `docs/PROMPT_CLAUDE_AUDITORIA_A04_FINAL_Y_EXPLICACION.md`;
- `verification_results/audit_A04/`.

**Aceptación:** `git status --porcelain` vacío salvo archivos ignorados.

---

## Bloque G — Correcciones necesarias (etiqueta `v1.5.1-a04`)

### G1 — Convergencia de D_L con la malla: conmutación SG–MUSCL (prioridad alta)

**Hallazgo.** El flujo `sg_muscl` (por omisión) conmuta de esquema en |Pe| = 2: usa Scharfetter–Gummel por debajo y MUSCL-Koren por encima. En un transitorio dominado por deriva, SG agrega difusión numérica longitudinal, $D_{\text{num}} \approx D\,[\tfrac{\text{Pe}}{2}\coth\tfrac{\text{Pe}}{2} - 1]$. Por eso el $D_L$ efectivo **no converge de forma monótona**.

Medición A04 (`difusion_numerica_esquemas.csv`): deriva y difusión pura, pulso de Dirac, $D = 1$ m²/s, $W = 1.25\times10^5$ m/s, $d = 2$ cm, $D_{\text{ef}}/D$ ajustado contra la solución exacta por imágenes.

| nz (Pe de celda) | 200 (12.5) | 400 (6.25) | 800 (3.1) | 1600 (1.56) | 3200 (0.78) | 6400 (0.39) |
|---|---|---|---|---|---|---|
| `sg_muscl` | 1.361 | 1.061 | 1.008 | **1.197** | 1.051 | 1.014 |
| `muscl_koren` | 1.361 | 1.061 | 1.008 | 1.002 | 1.0008 | 1.0008 |
| `scharfetter_gummel` | — | 3.152 | 1.710 | 1.197 | 1.051 | 1.014 |

Consecuencias en SIMAV-Fit (`simavfit_malla_y_calibracion.csv`, verdad generada en 1×3200 con `sg_muscl`): el ajuste directo de $D_L$ da −30.4 % (1×200), +0.05 % (1×400), +3.0 % (1×800) y −20.4 % (1×1600). La verificación de malla (800 → 1600) reporta correctamente −22.8 %, pero si el usuario sigue su indicación y refina, el resultado empeora.

**Hacer:**
1. Prueba nueva `tests/test_numerical_diffusion.py` con el caso de arriba (ver `verification_results/audit_A04/a04_difusion_numerica_esquemas.py`).
2. Cambiar el valor por omisión de `flux_scheme` a `muscl_koren`, que ya existe y converge de forma monótona, o restringir SG a las caras donde el problema es casi estacionario. Mantener `sg_muscl` como opción con nombre propio, para reproducir resultados anteriores.
3. Volver a correr `verify` (9/9) sin aflojar tolerancias. Documentar en el manual técnico el cambio y la tabla de arriba.

**Aceptación:**
- $|D_{\text{ef}}/D - 1| \le 1\,\%$ para nz ≥ 800, decreciente al refinar.
- Ajuste directo de $D_L$ con sesgo ≤ 2 % en 1×800 y 1×1600.
- 9/9 en `verify`.

### G2 — SIMAV-Fit con datos reales: línea base, saturación, t₀ y Durbin–Watson (prioridad alta)

Evidencia: `simavfit_casos_borde.csv` y `simavfit_cobertura.csv`.

**Hallazgos:**
- Una deriva lineal de línea base de 2 % del pico sesga α−η en +2.5 % (8σ) y $D_L$ en +4 %, **sin aviso** (DW = 1.8).
- Una saturación al 90 % del pico sesga α−η en −4.8 % y $D_L$ en +17 %; nada la detecta como saturación.
- Un desfase t₀ > 5 ns queda en el límite de búsqueda: con 8 ns, $v_e$ se sesga −1.9 % (29σ).
- Con ruido correlacionado (AR(1), τ = 2 ns) y modelo perfecto, el aviso de Durbin–Watson aparece en 100 % de 20 casos.

**Hacer:**
1. **Línea base:** opción `baseline_model="constant"|"linear"`. La lineal se estima en el pretrigger, o en una ventana posterior al tránsito declarada por el usuario, y se proyecta igual que A y b.
   - CLI: `--baseline linear`.
   - Si la pendiente del pretrigger es significativa (> 3σ) con el modelo constante, emitir aviso.
2. **Saturación:** detectar muestras recortadas (≥ 3 muestras consecutivas iguales al máximo o al mínimo de la traza, o el valor que declare el usuario). Enmascararlas automáticamente y reportarlas.
3. **t₀:**
   - límites configurables (`--t0-bounds -30:30ns`);
   - aviso si el óptimo queda a menos de 2 % del límite;
   - búsqueda inicial por correlación cruzada antes de Brent.
4. **Durbin–Watson:** calcularlo sobre residuos blanqueados con el ρ estimado del pretrigger, $\tilde r_i = (r_i - \rho\,r_{i-1})/\sqrt{1-\rho^2}$.

**Aceptación** (pruebas nuevas en `tests/test_simav_fit_robustez.py`, con los casos E1–E3 y E0b de A04):
- con `--baseline linear`, deriva de 2 % → α−η y $D_L$ dentro de 2σ;
- saturación al 90 % → enmascarada y los tres parámetros dentro de 2σ;
- t₀ = 20 ns con `--t0-bounds -30:30ns` → $v_e$ dentro de 2σ; con límites de ±5 ns, aviso explícito;
- AR(1) con modelo perfecto → aviso DW en ≤ 20 % de 20 semillas.

### G3 — Cobertura de incertidumbres con datos realistas (prioridad baja)

**Hallazgo.** Con 20 semillas, la cobertura 1σ quedó en el borde del intervalo [55 %, 80 %] en varios regímenes:
- malla de osciloscopio de 4 GS/s: $v_e$ 55–70 %, $D_L$ 55–85 %;
- desviación estándar de z de $D_L$ hasta 1.28 (`simavfit_cobertura.csv` y `simavfit_paso_jacobiano.csv`).

Con 20 semillas, el error de una cobertura es de ±11 puntos, así que estos valores no distinguen un problema real del azar. A04 descartó el paso del Jacobiano como causa: con $h = 10^{-3}$ y $10^{-5}$, σ cambia menos de 2 %.

**Hacer:**
- la prueba A3 debe usar además una malla de tiempo distinta de la del modelo, y el flujo por omisión: σ estimada del pretrigger, línea base y `f_rel`;
- ampliar a 40 semillas (prueba marcada `slow`).

**Aceptación:** cobertura en [55 %, 80 %] con 40 semillas en los tres regímenes (blanco 1 %, blanco 3 %, AR(1)).

### G4 — Propagación de calibraciones (prioridad media)

**Hallazgos** (`simavfit_casos_borde.csv`, E6, y `simavfit_malla_y_calibracion.csv`):
- $p$ y $T$ producen desplazamiento exactamente cero, porque el modelo usa coeficientes absolutos.
- Para $d$ (+1 %), la propagación lineal da $D_L$ −28 %; el reajuste real da +2.0 %.

**Hacer:**
1. Propagar δp/p y δT/T analíticamente a $E/N$, $\alpha/N$, $\eta/N$ y $N D_L$ en el reporte y en la exportación del gas-pack.
2. Para $d$ y $\tau_{RC}$: si el desplazamiento lineal supera 1σ en algún parámetro, hacer un reajuste no lineal con el modelo perturbado y reportar ese valor.

**Aceptación:** $d$ +1 % → desplazamiento reportado de $D_L$ dentro de ±25 % del reajuste real; reporte con incertidumbres de las cantidades reducidas.

### G5 — Avisos del solucionador dentro de SIMAV-Fit (prioridad media)

**Hallazgo.** `ForwardModel.evaluate` suprime todos los avisos (`warnings.simplefilter("ignore")`), incluidos F4 (validez de coeficientes fijos), fuera de tabla y simetría.

**Hacer:** capturarlos con `warnings.catch_warnings(record=True)` y llevarlos, sin duplicados, al reporte JSON, a la GUI y a la salida de la CLI. Las banderas del manifiesto F4 deben llegar al reporte del ajuste.

**Aceptación:** un ajuste con carga espacial y N₀ = 3×10⁹ (coeficientes fijos) muestra el aviso F4 en el reporte.

### G5b — Jacobiano en paralelo en Linux (prioridad alta para Linux y Docker)

**Hallazgo** (`verification_results/audit_A04/pytest_full_v1.5.0.txt` y `pytest_reruns_A04.txt`). `ParallelJacobianEvaluator.__enter__` crea `ProcessPoolExecutor` sin `mp_context`. En Linux el método por omisión es `fork`; el proceso principal ya cargó la capa GNU OpenMP de Numba y cada trabajador aborta con "fork() called from a process already using GNU OpenMP" (`BrokenProcessPool`). A9 falla en la suite completa y aislada. Con `spawn` pasa (2.69× con 2 núcleos) y con `NUMBA_THREADING_LAYER=workqueue` también (3.31×). La CLI usa `min(p+1, núcleos//2)` procesos, de modo que `fit` se cae en cualquier estación Linux de 4 núcleos o más y en la imagen Docker. En Windows no ocurre.

Además, la aceleración de A9 supera el número de núcleos (2.69× y 3.31× con 2 núcleos; 4.14× con 4 núcleos lógicos en `Cierre_A03.md`): la medición serial carga costos que la paralela no tiene.

**Hacer:**
- Pasar `mp_context=multiprocessing.get_context("spawn")` a `ProcessPoolExecutor` en `simav_fit/optimize.py`, en todas las plataformas.
- Medir la referencia serial después de una evaluación de calentamiento idéntica a la del caso paralelo, con los mismos hilos de Numba por proceso.
- Agregar el aviso en `README_ES.md` (sección SIMAV-Fit) mientras no se publique `v1.5.1`: en Linux, `--workers 1` o `NUMBA_THREADING_LAYER=workqueue`.

**Aceptación:**
- A9 pasa en Linux en la suite completa (sin variables de entorno) y en Windows.
- La aceleración reportada es ≤ número de procesos y ≤ número de núcleos físicos; el reporte imprime ambas cifras.
- Prueba nueva: `fit` por CLI con `--workers 2` sobre una traza sintética termina sin error en Linux.

### G6 — Columnas del gas-pack v2 que el solucionador no usa (prioridad media)

**Hallazgo.** `delta_over_N_e21`, `sigma_over_N_e21` y las tablas en presión se guardan pero no entran a la física. Con δ/N = σ/N = 5×10⁻²¹ m² frente a 0, la corriente es idéntica (`lxcat_v2_casos_borde.csv`, L6).

**Hacer:** una de dos.
- (a) Implementar δ(E/N) y σ(E/N) locales en modo tabla, en Numba y TF-XLA. Pasar la presión a `evaluate_si` para las tablas 2D.
- (b) Mientras no se implemente, error explícito si una tabla trae esas columnas y se usa en modo tabla.

**Aceptación:**
- (a) la corriente cambia con δ/N y coincide entre motores a 10⁻¹⁰; o
- (b) la prueba L6 levanta un error con mensaje claro.

### G7 — Rango por columna y respaldo de interpolación (prioridad media)

**Hallazgos** (`lxcat_v2_casos_borde.csv`, L2 y L7):
- En modo `unverified`, una consulta fuera del rango de una columna dentro del solucionador devuelve el valor de la frontera sin aviso.
- Un solo cero en una columna cambia toda la interpolación a PCHIP lineal en $y$ (error de 0.2 % → 15 %).

**Hacer:**
- telemetría por columna en el solucionador (fracción de celdas fuera de su rango) con un aviso por corrida;
- interpolación log-log por tramos, cambiando a lineal solo en los tramos que tocan valores ≤ 0.

**Aceptación:** la prueba L7 emite un aviso; el error de L2 con un cero en 100 Td es ≤ 1 % por encima de 150 Td.

### G8 — Definiciones y mezclas (prioridad baja–media)

**Hacer:**
- `flux + pulsed_townsend` con `flux_coupled_2007` pasa a aviso en modo `unverified` y a error en modo verificado, salvo justificación en la procedencia;
- una mezcla (más de un componente) con `mixture_electron_source` vacío es error en modo verificado y aviso en `unverified`;
- `convert_*`: aviso si $x = 4D_L\nu/W^2 > 0.2$, porque la relación de primer orden pierde validez (con 95 % del límite, la ida y vuelta difiere 15 % en W).

**Aceptación:** las pruebas L3–L5 de A04 dan el comportamiento descrito.

### G9 — Procedencia y documentación (prioridad baja)

**Hacer:**
- `installer_build_meta.json` debe guardar el hash del **commit** (`git rev-parse <tag>^{commit}`), no el del objeto de etiqueta anotada (hoy registra `b6ec478…`, el objeto de la etiqueta de `d93bd18`);
- actualizar `README.md` y `README_ES.md`: nombres de instaladores `_v1.5.0`, SIMAV-Fit, LXCat v2 y el mapa `ESTRUCTURA_DEL_PROYECTO.md`;
- `gui/app.py::_autoload_gas_tables`: no ocultar errores; mostrar en la GUI qué gas-packs fallaron y por qué;
- documentar que la GUI carga `shared/gas_data/*.json` con `overwrite=True` y la CLI no, y que el manifiesto registra cuál tabla se usó;
- SIMAV-Fit: `couple_dt_to_dl=True` por omisión fija $D_T = D_L$. En geometría transversal, por omisión, mantener $D_T$ de la configuración y avisar.

**Aceptación:** prueba de procedencia comparando `git_hash` con `git rev-parse HEAD^{commit}`; revisión manual de los README.

### G10 — Cierre del bloque G

`python -m pytest -q` en verde, `verify` en 9/9, instaladores `_v1.5.1`, `docs/es/Cierre_A04.md` con los números de aceptación de G1–G9 y G5b. La suite completa debe correr en verde **en Linux y en Windows**.

---

## Bloque E3 — Mejoras opcionales (etiqueta `v1.6.0-e3`)

1. **Fixtures reales de gas.** En cuanto el grupo deposite archivos exportados de LXCat (base UNAM), BOLSIG+, LoKI-B y Magboltz en `tests/fixtures/gas_data/`, convertir las 6 pruebas `xfail` en pruebas normales.
2. **Cierre de M9.** Con 3–5 formas de onda medidas en el ICF (SF₆ y N₂ primero), aplicar `docs/es/Criterios_Tablas_de_Gas.md`: SIMAV-Fit con χ²/gl ≤ 2, revisión por dos personas y etiqueta `gaspack-<gas>-v1.0`.
3. **Emulador en GPU.** Biblioteca de simulaciones con `run_gpu_parameter_sweep` y un emulador (por ejemplo, proceso gaussiano o red pequeña) con error de validación declarado. SIMAV-Fit lo usa como fidelidad barata, con la misma verificación de malla.
4. **Inferencia bayesiana.** MCMC (por ejemplo, `emcee`) sobre el emulador, con priors físicos y el ruido AR(1). Reportar intervalos creíbles y compararlos con la covarianza sándwich.
5. **Ajuste global multipresión.** Varias trazas a distinto $E/N$ y presión que comparten las tablas reducidas, para separar $\alpha+\eta$ y la captura de tres cuerpos.
6. **Tiempo de relajación dieléctrica** en `_compute_dt` para corridas con carga espacial y `poisson_update_interval > 1` en modo de coeficientes fijos.

---

## Entrega final

- Commits por tarea y etiqueta `v1.5.1-a04` (y `v1.6.0-e3` si aplica), sin tocar las anteriores.
- `docs/es/Cierre_A04.md` y `docs/AUDIT_PROGRESS.md` actualizados.
- Instaladores `_v1.5.1` construidos desde la etiqueta; los anteriores en `dist/archive/v1.5.0/`.
