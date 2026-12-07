# Auditoría A04 — Auditoría integral de SIMAV_AXISIMETRICO v1.5.0

**Fecha:** 7 de diciembre de 2026.

**Estado auditado:**
- `v1.5.0-simav-fit`: objeto de etiqueta `b6ec478…` sobre el commit `d93bd18`.
- Instaladores `dist/SIMAV_AXISIMETRICO_{CPU,GPU}_Installer_v1.5.0.exe`.

**Auditorías previas, no modificadas:**
- A01: `docs/SIMAV3D_AUDIT_REPORT_2026-12-04.md`.
- A02: `docs/es/Reauditoria_SIMAV_AXISIMETRICO_2026-12-04.md`.
- A03: `docs/es/Auditoria_A03_Fase_D_LXCat_v1_y_Hoja_Ruta_E_2026-12-06.md`.
- Cierre de A03 por Antigravity: `docs/es/Cierre_A03.md`.

**Evidencia:** `verification_results/audit_A04/`, con los guiones y los CSV de cada cifra de este reporte.

**Entorno de las corridas:** copia limpia de `git archive v1.5.0-simav-fit`, con Python 3, NumPy 2.5.3, SciPy 1.18.1, Numba 0.68.1 y TensorFlow 2.22.0 (CPU), en 2 núcleos (Linux). Los locks fijan NumPy 2.5.1 y SciPy 1.18.0; la diferencia es de versión de parche. Las corridas se hicieron en el contenedor de la nube porque la máquina virtual del equipo no tiene SciPy ni Numba y el entorno de Windows no es accesible desde la sesión.

---

## 1. Veredicto global

**PASS con observaciones.**

- La simulación directa es correcta y está verificada: 9/9 casos de literatura, paridad entre motores, conservación de carga y orden de Poisson.
- La reproducibilidad de los instaladores quedó resuelta.
- LXCat v2 no importa valores falsos.
- SIMAV-Fit cumple sus criterios A1–A10 **en las condiciones de esas pruebas**, pero tiene debilidades que importan con trazas reales del ICF:
  - deriva de línea base;
  - saturación;
  - desfase de t₀;
  - ruido correlacionado;
  - convergencia no monótona de $D_L$ con la malla.
- En Linux, el Jacobiano en paralelo de SIMAV-Fit (2 o más procesos) se cae; en Windows no ocurre (M11).

| Bloque | Veredicto | Comentario breve |
|---|---|---|
| Simulación directa (física y numérica) | **PASS** | Con una observación de precisión en $D_L$: el esquema `sg_muscl` no converge de forma monótona (G1) |
| F0–F6 (correcciones de A03) | **PASS** | Instaladores idénticos a `git archive`; versión única; F2 sin importaciones falsas; F3–F6 verificados por pytest |
| E1.1 (LXCat v2) | **PASS con observaciones** | δ/N y σ/N(E/N) no se usan en la física; rango por columna silencioso; respaldo de interpolación; flux+PT |
| E2 (SIMAV-Fit) | **PASS con observaciones** | A1–A8 y A10 en verde; A9 falla en Linux por `fork` con OpenMP (M11, G5b); robustez insuficiente ante artefactos reales (G2–G5) |
| Organización y documentación | **Corregido en A04** | Raíz reorganizada sin borrar; deriva de versión restaurada; README desactualizados (G9) |

**Madurez para uso científico:**
- **Lista** para simular, para estudios de sensibilidad y para docencia.
- **Lista con supervisión** para ajustar trazas experimentales, revisando a mano la línea base, la saturación y t₀.
- **No lista** para publicar $D_L$ ajustado ni para congelar tablas de gas (M9) hasta cerrar G1–G4.

---

## 2. Tabla cuantitativa verificada (números propios)

| Ítem | Medición A04 | Archivo | Veredicto |
|---|---|---|---|
| Suite pytest (v1.5.0), 73 pruebas | 65 pasan, 6 `xfail` esperados (lectores con archivos reales), 2 fallan; 33 min 52 s. Repeticiones: la prueba de la GUI pasa tras instalar `plotly` y `streamlit` (faltaban en el entorno, no es defecto del código); A9 falla de nuevo aislada y pasa con `spawn` o con `NUMBA_THREADING_LAYER=workqueue` | `pytest_full_v1.5.0.txt`, `pytest_reruns_A04.txt` | PASS salvo A9 en Linux (M11) |
| Suite verify (9 casos) | `test_full_literature_verification_suite` pasa (538 s): los 9 casos dentro de tolerancia y orden de Poisson ≥ 1.8. Las cifras por caso que se citan en `explicacion/` son las de `verification_results/verification_report.json` del repositorio; A04 no regeneró ese archivo | `pytest_full_v1.5.0.txt` | PASS |
| Instaladores CPU y GPU | Los 113 archivos del payload coinciden byte a byte con `git archive v1.5.0-simav-fit`; SHA-256 de `installer_build_meta.json` correctos; `git_dirty: false`; `version 1.5.0`; incluyen `simav_fit/` (11 archivos) y `shared/lxcat_readers/` (8) | `instaladores_v1.5.0.txt` | PASS |
| SHA-256 de los .exe | CPU `183c3d1c…4d33e`, GPU `c05e8e83…e3f4` | `instaladores_v1.5.0.txt` | — |
| `git_hash` del instalador | `b6ec478…` = objeto de la etiqueta anotada, no el commit `d93bd18` | `instaladores_v1.5.0.txt` | Observación (G9) |
| Versión en el árbol de trabajo | `shared/__init__.py` decía `1.4.1` (`pyproject.toml` y git: `1.5.0`). Restaurado en A04 | `deriva_shared_init_version_1.4.1.diff` | Corregido |
| F2: 8 casos de formato de A03 | 3 importados exactos (error ≤ 3×10⁻¹⁶), 5 rechazados con mensaje claro; **0 importaciones falsas** | `lxcat_v2_casos_borde.csv` (L1) | PASS |
| Lectores específicos | `read_lxcat_swarm_legacy` exacto (≤ 3×10⁻¹⁶); BOLSIG+ y LoKI-B exigen `dt_policy` explícito si solo hay difusión isotrópica | L1b | PASS |
| PCHIP log-log | Error entre nodos 0.22 % (α/N, 100–600 Td); **15 % si hay un cero** en la columna | L2 | Observación (G7) |
| Conversión PT↔SST, ida y vuelta | 4×10⁻⁷ (Fig. 1(b)), 4×10⁻⁵ (net = 50 cm⁻¹); 15 % en W al 95 % del límite $W^2 = 4D_L\nu$ | L3 | PASS; observación (G8) |
| δ/N, σ/N(E/N) en modo tabla | Diferencia de corriente **0** entre δ/N = σ/N = 0 y 5×10⁻²¹ m² | L6 | Observación (G6) |
| Rango por columna en el solucionador | 0 avisos al consultar 220 Td con $v_e$ tabulada en 300–500 Td | L7 | Observación (G7) |
| Difusión numérica, `sg_muscl` | $D_{\text{ef}}/D$ = 1.361, 1.061, 1.008, **1.197**, 1.051, 1.014 (nz 200…6400) | `difusion_numerica_esquemas.csv` | Observación alta (G1) |
| Difusión numérica, `muscl_koren` | 1.361, 1.061, 1.008, 1.002, 1.0008, 1.0008 (monótona) | ídem | Referencia |
| Ajuste directo de $D_L$ con la malla (verdad 1×3200) | −30.4 % (200), +0.05 % (400), +3.0 % (800), −20.4 % (1600) | `simavfit_malla_y_calibracion.csv` | Observación alta (G1) |
| Cobertura 1σ, 20 semillas | Pruebas A3: 75/65/75 % ($v_e$/α−η/$D_L$). Malla de osciloscopio con σ dada: 55/55/85 %. Flujo por omisión: 60/65/85 %. AR(1): 75/55/90 % | `simavfit_cobertura.csv` | PASS en el límite |
| Aviso DW con ruido AR(1) y modelo perfecto | 20 de 20 ajustes (100 %) | ídem | Observación (G2) |
| Deriva lineal de línea base de 2 % | α−η +2.5 % (8.2σ), $D_L$ +4.1 %; DW = 1.81, sin aviso | `simavfit_casos_borde.csv` (E2) | Observación alta (G2) |
| Saturación al 90 % del pico | α−η −4.8 %, $D_L$ +17 %; aviso DW sí, sin diagnóstico de saturación | E3 | Observación alta (G2) |
| Desfase t₀ = 8 ns y 20 ns, límites por omisión | $v_e$ −1.9 % y −8.6 % (t₀ queda en 5.0 ns); con límites ±30 ns se recupera ($v_e$ < 0.1 %) | E1 | Observación (G2) |
| α < η (net = −1.5 cm⁻¹) | Converge desde la semilla analítica (que estima $v_e$ 3.2× mayor); α−η −0.4 %, $D_L$ +13 %; la verificación de malla 200→400 avisa (+46 %) | E4 | PASS (el aviso funciona) |
| Sin pretrigger | Ruido blanco: σ estimada/σ real = 1.02. AR(1): 0.45 (subestimada), compensada en parte por el sándwich | E5 | Observación menor |
| Propagación de $p$ y $T$ (+1 %) | Desplazamiento **exactamente 0** en $v_e$, α−η y $D_L$ | E6 | Observación (G4) |
| Propagación de $d$ (+1 %) | Lineal: $D_L$ −28 %. Reajuste real: +2.0 % ($v_e$ y α−η coinciden: +0.97 % frente a +1.00 %) | E6 y `simavfit_malla_y_calibracion.csv` | Observación (G4) |
| Paso del Jacobiano ($10^{-3}$ frente a $10^{-5}$) | σ cambia menos de 2 % ($v_e$ 1.52×10⁻⁴ frente a 1.50×10⁻⁴; $D_L$ 2.03 % frente a 2.04 %); cobertura igual | `simavfit_paso_jacobiano.csv` | PASS (no es causa de sesgo) |

---

## 3. Bloque F (F0–F6)

1. **F0 — Higiene.**
   - Hay `.gitattributes` con `eol=lf` para `.py`, `.md`, `.json` y `.tex`.
   - El árbol de trabajo tenía una sola modificación: `shared/__init__.py` decía `1.4.1`. Con ese cambio, la prueba de versión única fallaría en la carpeta del usuario y un instalador construido desde el árbol habría abortado. Se restauró al contenido de `HEAD` y el cambio quedó guardado como diff.
   - El origen probable es una herramienta o un editor que restauró una versión previa del archivo.
2. **F1 — Instaladores.**
   - El payload se construye con `git archive` y coincide con el commit.
   - Los nombres están versionados y las versiones previas están en `dist/archive/pre-v1.4.0/` y `dist/archive/v1.4.0/`.
   - Observación: `git_hash` registra el objeto de la etiqueta anotada (`git rev-parse <tag>`), no el commit. Debe usarse `<tag>^{commit}`.
3. **F2 — Lector.** Los 8 casos de A03 se importan exactos o se rechazan con un mensaje que indica qué falta. Ninguno se importa con valores falsos.
4. **F3–F6.** Cubiertos por las pruebas `test_a03_f3_…`, `test_a03_f4_…`, `test_r8_…` y `test_p7_…`, que pasan en la corrida de A04.
   - **F3:** el manifiesto registra `gas_table_used` y `content_sha256`, y hay error si el nombre no coincide.
   - **F4:** el aviso aparece con N₀ = 3×10⁹ y no con 3×10⁷, en Numba y TF.
   - **F5:** `net_ionization_m1` es obligatorio.
   - **F6:** el lock para Docker no incluye `tensorflow[and-cuda]`. `docker build` no se ejecutó (no hay servicio de Docker en el entorno).

---

## 4. Bloque E1.1 (LXCat v2)

**Lo que funciona:**
- Lectores sin coincidencias por subcadena.
- Unidades y rangos de cordura.
- Procedencia por columna.
- Malla unión.
- Conversiones exactas.
- Matriz de consistencia aplicada en `validate()`.
- Bloqueo de **Run** en la GUI si la tabla es inconsistente en modo verificado.
- `docs/es/Criterios_Tablas_de_Gas.md` con los 6 criterios de M9.

**Hallazgos:**

| ID | Severidad | Hallazgo | Tarea |
|---|---|---|---|
| L6 | Media | Las columnas `delta_over_N_e21`, `sigma_over_N_e21` y las tablas en presión se guardan y validan, pero `cpu_version/solver.py` no las lee: δ y σ siguen siendo los escalares de `SwarmConfig`. Un usuario puede creer que su corrida incluye desprendimiento dependiente del campo | G6 |
| L7 | Media | El solucionador consulta la tabla con `warn_out_of_range=False`. En modo `unverified`, salir del rango de una columna dentro de la malla unión devuelve el valor de la frontera sin aviso | G7 |
| L2 | Media | Un solo valor ≤ 0 en una columna cambia toda la columna a interpolación lineal en $y$: el error entre nodos pasa de 0.22 % a 15 % | G7 |
| L4 | Baja–media | La matriz acepta flux + PT con `flux_coupled_2007`. En esa formulación α multiplica al flujo y corresponde a la definición SST | G8 |
| L5 | Baja–media | Una mezcla sin fuente electrónica declarada se acepta | G8 |
| L3 | Baja | La relación $w = W - (\alpha-\eta)D_L$ es de primer orden. Cerca del límite $W^2 = 4D_L\nu$, la ida y vuelta difiere 15 % en W, sin aviso | G8 |
| — | Informativa | Los 6 lectores se validaron solo con textos sintéticos que imitan cada formato. Las 6 pruebas con archivos reales siguen en `xfail` hasta que el grupo deposite exportaciones reales | E3-1 |

---

## 5. Bloque E2 (SIMAV-Fit)

### 5.1 Revisión del código

Los 10 módulos implementan lo especificado en A03:
- proyección variable de A y b;
- búsqueda de t₀ con Brent;
- dos fidelidades con amortiguamiento;
- verificación de malla duplicada;
- Jacobiano en paralelo con hilos de Numba acotados;
- covarianza sándwich AR(1) en O(p²N);
- propagación de calibraciones;
- Durbin–Watson;
- reporte con SHA-256;
- exportación de gas-pack v2 con conversión bulk/flux.

La CLI `fit` y la pestaña de la GUI exponen el flujo completo.

### 5.2 Lo que las pruebas A1–A10 no cubren

Las pruebas A1–A10 pasan, pero comparten condiciones que no tendrá una traza real:
- generan los datos en la misma malla de tiempo del modelo;
- pasan la σ verdadera (`sigma_override_a`);
- desactivan la línea base (`fit_baseline=False`) y el término relativo (`f_rel=0`);
- en A1, generan la "verdad" con la misma malla que la fidelidad fina, lo que impide ver el error de discretización.

A04 repitió los ajustes con el flujo por omisión de la CLI y con artefactos realistas (sección 2).

### 5.3 Hallazgos

| ID | Severidad | Hallazgo | Tarea |
|---|---|---|---|
| M1 | **Alta** | `sg_muscl` agrega difusión numérica de Scharfetter–Gummel en transitorios ($D_{\text{ef}}/D$ = 1.197 con Pe = 1.56) y conmuta en Pe = 2. El $D_L$ ajustado no converge de forma monótona: +3.0 % con 800 celdas y −20.4 % con 1600. La verificación de malla detecta el cambio (−22.8 %), pero refinar empeora el resultado. `muscl_koren` converge de forma monótona | G1 |
| M2 | **Alta** | No hay modelo de línea base lineal ni aviso de deriva: 2 % de deriva sesga α−η 8σ sin aviso | G2 |
| M3 | **Alta** | No se detecta la saturación del osciloscopio: $D_L$ +17 % con recorte al 90 % | G2 |
| M4 | Media | Los límites de t₀ (±5 ns) están fijos en la CLI y no hay aviso al tocarlos | G2 |
| M5 | Media | El aviso DW da falsos positivos con ruido correlacionado (100 %) | G2 |
| M6 | Media | Propagación de calibraciones: $p$ y $T$ dan cero; $d$ es no lineal en $D_L$ (−28 % lineal frente a +2 % real) | G4 |
| M7 | Media | `ForwardModel` suprime todos los avisos del solucionador (F4, fuera de tabla, simetría) durante el ajuste | G5 |
| M8 | Baja | La cobertura 1σ medida con 20 semillas queda en el borde de [55 %, 80 %] con malla de osciloscopio ($v_e$ 55–70 %, $D_L$ 55–85 %). Se descartó el paso del Jacobiano como causa | G3 |
| M9 | Baja | `couple_dt_to_dl=True` por omisión fija $D_T = D_L$; afecta los ajustes en geometría transversal | G9 |
| M10 | Baja | La GUI no aborta con "malla insuficiente" (solo informa) y la CLI sí. Debe quedar documentado | G9 |
| M11 | Media (alta en Linux y Docker) | `ParallelJacobianEvaluator` crea `ProcessPoolExecutor` con el método de arranque por omisión, que en Linux es `fork`. El proceso principal ya inicializó la capa de hilos GNU OpenMP de Numba y los trabajadores abortan (`BrokenProcessPool`, "fork() called from a process already using GNU OpenMP"). A9 falla en la suite completa y también aislada (3 s). Pasa con `spawn` (2.69×) y con `NUMBA_THREADING_LAYER=workqueue` (3.31×). La CLI usa `min(p+1, núcleos//2)` procesos, así que `fit` sin `--workers 1` se cae en una estación Linux de 4 núcleos o más. En Windows (`spawn`) no ocurre | G5b |
| M12 | Baja | La aceleración que reporta A9 supera el número de núcleos (2.69× y 3.31× con 2 núcleos en A04; 4.14× con 4 núcleos lógicos en el cierre de A03). La medición serial incluye costos que la paralela no tiene, así que la cifra no mide eficiencia en paralelo | G5b |

---

## 6. Organización de la carpeta (Tarea 2)

Movimientos realizados (ninguno borra datos):

| Antes | Después |
|---|---|
| `README-1.md` (idéntico a `ajuste_datos_experimentales/README.md`) | `archivo_historico/auditorias_sueltas/README-1_copia_de_ajuste_datos_experimentales.md` |
| `ANTIGRAVITY_TASKS_REAUDITORIA.md`, `Reauditoria_…2026-12-04.md` (idénticos a los de `docs/`) | `archivo_historico/auditorias_sueltas/` |
| `RESUME_HERE_2026-12-04_REAUDITORIA.md` (distinto del de `docs/`) | `archivo_historico/auditorias_sueltas/…_version_raiz.md` |
| `Presentacion_…_5_DIc_2026.pptx` | `archivo_historico/presentaciones/` |
| `Archivo_Markdown_y_Prompts_…zip`, `SIMAV_AXISIMETRICO_Respaldo_Sesion_…zip` | `archivo_historico/respaldos_zip/` (ignorada por git) |
| `Claude outputs/*` | `archivo_historico/claude_outputs/` |
| `deurquijo2007.pdf` | `archivo_historico/referencias/`, no en `docs/`: todo lo que está en `docs/` entra al instalador y el artículo es de IEEE |
| Carpetas vacías `Explicacion del código/` y `Claude outputs/` | `archivo_historico/carpetas_vacias/` (movidas, no borradas) |

Otros cambios:
- `.gitignore`: se agregaron `archivo_historico/respaldos_zip/`, `archivo_historico/claude_outputs/*.zip` y `dist/archive/`.
- Mapa nuevo: `ESTRUCTURA_DEL_PROYECTO.md`, enlazado desde `README_ES.md`.

**Verificación posterior** (`verificacion_reorganizacion.txt`):
- `git diff HEAD` sobre todo el código, las pruebas y la configuración está vacío: el código es idéntico a `d93bd18`.
- Ningún `.py` hace referencia a los archivos movidos.
- `packaging/build_installers.py` se importa y reporta la versión 1.5.0. La guarda del empaquetado detecta los archivos sin commit (`README_ES.md`, `docs/`) y abortaría un build hasta el commit G0, que es el comportamiento correcto.
- La suite pytest corrió sobre una copia con el mismo código (sección 2): ninguna falla se debe a la reorganización.

**Pendiente para el usuario:** hacer commit de los cambios (tarea G0 de `docs/ANTIGRAVITY_TASKS_A04_MEJORAS.md`). Git verá `deurquijo2007.pdf` como eliminado en la raíz y la carpeta `archivo_historico/` como nueva.

---

## 7. Material de `explicacion/` (Tarea 3)

| Archivo | Contenido |
|---|---|
| `01_Principios_Fisicos_Descargas_Townsend.md` | Física del experimento TRT, enjambres, difusión, retrodifusión, modos de excitación, teorema de Sato, carga espacial y bulk/flux–PT/SST |
| `02_Matematicas_y_Algoritmo_SIMAV_Axisimetrico_v1.5.md` | Ecuaciones, discretización, Poisson, LXCat v2, SIMAV-Fit y seudocódigo; incluye las limitaciones [A04] |
| `03_Apendice_Pruebas_Autoconsistencia_y_Precision.md` | Todas las pruebas, con números de las corridas de A04 o de archivos verificados |
| `Presentacion_Metodo_Axisimetrico_SIMAV.pptx` | 17 diapositivas; fuente en `presentacion_fuente/` |
| `figuras/` | 8 figuras generadas con corridas reales; guion `generar_figuras.py` y registro |

---

## 8. Acciones sugeridas

1. **Ahora:** hacer commit de la reorganización y de los entregables de A04 (G0).
2. **Antes de ajustar trazas reales:** pasar `docs/ANTIGRAVITY_TASKS_A04_MEJORAS.md` a Antigravity, empezando por G1 (esquema de flujo) y G2 (robustez de SIMAV-Fit).
3. **Mientras tanto, para ajustes manuales:**
   - usar `NumericsConfig.flux_scheme = "muscl_koren"` cuando $D_L$ importe;
   - revisar a ojo la línea base y la saturación;
   - pasar `--fit-t0` solo con trazas alineadas a menos de 5 ns;
   - en Linux o Docker, usar `--workers 1` o exportar `NUMBA_THREADING_LAYER=workqueue` hasta cerrar G5b.
4. **Grupo:** exportar un archivo real por formato y seleccionar 3–5 trazas medidas por gas para cerrar M9.
5. **Siguiente auditoría (A05):** después de `v1.5.1-a04`, repetir los casos de `verification_results/audit_A04/` con el código corregido.
