# Auditoría A03 — SIMAV_AXISIMETRICO: Fase D, LXCat v1 y hoja de ruta de la Fase E

**Fecha de corte:** 6 de diciembre de 2026
**Estado auditado:**
- `HEAD = 152ceb9` (Fase E1, LXCat v1);
- etiqueta `v1.3-reaudit-fixes` = `998a1df` (cierre de la Fase D);
- instaladores `dist/SIMAV_AXISIMETRICO_{CPU,GPU}_Installer.exe` del 6 de diciembre.

**Auditorías previas:**
- A01: `docs/SIMAV3D_AUDIT_REPORT.md`;
- A02: `docs/es/Reauditoria_SIMAV_AXISIMETRICO_2026-12-04.md`.

**Entregables de A03:**
- este reporte;
- `docs/es/Presentacion_SIMAV_AXISIMETRICO_ICF_UNAM_A03.pptx`;
- `docs/ANTIGRAVITY_TASKS_A03_FASE_E.md`;
- `verification_results/audit_A03/` (guiones y CSV).

Ningún archivo de auditorías anteriores se sobrescribió.

---

## 1. Resumen

1. **La Fase D cumplió en lo esencial.**
   - Seis de las ocho recomendaciones de A02 (R2–R6 y R8) se verificaron con números propios, en los dos motores (Numba y TF-XLA); R6 con ambas condiciones del ánodo.
   - R1 (instaladores) y R7 (Docker) están corregidas en lo que A02 pedía, pero A03 encontró huecos nuevos de procedencia en el empaquetado (F1).
   - La suite pasa 49/49 en `HEAD`.
2. **El caso de carga espacial fuerte es estable y converge en Δt.**
   - Con `pui = 1`, N₀ hasta 10¹⁰ y distorsión de campo de pico hasta ΔE/E₀ ≈ 20, ambos motores terminan sin valores no finitos.
   - Entre CFL 0.4 y CFL 0.1, la corriente difiere 0.2–0.4 % RMS en modo de coeficientes fijos y 1.3–1.8 % en modo tabla.
   - El problema es físico, no numérico: con distorsiones de 600–2000 %, el modo `fixed_coefficients` termina "ok" sin advertir que sus coeficientes ya no representan el campo local (F4).
3. **LXCat v1 es un buen inicio de esquema, pero su lector todavía no sirve para datos reales.**
   - De 8 archivos con formatos representativos (CSV, BOLSIG+, bloques LXCat, LoKI-B), el lector rechaza 7.
   - En el único que acepta, importa sin aviso α/N 1.17 × 10⁵ veces mayor (toma una frecuencia de ionización como coeficiente de Townsend) y pone D_L = D_T = 0.
   - Además, `--gas-table` registra procedencia en el manifiesto aunque la tabla no se use (F2, F3).
4. **La recomendación de cómputo para el ajuste se mantiene:** CPU con Numba para el trabajo diario y GPU solo para bibliotecas o emuladores.
   - Se especifica el módulo **SIMAV-Fit** (Fase E2), con 10 criterios de aceptación cuantitativos (sección 5).
5. **Versionado.** Antigravity debe:
   - etiquetar el estado actual como `v1.3.1-lxcat-v1`;
   - trabajar en la rama `fase-e-a03`;
   - publicar `v1.4.0-a03`, `v1.4.1-lxcat-v2` y `v1.5.0-simav-fit`, sin mover etiquetas anteriores.

---

## 2. Tarea 1 — Verificación cuantitativa de R1–R8

Todas las cifras salen de corridas propias en el contenedor de auditoría, sobre una copia limpia de `152ceb9`. Guiones y salidas en `verification_results/audit_A03/`.

| Ítem | Qué pedía A02 | Medición A03 | Veredicto |
|---|---|---|---|
| **R1** | Instaladores con el código vigente, `git_hash` y guarda contra árbol sucio | Se extrajo el ZIP interno de ambos `.exe` (CArchive de PyInstaller). Los 55 `.py` son idénticos a `152ceb9`; `git_hash = 152ceb9…`. Pero el build dice `"git_dirty": true` y `"version": "1.2.0"`; la guarda solo revisa `.py`; el payload sale del árbol de trabajo, no del commit | **Cumple lo pedido; hallazgo nuevo F1** |
| **R2** | Estimador de distorsión independiente de `t_end`; aviso a N₀ = 2 × 10⁶ | ΔE/E₀ = 1.2385 × 10⁻² con 110 ns y con 24 µs (idéntico) en Numba y TF; aviso emitido a 2 × 10⁶ en los cuatro casos | **PASS** |
| **R3** | Rechazo de tabla + `pui > 1`; guarda de no finitos; casos borde | `ValueError` con `pui = 4` en ambos motores. Casos borde N₀ = 3 × 10⁸, 3 × 10⁹ y 10¹⁰ en los dos modos y los dos motores: 12/12 terminan finitos. Numba y TF coinciden a 10⁻¹⁵ en modo fijo; en modo tabla con 10¹⁰ difieren 4.6 × 10⁻⁴ en el pico y en 2 pasos (937 frente a 939) | **PASS**; ver F4 |
| **R3 (Δt)** | No pedido; agregado por A03 | CFL 0.4 frente a 0.1 con `pui = 1` (N₀ = 3 × 10⁸, 3 × 10⁹, 10¹⁰): 0.23 %, 0.43 % y 0.36 % RMS en modo fijo; 1.79 %, 1.25 % y 1.36 % en modo tabla. En modo tabla con 10¹⁰, el 3.5 % de las celdas sale del rango de E/N de la tabla | Converge |
| **R4** | Telemetría de E/N fuera de rango con un solo aviso; tablas intactas | Con carga espacial: fracción máxima 6.5 × 10⁻⁴, tiempo fuera 7.2 ns, **1** aviso. Sin carga: 0, 0 y 0. Igual en ambos motores. Los arreglos numéricos de las tablas son idénticos a la línea base `f314eb0` | **PASS** |
| **R5** | `robin_thermal_energy_ev` explícito, en el manifiesto, la GUI y los manuales | `None` y 0.30 eV dan corriente idéntica (`max|ΔI| = 0`); con 0.05 eV la carga colectada aumenta ×1.294; el manifiesto incluye `cathode_back_diffusion.effective_speed_ms` | **PASS** |
| **R6** | Fig. 5 a la malla nativa nz = 750 con ambas condiciones del ánodo desde t = 0 | nz nativo = 750. Frente a la referencia desde t = 0: 4.48 × 10⁻³ RMS (absorbente) y 4.85 × 10⁻³ (flujo cero), criterio < 5 × 10⁻³. La referencia coincide con el VF independiente de A01 a 2.3 × 10⁻³ y 1.3 × 10⁻³ | **PASS** (margen estrecho: 3 % bajo el umbral con flujo cero) |
| **R7** | Dockerfile GPU coherente con el lock | Imagen base `tensorflow:2.22.0-gpu` y lock con `tensorflow[and-cuda]==2.22.0`: versiones coherentes. El `pip install -r` del lock puede volver a descargar CUDA | **PASS**; mejora menor F6 |
| **R8** | Guarda del extractor de v_e y sesgo | `ValueError` con α − η = −2, −0.5 y 0 cm⁻¹. Sesgo de v_e −0.57 % en el dominio documentado (α − η = 0.8 cm⁻¹, FWHM 15 ns); fuera de él, −1.36 % (2 cm⁻¹, 15 ns) y −0.30 % (4 cm⁻¹, 5 ns). El docstring advierte contra el uso con datos experimentales | **PASS**; la guarda depende de que se pase el argumento (F5) |
| **Suite** | 46+ pruebas, 9/9 benchmarks | **49/49**: la verificación contra la literatura (9/9, 31 min) y las otras 48 (5.7 min) en una copia de `152ceb9` con historial de git. Sin historial, la prueba de R1 falla porque necesita `git rev-parse HEAD`: es un requisito del entorno, no un defecto | **PASS** |

### 2.1 Hallazgos nuevos y sustantivos

Solo se listan hallazgos con efecto en resultados, procedencia o reproducibilidad.

**F1 — Procedencia de los instaladores (alta).**
- El build "publicado" dice `git_dirty: true` y una versión que no corresponde (`1.2.0`).
- `assert_clean_python_tree()` ignora todo lo que no es `.py`, aunque `shared/gas_data/*.json` y los `requirements-*.lock` cambian resultados o entornos.
- El ZIP se arma desde el árbol de trabajo.
- En la práctica, el árbol hoy está "sucio" solo por un cambio de finales de línea (CRLF) en `shared/verification.py`. Eso basta para que la etiqueta no garantice nada.
- **Acción:** construir con `git archive`, abortar con cualquier archivo modificado, una sola fuente de versión y nombres versionados.

**F2 — El lector LXCat v1 asigna columnas por subcadena (alta).**

| Caso de prueba | Resultado |
|---|---|
| CSV con `ve (m/s)` | rechazado (solo reconoce "Drift velocity") |
| Salida tipo BOLSIG+ (`Mobility *N`, frecuencias) | rechazada |
| Tipo BOLSIG+ con "Drift velocity" agregada | **importada con α/N × 1.17 × 10⁵ y D_L = D_T = 0, sin aviso** |
| Bloques LXCat (`SPECIES`/`PROCESS`/`COLUMNS`) | rechazado |
| Salida LoKI-B (`RedField`, `RedTow`, …) | rechazada |
| Encabezados sin espacios dobles | rechazado |
| Sin columnas de difusión | rechazado (por v_e, no por la falta de D) |
| Unidades cm | rechazado (no hay conversión de unidades) |

- La causa del error grave: la regla "alpha ← ionization" captura primero la columna "Total ionization freq. /N".
- No hay rangos físicos que detecten un error de unidades.
- **Acción:**
  - de inmediato, una corrección mínima: coincidencia exacta de cantidad y unidad, D obligatoria y rangos de cordura;
  - en E1.1, lectores por formato.

**F3 — `--gas-table` y procedencia en el manifiesto (alta).**
- La tabla importada se registra por nombre con `overwrite=True`, pero solo se usa en modo `field_dependent_table` y cuando su nombre coincide con el del gas.
- En el modo por omisión (`fixed_coefficients`) no tiene efecto, y aun así el manifiesto escribe `gas_table_provenance`. Un tercero leería que la corrida usó esa tabla.
- `check_table_model_consistency` (bulk/flux frente al modo de deriva) existe pero no se llama en el flujo de ejecución.
- `import-gas` marca por omisión `verified_lxcat`.

**F4 — Validez física de `fixed_coefficients` con carga espacial (media).**
- Con N₀ = 3 × 10⁹ y 10¹⁰, la distorsión de pico es 6.3 y 20 (600 % y 2000 %).
- El solucionador es estable y convergente, pero α, η, v_e y D evaluados al E/N nominal no describen ese campo.
- El usuario solo recibe el aviso previo del estimador, que con la carga espacial activada no aparece.
- En modo tabla, el mismo caso con N₀ = 10¹⁰ deja el 3.5 % de las celdas fuera del rango de E/N de la tabla de SF₆, y R4 emite un solo aviso genérico.
- **Acción:** un aviso posterior a la corrida cuando la distorsión medida supere 10 %, y una bandera en el manifiesto.

**F5 — Guarda opcional del extractor (baja).** `net_ionization_m1` debe ser obligatorio en `_extract_drift_velocity_midpoints`; hoy la guarda solo actúa si quien llama lo pasa.

**F6 — Docker (baja).** Evitar reinstalar `tensorflow[and-cuda]` sobre una imagen base que ya lo trae; eso duplica unos 3 GB y abre la puerta a versiones mezcladas.

**Observación sin acción inmediata.** El paso de tiempo no incluye el límite de relajación dieléctrica (τ = ε₀/(e n μ)). Con `pui = 1` no se observó inestabilidad hasta N₀ = 10¹⁰ ni diferencias apreciables en Δt. Conviene registrarlo como límite conocido en el manual y volver a evaluarlo si se relaja `pui`.

---

## 3. Tarea 2 — Revisión de LXCat v1 y plan v2

### 3.1 Lo que está bien en v1

- `GasProvenance` con fuente, DOI, fecha, definición (`bulk|flux`, `PT|SST`) y estado de verificación.
- Esquema JSON versionado (`schema_version`) y plantilla `TEMPLATE_lxcat_gas.json`.
- Subcomandos `gas-tables`, `validate-gas` e `import-gas`, y la opción `--gas-table`.
- Las tablas integradas no cambiaron numéricamente (verificado contra `f314eb0`).

### 3.2 Lo que falta para usar fuentes reales

| Tema | Estado v1 | Requisito v2 |
|---|---|---|
| Formatos | Un lector genérico por subcadenas | Lectores específicos: bloques LXCat (legacy), JSON LXCat 3, BOLSIG+ (con μN → v_e), LoKI-B, tabla Magboltz y CSV con un mapa de columnas explícito |
| Columnas faltantes | D = 0 sin aviso | E/N, α/N, v_e y N·D_L obligatorias; N·D_T con una política declarada |
| Unidades | Ninguna verificación | Conversión explícita y rangos de cordura por cantidad |
| Procedencia | Por tabla | Por columna: fuente, DOI, SHA-256 del archivo, definición e incertidumbre |
| Dependencia en E/N | Solo α, η, v_e y D | También δ/N y σ/N (desprendimiento y estabilización) y K0 de cada ion, como funciones de E/N |
| Interpolación | Spline cúbica con recorte a cero | Unión de mallas; PCHIP log-log; rango válido por columna |
| Consistencia | Función no usada | Matriz en `validate()`: bulk + PT ↔ `standard_drift`, flux + SST ↔ `flux_coupled_2007`, con conversiones |
| Mezclas | No contempladas | Tablas electrónicas medidas o calculadas **para la mezcla**; ley de Blanc solo para la movilidad iónica con especie declarada |
| GUI | Sin carga automática | Carga de `shared/gas_data/`, insignia de procedencia y bloqueo si la consistencia falla |

### 3.3 Definiciones bulk/flux y PT/SST

Las relaciones que debe implementar `shared/lxcat_convert.py`:
- en el modelo acoplado de flujo: W ≈ w + (α − η) D_L;
- el coeficiente estacionario a partir de los de pulso: α_SST = [W − √(W² − 4 D_L ν)] / (2 D_L), con ν = (α − η)_PT · W.

En SF₆ cerca del campo crítico, la diferencia entre W y w es de pocos por ciento. Lejos del campo crítico (α − η grande) la corrección crece y no debe ignorarse al comparar con LXCat.

### 3.4 Mezclas y gases de interés

- **SF₆/N₂ y SF₆/CO₂:** las tablas electrónicas no son aditivas, porque la función de distribución de energía cambia con la composición. Se requieren mediciones o cálculos Boltzmann de la mezcla.
- **HFO (por ejemplo, HFO-1234ze(E)) y C4-FN o C5-FK en mezcla:** pocas mediciones de Townsend pulsado. La base UNAM es la fuente de referencia natural, por lo que se recomienda priorizarlas en la importación.
- **Gases nobles (Ar):** cuidado con los iones moleculares (Ar₂⁺) en la fase iónica y con la dependencia en presión. El esquema v2 admite un segundo índice en presión.

### 3.5 Criterios para congelar las tablas (cierre de M9)

Se detallan en las instrucciones para Antigravity (E1.1). En resumen:
1. jerarquía de fuentes (base UNAM de Townsend pulsado → otra base medida → Boltzmann solo para D_T y extrapolación);
2. rango mínimo de E/N por gas;
3. concordancia con una segunda fuente en ≥ 80 % de los puntos;
4. prueba de cierre con SIMAV-Fit (χ²/gl ≤ 2 en 3–5 formas de onda medidas);
5. revisión por dos personas, etiqueta `gaspack-<gas>-v1.0` y SHA-256 fijado en una prueba;
6. citación y permiso del dueño de la base para redistribuir tablas en el instalador.

---

## 4. Tarea 3 — Validación de la recomendación de cómputo y del algoritmo de ajuste

### 4.1 CPU frente a GPU

La demostración sintética guardada en `ajuste_datos_experimentales/` (2 núcleos) dio:

| Estrategia | Tiempo | Error en D_L |
|---|---|---|
| Ajuste directo, nz = 200 | 16 s | −37 % |
| Ajuste directo, nz = 400 | 227 s | −6.7 % |
| Ajuste directo, nz = 800 | 942 s | −3.8 % |
| Dos fidelidades (167 corridas baratas + 3 finas) | 181 s | −2.0 % |

- Con ruido de 1 %, la incertidumbre 1σ fue: v_e 0.02 %, α − η 0.0025 cm⁻¹, α + η 1.6 % y D_L 4.4 %.
- En mallas pequeñas, TF en CPU es más lento que Numba.

**Conclusión, que se mantiene:**
- **El ajuste diario no necesita GPU.** Un ajuste de 4 parámetros requiere ~10² corridas baratas y ≤ 4 finas. En la laptop de 16 núcleos, con el Jacobiano en paralelo (5 procesos), el estimado es de 1–3 min por traza.
- **La GPU conviene** para:
  - bibliotecas de >10³ simulaciones (emuladores, mapas de identificabilidad);
  - mallas 2D finas con láser transversal;
  - barridos futuros con carga espacial en modo tabla.
  
  Allí `run_gpu_parameter_sweep` con TF-XLA en lotes es la herramienta adecuada.

### 4.2 Ajustes al algoritmo respecto a la recomendación anterior

| Aspecto experimental | Tratamiento en SIMAV-Fit |
|---|---|
| Ruido | σ del pretrigger; término relativo f_rel·m; corrección de la covarianza por autocorrelación del ruido (el ruido del osciloscopio filtrado está correlacionado y subestima σ si se trata como blanco) |
| Artefacto de disparo del láser | Máscara temporal configurable; opción de restar un disparo en blanco con alto voltaje apagado; el reporte muestra residuos dentro de la máscara |
| Fases electrónica e iónica | Etapas separadas (ns y µs); remuestreo por décadas o peso por fase, para que ninguna domine; ajuste conjunto opcional con varias trazas a distinta ganancia, que comparten parámetros físicos |
| Filtro RC medido | τ_RC fijo desde la respuesta al escalón; si no existe, parámetro de estorbo con prior gaussiano. Propagar la incertidumbre de τ a D_L y v_e, que son los más sensibles |
| Amplitud, línea base y t₀ | Proyección variable por traza (lineal) y búsqueda 1D de t₀ sobre la interpolación, sin simulaciones extra |
| Sesgo de malla | Dos fidelidades con corrección amortiguada y verificación final con malla duplicada; error si D_L se mueve > 1σ |

### 4.3 Qué se fija y qué se ajusta

| Fijo (medido o calibrado) | Ajustado (etapa electrónica) | Ajustado (etapa iónica) |
|---|---|---|
| Separación d, presión p y temperatura T (con su incertidumbre propagada) | v_e (W bulk o w flux, según el modo) | K0 de iones positivos y negativos |
| τ_RC y respuesta del amplificador | α − η | δ/N (desprendimiento) |
| FWHM y posición del láser | α + η (requiere la fase iónica o varias presiones) | σ/N (estabilización) |
| Geometría y malla de referencia | D_L | — |
| D_T (de Boltzmann; poco sensible en geometría axial) | Amplitud, línea base y t₀ por traza (proyectados) | — |

### 4.4 Nombre

Se recomienda **SIMAV-Fit**:
- paquete `simav_fit/`, para evitar choques con un `fit` genérico;
- subcomando `simav_axisimetrico.py fit`;
- pestaña "SIMAV-Fit" en la GUI.

Vive en el mismo repositorio y llama al mismo `run_cpu_simulation`, de modo que el modelo directo y el de ajuste no se separen.

---

## 5. Especificación de la Fase E2 (resumen)

La especificación completa está en `docs/ANTIGRAVITY_TASKS_A03_FASE_E.md`, sección E2. Los criterios de aceptación:

| ID | Criterio |
|---|---|
| A1 | Datos sintéticos (Fig. 1(b), ruido 1 %): los 4 parámetros dentro de 1σ; ≤ 4 corridas finas; ≤ 3 min en 16 núcleos |
| A2 | Con solo el modelo barato, la verificación de malla detecta el sesgo de D_L y aborta |
| A3 | 20 semillas de ruido: cobertura 1σ entre 55 % y 80 %, también con ruido correlacionado |
| A4 | Artefacto de disparo: dentro de 1σ con máscara; sin máscara, el reporte marca residuo sistemático |
| A5 | Dos trazas con ganancias distintas: α + η dentro de 1σ |
| A6 | τ_RC +20 %: el reporte cuantifica el sesgo inducido |
| A7 | Etapa iónica: δ y σ dentro de 2σ |
| A8 | Reproducibilidad bit a bit; manifiesto con SHA-256 de los datos y de las opciones |
| A9 | Aceleración del Jacobiano ≥ 3× con 5 procesos |
| A10 | Exporta W bulk y α_PT; la conversión a w flux y α_SST coincide con `lxcat_convert` |

---

## 6. Veredictos actualizados

| Área | A02 | A03 |
|---|---|---|
| Física del modelo y benchmarks | Adecuada, con correcciones | **Adecuada.** 9/9 benchmarks; carga espacial estable y convergente |
| Paridad Numba/TF | Adecuada | **Adecuada** (10⁻¹⁵ en modo fijo; 4.6 × 10⁻⁴ en modo tabla con carga extrema) |
| Procedencia y reproducibilidad | Parcial | **Parcial:** manifiesto bueno; instaladores y `--gas-table` con huecos (F1, F3) |
| Datos de gas (M9) | Pendiente | **Pendiente:** esquema v1 listo; lector no apto para fuentes reales (F2) |
| Ajuste de datos experimentales | Recomendación | **Especificado** (E2), con criterios medibles |
| Distribución (instaladores y Docker) | Parcial | **Parcial** (F1, F6) |

---

## 7. Acciones sugeridas

1. **Ahora (usuario):**
   1. revisar y, si está de acuerdo, pasar `docs/ANTIGRAVITY_TASKS_A03_FASE_E.md` a Antigravity en modo Planning;
   2. pedirle que empiece por F0 (etiqueta `v1.3.1-lxcat-v1`, rama `fase-e-a03`, `.gitattributes`).
2. **Antes de importar datos reales:** que Antigravity cierre F2 y F3. Hasta entonces, no usar `import-gas` con archivos de BOLSIG+ ni de la base UNAM.
3. **Para E1.1 (grupo):** exportar de LXCat (base UNAM), BOLSIG+ y LoKI-B **un archivo real por formato** para SF₆ y N₂, y dejarlos en `tests/fixtures/gas_data/`. Sin ellos, los lectores quedan sin probar.
4. **Para E2 (grupo):** reunir 3–5 formas de onda medidas en el ICF (SF₆, distintos E/N), con:
   - un disparo en blanco;
   - la respuesta al escalón del circuito (τ_RC);
   - el registro de d, p y T.
   
   Son la prueba de cierre de M9 y la validación de SIMAV-Fit.
5. **Siguiente auditoría (A04):** después de `v1.4.0-a03`, verificar F1–F6 y los lectores de E1.1 con los archivos reales.

---

## Anexo — Archivos de evidencia (`verification_results/audit_A03/`)

| Archivo | Contenido |
|---|---|
| `a03_tarea1_checks.py` | R2, R4 y R5, R6 nativa, R8 y casos borde de R3 |
| `a03_tarea1_dt_convergence.py` | Convergencia en Δt con carga espacial fuerte |
| `a03_tarea2_lxcat_parser.py` | 8 casos de formato para el lector LXCat v1 |
| `tarea1_checks_A.csv`, `_B.csv`, `_C.csv` | Resultados por ítem (C: R5, R6 con ambas condiciones, R8) |
| `r3_casos_borde_carga_espacial.csv` | 12 corridas: modo × N₀ × motor |
| `r3_convergencia_dt_carga_espacial.csv` | CFL 0.4 frente a 0.1 |
| `tarea2_parser_lxcat_v1.csv` | Resultado del lector por caso |
| `carchive.py` | Extracción del payload de los instaladores |
