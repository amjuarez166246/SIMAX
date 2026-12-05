# Reauditoría técnica independiente — SIMAV_AXISIMETRICO

**Fecha:** 2026-12-04
**Objeto:** `HEAD` = `c86b11c` (etiqueta `v1.2-es-docs`), comparado contra:
- la línea base `f314eb0`;
- la auditoría original `docs/SIMAV3D_AUDIT_REPORT_2026-12-04.md`.

**Alcance:** código (`shared/`, `cpu_version/`, `gpu_version/`, `gui/`, `packaging/`), las 39 pruebas, la documentación en español, `dist/` y `electrodeless explanation/`.

**Criterio:** se recomiendan solo cambios sustantivos:
- errores de física;
- inconsistencias numéricas;
- inestabilidades;
- divergencias CPU/GPU/lotes;
- sesgos en ajustes cuantitativos;
- riesgo de corromper resultados.

No se proponen cambios de estilo. Las observaciones menores se registran en §5 sin recomendación.

---

## 1. Dictamen ejecutivo

**Calificación global: apto para uso científico en el régimen verificado.**

Hay 8 recomendaciones sustantivas. Ninguna toca el núcleo de transporte y reacción en el régimen sin carga espacial. Dos de ellas afectan la distribución del programa y el aviso de carga espacial; conviene atenderlas antes de usarlo fuera del grupo.

**Hallazgos de la auditoría original (C1, M1–M9, m1–m14, E1–E5).** Todos están atendidos y se verificaron por ejecución independiente, con las configuraciones de la auditoría original y no las de las pruebas del repositorio. Quedan abiertas dos decisiones que la auditoría ya dejaba al grupo: la fuente de las tablas de gas (M9) y el archivo de entrada Fortran de la Fig. 8.

**Brechas originales ya cerradas:**

| Brecha | Antes | Ahora |
|---|---|---|
| TF frente a Numba con carga espacial, modo tabla | 30 % RMS y +44 % en el pico | 1.2 × 10⁻¹⁵ RMS |
| C1: corriente en la fase iónica (TF) | 10²⁷⁶ A | Coincide con Numba a 3 × 10⁻⁵ RMS |
| M1: doble conteo de retrodifusión | 0.397 N₀ colectados | Thomson–Loeb reproduce P_esc exactamente; el modelo robin es independiente del CFL (< 2.2 × 10⁻⁴) |

**Pruebas.**
- Hay 39 pruebas recolectadas sin `PYTHONPATH`, y las 39 pasan. Por el límite de tiempo, 38 corrieron en una sola sesión y la 39.ª, por separado.
- Las tolerancias de `shared/verification.py` se endurecieron.
- Ninguna línea de `tests/` se eliminó.
- Los números de las tablas de gas no cambiaron.

**Hallazgos nuevos.**
- **Instalación y distribución.** Los instaladores de `dist/` contienen el código previo a las correcciones (R1). La imagen Docker GPU no corresponde a los lockfiles (R7).
- **Física fuera del núcleo:**
  - el estimador de distorsión por carga espacial usa el estado final y subestima 79× en corridas largas (R2);
  - TF diverge en modo tabla cuando `poisson_update_interval > 1` (R3);
  - las tablas se recortan bajo carga espacial fuerte (R4).
- **Ajuste de datos:**
  - ε₀ tiene dos convenciones (R5);
  - la malla nativa del preset de la Fig. 5 deja un error de 1.4 % (R6);
  - el extractor de v_e tiene un dominio limitado (R8).

## 2. Cumplimiento de la auditoría original (a–k)

**Cómo se midió.** Contenedor con 2 núcleos y Python 3.13: NumPy 2.5.3, SciPy 1.18.1, Numba 0.68.1 y TensorFlow-CPU 2.22.0. No hubo GPU física: `tf_xla_cpu` ejecuta la misma clase `TRT2DTFXLACPU` que `tf_xla_gpu`; `gpu_version/solver.py` solo elige el dispositivo.

**Referencias externas.** No comparten código con el proyecto:
- el volumen finito 1D de iones con ánodo seleccionable;
- el oráculo 1D de deriva y reacción de la auditoría original.

**Archivos.** Los scripts y CSV están en `verification_results/reaudit_2026-12-04/`.

| Ítem | Verificación realizada | Resultado medido | Estado |
|---|---|---|---|
| **a) C1/P1** | Preset Fig. 4 con malla nativa 16 × 200 y D_L,e = D_T,e = 10⁴ cm²/s; `tf_xla_cpu` contra `numba_cpu` | Todas las corrientes son finitas. Corriente iónica: **3.1 × 10⁻⁵** RMS relativo. I_Sato: **9.4 × 10⁻⁶**. \|I_e\| = 0 después de 1 µs | Cumple |
| **b) M1/P2** | Recolección con α = η = 0, pulso de 5 ns y R_c = 0.15; casos tipo SF6 y tipo Ar (D_L de 2 × 10³ y 2 × 10⁵) | Thomson–Loeb: recolectado/ideal = P_esc (0.6442; 0.2068). robin: 0.6161 / 0.1875 / 0.1882; CFL 0.4 contra 0.05 difiere 2.8 × 10⁻⁵ / 2.2 × 10⁻⁴ / 0. `validate()` rechaza thomson_loeb con `enable_robin_sink=True` | Cumple |
| **c) M2/P5** | SF6, 50 Torr, 361 Td, N₀ = 3 × 10⁸, 24 × 128, numérica por defecto (CFL 0.4); ambos modos; también `ssprk3` y `poisson_update_interval = 4` | I_Sato TF contra Numba: **≤ 1.2 × 10⁻¹⁵** RMS en 5 de 6 combinaciones (distorsión pico de 0.78–0.83). **Excepción:** en modo tabla con `pui = 4`, TF se detiene con `FloatingPointError` a 69.7 ns; Numba termina (ver R3) | Cumple, con R3 |
| **d) M3/P3** | `run --preset deUrquijo2007_Fig4_IonDrift`; ida y vuelta por JSON con el CLI; alias `simav3d.py` | Malla 16 × 200. La forma de onda por JSON es idéntica a la de la ejecución directa (desviación 0.0). El alias imprime el aviso de obsolescencia y devuelve 0 con un intérprete estándar (ver §5) | Cumple |
| **e) M4/P4** | Nueva referencia de la Fig. 5 contra el VF 1D independiente de la auditoría; SIMAV con ambas condiciones de frontera en el ánodo | Referencia contra VF independiente: **0.23 %** (ánodo absorbente) y **0.13 %** (flujo cero); I(0⁺) dentro de 0.4 %. Ánodo absorbente por defecto; `zero_flux` seleccionable; la diferencia entre ambas es 7.2 %. SIMAV con la malla nativa del preset (nz = 250): 1.38 % / 1.35 %. Con nz = 750, la verificación del repositorio da 0.45 % (ver R6) | Cumple, con R6 |
| **f) M5** | 8 configuraciones no soportadas en `run_gpu_parameter_sweep` | Las 8 se rechazan con `ValueError`: carga espacial, robin, ssprk3, y diferencias en r_elec, r_max, reaction_mode, flux_scheme o BC del ánodo | Cumple |
| **g) M6/M8/P6/E3** | Figs. 8 y 9(b) contra el oráculo 1D independiente (N = 800); Figs. 2 y 3 y Poisson MMS según el reporte del repositorio | Fig. 8: **1.49 %**; Fig. 9(b): **1.51 %** (nz = 200; la auditoría original medía 1.49 % y 1.50 %). Reporte del repositorio: Fig. 2 en 0.56 % y 0.60 % (ambos modos); Fig. 3 en 1.21 %, 1.27 % y 0.40 %; Poisson MMS de orden 1.81–1.97 en mallas uniforme y refinada en z₀ | Cumple |
| **h) M7/P7/E5** | `pytest` sin `PYTHONPATH`; lockfiles; Dockerfile.gpu; manifiesto | Se recolectan 39 y pasan 39. `pythonpath = ["."]`; existen `requirements-{cpu,gpu}.lock`. Dockerfile fija `numpy>=1.26.4,<2.1`. El `.npz` del CLI incluye el manifiesto (backend, config, git_hash, packages, platform, python_version, timestamp_utc) | Cumple, con R7 |
| **i) M9** | `git diff f314eb0 HEAD -- shared/swarm_presets.py` | **Ningún** valor tabulado cambió. `source="unverified"` en las 4 tablas. Hay `UserWarning` fuera de rango de E/N | Cumple (falta la decisión del grupo) |
| **j) m1** | Constante de FWHM | `EQ7_FWHM_OVER_T0 = 1.154942254` usada en `t0_s` | Cumple |
| j) m2 | Convención de ε₀ | Documentada: ε₀ = k_BT en `thermal_speed_from_energy` | Cumple (ver R5) |
| j) m3 | Fuente de cuerda | Cuadratura de Gauss–Legendre por celda y escalamiento con m | Cumple |
| j) m4 | Malla radial | Estiramiento geométrico; existe `stretch_ratio_max` | Cumple |
| j) m5 | Caso nr = 1 | Peso de colector 1.0 | Cumple |
| j) m6 | `_compute_dt` (Numba y TF) | Incluye \|D_rz\|/(ΔrΔz) y la tasa de Robin | Cumple |
| j) m7 | Bandera sin uso | `use_imex_reactions` eliminada; los JSON antiguos siguen cargando | Cumple |
| j) m9 | Validación del enjambre | `SwarmConfig.validate()` | Cumple |
| j) m10 | GUI | Índices de los selectores tomados de `cfg`; superposición analítica restringida a `axial_cathode`/`standard_drift`; `R_c` deshabilitado en modo `ideal` | Cumple |
| j) m11 | Instalador | Escritorio mediante `GetFolderPath`; marcador `.simav_installed`; rechaza carpetas no vacías | Cumple |
| j) m12 | Inyección del láser | CDF promediada por paso en Numba y TF; la paridad de C1 y M2 lo confirma | Cumple |
| j) m13 | Extractor de v_e | Los 3 pulsos de la Fig. 1 quedan dentro de 1 %: 1.2516, 1.2493 y 1.2428 × 10⁷ cm/s | Cumple en su dominio (ver R8) |
| j) m14 | Manual | Hipótesis de anillo de guarda declarada | Cumple |
| j) E1 | Portadores recortados | `clipped_carrier_count` en `metadata`: 0 en los presets de Ar, N₂ y SF6 | Cumple |
| j) E2 | Aviso de distorsión | Existe y se dispara | Cumple, con R2 |
| j) E4 | Positividad | Mismo resguardo en Numba, en la rama multitasa, en TF y en lotes | Cumple |
| **k)** | Integridad del proceso | No se aflojaron tolerancias; ninguna prueba se debilitó ni se borró. `electrodeless explanation/` sin cambios. La documentación en español conserva términos y cifras (ver §5). `dist/` no se tocó, pero tampoco se regeneró (R1) | Cumple, con R1 |

## 3. Recomendaciones sustantivas

| ID | Prioridad | Tipo | Hallazgo y evidencia | Acción | Criterio de aceptación |
|---|---|---|---|---|---|
| **R1** | **Alta** | Riesgo de resultados incorrectos | `dist/Simav3D_{CPU,GPU}_Installer.exe` son del 2026-12-04, 07:32–07:33 UTC, anteriores a A1. `build_installers.py` incrusta `simav_axisimetrico_payload.zip` con el código de ese momento, así que quien instala desde el `.exe` recibe C1, M1 y M2. La documentación cita `SIMAV_AXISIMETRICO_*_Installer.exe`, que no existe. | Regenerar ambos instaladores desde `HEAD` con los nombres nuevos. Escribir el `git_hash` en el payload y en el manifiesto de instalación. Mover los `.exe` viejos a `dist/_to_delete/`. | Existen `dist/SIMAV_AXISIMETRICO_{CPU,GPU}_Installer.exe` con fecha posterior al último commit. El payload contiene `simav_axisimetrico.py` y el `git_hash` de `HEAD`. Instalado en una carpeta limpia, `verify` da 9/9. |
| **R2** | **Alta** | Física: aviso de carga espacial | El estimador E2 (`solver.py:728`, `tf_xla_solver.py:1136`) usa los portadores al final de la corrida. Medido en el preset de la Fig. 4 sin Poisson (ganancia e^{(α−η)d} = 54.6): con t_end = 110 ns da **1.24 %**; con t_end = 24 µs da **0.016 %**, una subestimación de 79×. Con N₀ ≥ 2 × 10⁶ la distorsión real pasa de 2 % y el aviso no se dispara en corridas largas. | Acumular durante la corrida el máximo del contenido de cada especie (o de ΔE/E₀ estimado) y usar ese máximo, en Numba y en TF. | El mismo preset da la misma estimación (±5 %) con t_end de 110 ns y de 24 µs. Con N₀ = 2 × 10⁶ el aviso se dispara en ambos casos. Hay una prueba nueva para Numba y TF. |
| **R3** | Media | Divergencia CPU/GPU | SF6, 50 Torr, N₀ = 3 × 10⁸, 24 × 128, `field_dependent_table`, `poisson_update_interval = 4`: TF lanza `FloatingPointError` (Ie = NaN) a 69.7 ns, con E/N local que crece a valores no físicos antes del fallo; Numba termina. En modo fijo con `pui = 4`, la paridad es 8 × 10⁻¹⁶, así que el problema está en el camino de tabla entre resoluciones de Poisson. | Encontrar qué se evalúa con campos obsoletos en TF con `pui > 1` en modo tabla y corregirlo, o rechazar esa combinación en `validate()` para ambos motores. Comprobar también que la corrida de Numba sea físicamente consistente. | Paridad TF contra Numba < 10⁻³ RMS en modo tabla con `pui = 4`, o rechazo explícito con mensaje en ambos motores. Prueba añadida. |
| **R4** | Media | Física: tablas fuera de rango | Con carga espacial fuerte, el E/N local en SF6 baja a 137–145 Td (y más en el caso divergente), por debajo del mínimo de la tabla (150 Td): los coeficientes quedan congelados en sus valores de 150 Td, donde α−η cambia rápido. Además, el `UserWarning` se emite en **cada** resolución de Poisson (cientos por corrida). | Registrar en `metadata` y en el manifiesto la fracción de celdas y de tiempo con E/N fuera de rango, y avisar una sola vez por corrida. Al cargar las tablas citadas (M9), cubrir el rango que alcanza la carga espacial: para SF6, al menos de 100 a 600 Td. | `metadata['en_out_of_range_fraction']` existe. Una sola advertencia por corrida. Prueba con el caso de SF6. |
| **R5** | Media | Sesgo de ajuste | ε₀ se interpreta de dos formas: Thomson–Loeb usa v_inj = √(2eε₀/m) y Robin usa v_th = √(8eε₀/πm). Con los mismos (ε₀, R_c), la carga colectada difiere: 0.644 contra 0.616 (SF6) y 0.207 contra 0.188 (Ar), entre 4 y 9 %. Un ε₀ o un R_c ajustado con un modelo no sirve para el otro. | Separar el parámetro de energía térmica del sumidero Robin (por ejemplo, `robin_thermal_energy_ev`, con un valor por defecto documentado), y registrar el modelo de retrodifusión y sus parámetros en el manifiesto. | Hay parámetro separado, documentado en los manuales (inglés y español) y presente en el manifiesto. Una prueba muestra que robin con v_th tomado de ε₀ reproduce el valor actual. |
| **R6** | Media | Sesgo de ajuste (discretización) | El preset de la Fig. 5 con su malla nativa (nz = 250) da **1.38 %** RMS contra la referencia. La verificación pasa (0.45 %) solo porque fuerza nz = 750. Quien ajuste D_L,p con la malla del preset tendrá error de discretización comparable a la señal de difusión. | Subir la malla nativa del preset a la que pasa la tolerancia, o hacer que el preset avise del error de malla. En el flujo de ajuste, exigir que el error de malla se compruebe (por ejemplo, comparando con nz duplicado). | El preset de la Fig. 5 con su malla nativa da < 0.5 % contra la referencia, o existe una verificación automática de convergencia de malla documentada para ajustes. |
| **R7** | Media | Reproducibilidad CPU/GPU | `Dockerfile.gpu` parte de `tensorflow:2.18.0-gpu` con `numpy<2.1`, mientras que `requirements-gpu.lock` fija TF 2.22.0 y NumPy 2.5.1. Las corridas en Docker GPU no usan la pila registrada en el lockfile ni en el manifiesto de referencia. | Alinear la imagen con el lockfile (imagen base TF 2.22 GPU e instalación desde el lock), o generar un `requirements-docker-gpu.lock` propio y documentar la diferencia. | `docker build` instala exactamente el lock correspondiente. El manifiesto de una corrida en Docker coincide con ese lock. |
| **R8** | Baja | Sesgo de ajuste (uso futuro) | `_extract_drift_velocity_midpoints`, probado sobre formas de onda analíticas exactas, falla si α < η: error de **+225 % a +477 %**. Con α > η tiene un sesgo que crece con (α−η) y con la FWHM: de −0.05 % (0.8 cm⁻¹, 5 ns) a −3.8 % (8 cm⁻¹, 15 ns). Hoy solo lo usa la verificación (α−η = 0.8 cm⁻¹), donde es válido. | Antes de usarlo con datos (ajuste inverso en la hoja de ruta): lanzar un error si (α−η)·d ≤ 0 y documentar el sesgo, o sustituirlo por el ajuste de la forma de onda convolucionada completa. | Prueba que exige el error con α < η y sesgo < 0.5 % en el dominio documentado. |

### Subsistemas sin cambios necesarios

- **Transporte SG–MUSCL y reacciones (Numba y TF), sin carga espacial.** Sin cambios necesarios: C1, paridad de 3 × 10⁻⁵; Figs. 8 y 9(b) iguales al oráculo independiente.
- **Carga espacial en modo `fixed_coefficients`.** Sin cambios necesarios: paridad TF/Numba de 8 × 10⁻¹⁶ con ssprk2, ssprk3 y `pui` = 1 y 4.
- **Modelos de retrodifusión (separación y CFL).** Sin cambios necesarios en el código; lo que falta es la convención de parámetros (R5).
- **Referencia y condición de frontera del ánodo para iones positivos.** Sin cambios necesarios: 0.23 % y 0.13 % contra el VF independiente.
- **Validación del barrido por lotes.** Sin cambios necesarios: 8 de 8 rechazos.
- **CLI y ida y vuelta por JSON.** Sin cambios necesarios.
- **Fuente transversal, cuadratura y malla radial (m3, m4).** Sin cambios necesarios.
- **Positividad del modo flux-coupled en los presets de gas.** Sin cambios necesarios: 0 portadores recortados en Ar a 10 Torr, N₂ a 20 Torr y SF6 a 50 Torr; Pe_gap de 347 a 2422.
- **Poisson** (orden 1.81–1.97) y **circuito RC y corriente de Sato.** Sin cambios necesarios.

## 4. Dictamen por caso de uso (comparado con el 2026-12-04)

| Caso de uso | 2026-12-04 (auditoría) | Ahora (reauditoría) |
|---|---|---|
| Numba CPU, cátodo axial, sin carga espacial | Listo con revisiones menores | **Listo** |
| Láser transversal o híbrido, sin carga espacial | Listo con revisiones menores | **Listo** |
| TF-XLA y barrido por lotes, sin carga espacial | Revisiones mayores (C1, M2, M5) | **Listo**. Lógica verificada en TF-CPU; falta una corrida de humo en GPU física |
| Carga espacial, `fixed_coefficients` | Revisiones mayores (M2) | **Listo** (paridad de 10⁻¹⁵) |
| Carga espacial, `field_dependent_table` | Revisiones mayores (M2, M9) | **Condicionado**: R3 y R4, y tablas sin fuente (M9). Usar `pui = 1` |
| Ajuste de formas de onda experimentales | Revisiones mayores (M1, M9) | **Condicionado**: requiere tablas citadas (M9), R2, R5 y R6, y declarar `reaction_mode` y el modelo de retrodifusión |
| Distribución a otros equipos mediante `.exe` | No evaluado | **No usar** hasta atender R1; usar git o el payload regenerado |

## 5. Observaciones no sustantivas (registradas, sin recomendación)

- **Alias `simav3d.py`.** Falla con `ModuleNotFoundError` solo cuando `PYTHONSAFEPATH=1` (entorno aislado de esta reauditoría). Con un intérprete estándar funciona (rc = 0, con aviso).
- **Docstrings.** `shared/cathode.py` y `config.py:92` todavía dicen "FWHM = 1.15 T₀". El código usa la constante exacta.
- **Documentación en español.**
  - Son idénticos en cifras: `README_ES.md`, `Traspaso_y_Hoja_de_Ruta.md` y `Estrategia_de_Portabilidad.md`.
  - El manual y la guía difieren solo en anchos de columna de LaTeX, puertos y fragmentos de código omitidos.
  - `Informe_Auditoria_2026-12-04.md` es una **adaptación condensada** (17.6 kB frente a 38.5 kB). Las cifras que conserva coinciden con el original.
- **Cambios sin commit.** Solo de espacios en blanco: fin de línea en `docs/ICF_UNAM_TRT2D_Manual.tex` y BOM en `packaging/install_{cpu,gpu}.ps1`.
- **Elección de `reaction_mode`.** Es una decisión de modelado, no un defecto (M6). Cambia la carga colectada respecto a `standard_drift` en −6.4 % (Ar, 10 Torr), −2.9 % (N₂, 20 Torr) y +0.03 % (SF6, 50 Torr). Todo ajuste debe declararla.
- **Estimador E2 al inicio de la corrida.** Sobreestima: 19.2 frente a 0.80 de Poisson en el caso de SF6 a 140 ns. Es conservador y no se recomienda cambiarlo, salvo lo indicado en R2.
- **Presets de la Fig. 5 y Figs. 8/9(b) con N₀ = 10⁶.** Disparan el aviso E2 (31 % y 96 %). Es la normalización del artículo; las corrientes sin Poisson son lineales en N₀.
- **Tiempo de `pytest`.** En 2 núcleos con otros procesos tarda unos 57 min. En la laptop de 16 núcleos debe ser mucho menor.

## 6. Archivos

- **Scripts:** `verification_results/reaudit_2026-12-04/scripts/reaudit_batch{1,2,3}.py`.
- **Resultados:**
  - `batch1_checks.csv`
  - `m1_back_diffusion_models.csv`
  - `batch2_checks_A.csv`
  - `batch2_checks_B.csv`
  - `m2_space_charge_parity.csv`
  - `fig1_ve_extractor_bias.csv`
  - `timing_2core_container.csv`
- **Tareas para Antigravity:** `docs/ANTIGRAVITY_TASKS_REAUDITORIA.md`.
