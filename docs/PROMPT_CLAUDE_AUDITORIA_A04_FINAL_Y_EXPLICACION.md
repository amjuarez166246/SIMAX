# Prompt para Claude — Auditoría Integral Final (A04), Organización del Repositorio y Carpeta `explicacion/` (SIMAV_AXISIMETRICO v1.5.0)

> **Cómo usar este archivo:** copia todo el bloque desde `---` hacia abajo y pégalo directamente en una sesión de Claude (Claude Code / Claude con acceso a esta carpeta).

---

Actúa como **auditor científico-computacional independiente, arquitecto de software y divulgador técnico** para el proyecto **SIMAV_AXISIMETRICO** (simulador 2D axisimétrico de descargas de Townsend pulsadas con resolución temporal — TRT — del ICF-UNAM).

## Contexto exacto del estado actual

- **Repositorio / carpeta activa:** `Simav 3D` (paquete `SIMAV_AXISIMETRICO`, versión `1.5.0`).
- **Rama y commit actual:** `master` en `d93bd18` (merge *fast-forward* desde `fase-e-a03`).
- **Etiquetas de Git vigentes (NO mover, borrar ni reescribir ninguna):**
  - `v1.1-audit-fixes` (Fase A)
  - `v1.2-rename` (Fase B)
  - `v1.2-es-docs` (Fase C)
  - `v1.3-reaudit-fixes` (`998a1df`, Fase D)
  - `v1.3.1-lxcat-v1` (`152ceb9`, estado auditado por A03)
  - `v1.4.0-a03` (`8c0330b`, Bloque F: correcciones F0–F6 e instaladores `_v1.4.0.exe`)
  - `v1.4.1-lxcat-v2` (`43c6f47`, Bloque E1.1: LXCat v2, 6 lectores, PCHIP log-log, `lxcat_convert`, GUI)
  - `v1.5.0-simav-fit` (`d93bd18`, Bloque E2: paquete `simav_fit/`, CLI `fit`, pestaña GUI SIMAV-Fit, pruebas `A1–A10`)
- **Instaladores compilados:**
  - Vigentes: `dist/SIMAV_AXISIMETRICO_CPU_Installer_v1.5.0.exe` y `dist/SIMAV_AXISIMETRICO_GPU_Installer_v1.5.0.exe` (15.19 MB, compilados desde `git archive v1.5.0-simav-fit`, `git_dirty: false`, 113 archivos con SHA-256).
  - Archivados: `dist/archive/pre-v1.4.0/` y `dist/archive/v1.4.0/`.
- **Reportes y bitácora previos (NO sobrescribir ninguno):**
  - A01: `docs/SIMAV3D_AUDIT_REPORT_2026-12-04.md` / `docs/es/Informe_Auditoria_2026-12-04.md`
  - A02: `docs/es/Reauditoria_SIMAV_AXISIMETRICO_2026-12-04.md`
  - A03: `docs/es/Auditoria_A03_Fase_D_LXCat_v1_y_Hoja_Ruta_E_2026-12-06.md` y `docs/ANTIGRAVITY_TASKS_A03_FASE_E.md`
  - Cierre de Antigravity para A03: `docs/es/Cierre_A03.md` y `docs/AUDIT_PROGRESS.md`
- **Entorno Python probado:** `C:\Users\unam1\simav3d_env\Scripts\python.exe` (Python 3.14.6, NumPy 2.5.1, SciPy 1.18.0, Numba 0.68.1, TensorFlow 2.22.0).

---

## Reglas estrictas de seguridad e integridad

1. **NO sobrescribir** ningún reporte de auditoría previo (`A01`, `A02`, `A03`) ni mover/reescribir etiquetas de Git ni el historial de `master`.
2. **NO modificar** los valores numéricos de las 4 tablas integradas de gas (`SF6`, `N2`, `CO2`, `Ar` en `shared/swarm_presets.py`, hallazgo M9).
3. **NO tocar** la carpeta `electrodeless explanation/`.
4. **NO borrar definitivamente** archivos del usuario: cualquier archivo histórico, duplicado o suelto que se reorganice debe **moverse** de manera ordenada y documentada (nunca `rm -rf`).
5. **NO romper rutas importables ni empaquetado:** antes y después de organizar carpetas, verifica que `python -m pytest -q` (o la suite completa) y `packaging/build_installers.py` sigan funcionando sin fallos de rutas ni imports.
6. **Cero cifras inventadas:** todo número en tu auditoría, tutoriales, apéndice y presentación debe provenir directamente de corridas propias ejecutadas por ti o de archivos verificados del repositorio (citando el archivo/evidencia exacta).

---

## Tarea 1 — Auditoría integral final de la versión `v1.5.0-simav-fit` (A04)

Realiza una revisión independiente, crítica y reproducible de todo el código en `v1.5.0-simav-fit` (`d93bd18`), cubriendo:

1. **Verificación del Bloque F (`F0–F6`):**
   - Comprueba la higiene del repositorio, `.gitattributes`, la fuente única de versión (`shared.__version__ == "1.5.0"` en `pyproject.toml`, manifiesto, CLI `--version` e instaladores).
   - Extrae e inspecciona el contenido real (`installer_build_meta.json`, `.simav_installed`, SHA-256 por archivo, presencia de `simav_fit/` y `shared/lxcat_readers/`) de `dist/SIMAV_AXISIMETRICO_{CPU,GPU}_Installer_v1.5.0.exe` (usando `verification_results/audit_A03/carchive.py` o instalación silenciosa `--silent --no-pip` en un directorio temporal). Verifica que `git_dirty == false` y que el payload coincida con `v1.5.0-simav-fit`.
   - Comprueba `F2` (casos de formato LXCat, rangos de cordura, `unverified` por defecto), `F3` (`--gas-table`, `--coefficients-from-table`, manifiesto veraz con `gas_table_used` y `content_sha256`, consistencia en `validate()`), `F4` (aviso `fixed_coefficients` > 10 % y OOB > 1 % en Numba y TF-XLA), `F5` (`net_ionization_m1` obligatorio) y `F6` (`Dockerfile.gpu` + `requirements-gpu-docker.lock`).
2. **Verificación del Bloque E1.1 (LXCat v2):**
   - Audita `shared/lxcat_convert.py`, los 6 lectores de `shared/lxcat_readers/`, el esquema gas-pack v2 (`shared/lxcat.py`, `shared/swarm_presets.py`, malla unión, PCHIP log-log, rangos estrictos por columna, reglas de mezclas/ley de Blanc), los controles de GUI (`_autoload_gas_tables`, insignia de procedencia y bloqueo de Run en `gui/app.py`) y `docs/es/Criterios_Tablas_de_Gas.md`.
   - Busca casos borde donde un lector, una conversión `PT↔SST`/`bulk↔flux` o una mezcla pueda fallar silenciosamente o inducir sesgos físicos.
3. **Verificación integral del Bloque E2 (`simav_fit/` + CLI `fit` + GUI SIMAV-Fit):**
   - Revisa críticamente los 10 módulos de `simav_fit/` (`io.py`, `preprocess.py`, `model.py`, `objective.py`, `optimize.py`, `multifidelity.py`, `stages.py`, `uncertainty.py`, `report.py`, `export.py`), el subcomando `simav_axisimetrico.py fit` y la pestaña **SIMAV-Fit** de `gui/app.py`.
   - Ejecuta tus propias corridas de verificación (además de correr `pytest` y `simav_axisimetrico.py verify`) para validar los 10 criterios `A1–A10`, prestando especial atención a:
     - exactitud y estabilidad de la corrección de defecto en dos fidelidades y la verificación de malla duplicada (`A1`, `A2`);
     - calibración de cobertura de incertidumbres 1σ con ruido blanco y correlacionado AR(1) (`A3`) y propagación de calibraciones (`A6`);
     - robustez con artefactos de disparo/Durbin–Watson (`A4`), trazas múltiples con distinta ganancia (`A5`), etapa iónica (`A7`), reproducibilidad bit a bit (`A8`), paralelismo (`A9`) y coherencia de definiciones físicas (`A10`);
     - posibles debilidades ante datos experimentales reales del ICF-UNAM (por ejemplo: desfase `t0` grande, deriva de línea base, saturación de osciloscopio, selección automática de malla en regímenes con $\alpha < \eta$, o manejo de trazas sin pretrigger).
4. **Entregables de la Tarea 1:**
   - **Reporte final de auditoría:** `docs/es/Auditoria_A04_Final_v1.5.0_SIMAV_AXISIMETRICO.md` (veredicto global por bloque, tabla cuantitativa verificada con números propios, hallazgos residuales clasificados por severidad y estado de madurez para uso científico en producción).
   - **Archivo de tareas / mejoras para Antigravity:** `docs/ANTIGRAVITY_TASKS_A04_MEJORAS.md` con una lista priorizada, concreta y verificable (criterio de aceptación + prueba sugerida por punto) de todas las mejoras, correcciones o refinamientos que convenga delegar a Antigravity (y si no hay bloqueantes críticos, distinguir claramente entre *correcciones necesarias* y *mejoras opcionales para Fase E3*).
   - Evidencia numérica propia guardada en `verification_results/audit_A04/`.

---

## Tarea 2 — Organización lógica y estructurada de la carpeta del proyecto

Analiza toda la estructura de archivos y carpetas en la raíz del proyecto y reorganízala de forma limpia, lógica y no destructiva:

1. **Qué debe permanecer exactamente en la raíz** (para mantener compatibilidad con `pyproject.toml`, `pytest`, `Dockerfile.*`, `packaging/build_installers.py` y los instaladores):
   - Paquetes Python: `shared/`, `cpu_version/`, `gpu_version/`, `gui/`, `simav_fit/`, `packaging/`, `tests/`.
   - Puntos de entrada y configuración: `simav_axisimetrico.py`, `simav3d.py` (shim de compatibilidad), `pyproject.toml`, `requirements-*.txt`, `requirements-*.lock`, `environment-*.yml`, `Dockerfile.*`, `docker-compose.yml`, `.gitignore`, `.gitattributes`, `README.md`, `README_ES.md`.
   - Carpetas estándar del proyecto: `docs/`, `verification_results/`, `dist/`, `ajuste_datos_experimentales/`, `explicacion/` (nueva, Tarea 3) y `electrodeless explanation/` (**NO tocar**).
2. **Qué debe ordenarse fuera de la raíz (sin borrar nada):**
   - Archivos sueltos históricos/duplicados hoy en la raíz: `README-1.md`, `ANTIGRAVITY_TASKS_REAUDITORIA.md`, `RESUME_HERE_2026-12-04_REAUDITORIA.md`, `Reauditoria_SIMAV_AXISIMETRICO_2026-12-04.md`, `Presentacion_SIMAV_AXISIMETRICO_ICF_UNAM_5_DIc_2026.pptx`, `Archivo_Markdown_y_Prompts_SIMAV_hasta_2026-12-06.zip`, `SIMAV_AXISIMETRICO_Respaldo_Sesion_2026-12-06.zip`, `Claude outputs/`, `deurquijo2007.pdf` (ubicar en `docs/referencias/` o `archivo_historico/referencias/`), y la carpeta vacía `Explicacion del código/` (consolidar en la nueva carpeta `explicacion/`).
   - Propón y aplica una estructura clara (por ejemplo: `archivo_historico/auditorias_sueltas/`, `archivo_historico/respaldos_zip/`, `archivo_historico/claude_outputs/`, `docs/referencias/`), evitando mover nada que rompa pruebas o scripts.
   - Si mueves `logs/` o archivos temporales de compilación, asegúrate de que `.gitignore` siga cubriéndolos limpiamente.
3. **Verificación post-organización:**
   - Crea un mapa legible de la estructura del repositorio (`ESTRUCTURA_DEL_PROYECTO.md` en la raíz o en `docs/es/`, referenciado desde `README_ES.md`).
   - Corre la suite de pruebas (`pytest` rápido + verificación de imports y `packaging/build_installers.py` check) para confirmar que la organización no rompió nada.

---

## Tarea 3 — Creación de la carpeta `explicacion/` (Tutoriales, Apéndice y Presentación)

Crea la carpeta **`explicacion/`** en la raíz del proyecto (usando ese nombre limpio sin acentos ni espacios; retira la carpeta vacía `Explicacion del código/` si ya no contiene nada) con material didáctico, riguroso y autocontenido en **español**, pensado tanto para estudiantes de posgrado / nuevos integrantes del grupo del ICF-UNAM como para revisión por pares:

### 3.1 `explicacion/01_Principios_Fisicos_Descargas_Townsend.md`
Tutorial completo y pedagógico (con ecuaciones en LaTeX, diagramas ASCII/Mermaid o figuras generadas en `explicacion/figuras/`) que explique:
1. El experimento de Townsend pulsado con resolución temporal (TRT) del ICF-UNAM (geometría de placas paralelas, vacío/llenado de gas, alto voltaje, láser Nd:YAG 355 nm, circuito RC de medición).
2. Regímenes de transporte de enjambres (*swarm*): campo eléctrico reducido $E/N$ [Td], velocidad de deriva electrónica e iónica ($v_e, v_p, v_\nu, v_{ns}$), coeficientes espaciales de ionización ($\alpha$), captura ($\eta$), desprendimiento ($\delta$) y estabilización ($\sigma$), y campo crítico $(E/N)_{\text{crit}}$ en gases electronegativos como SF₆.
3. Difusión anisótropa ($D_L \neq D_T$) y por qué en un pulso láser puntual/cilíndrico importa tanto la difusión longitudinal (ensanchamiento de la caída en $t \approx T_e$) como la transversal (pérdida radial / radio del electrodo colector $R_{\text{elec}}$).
4. Emisión fotoeléctrica en el cátodo y **retrodifusión catódica**: física microscópica, energía inicial de fotoelectrones $\varepsilon_0$, aproximación de Thomson–Loeb ($P_{\text{esc}}$) frente a la condición cinética de Robin ($-\frac{1}{4} v_{\text{th}}(1-R_c)n_e$), y cómo contrastarla experimentalmente.
5. Excitación axial en cátodo frente a excitación volumétrica transversal ($z_0$, fotodesprendimiento / REMPI orden $m$) y modo híbrido.
6. Corriente externa inducida: derivación física del teorema de Sato / Shockley–Ramo en placas paralelas y efecto del filtro RC ($R_{\text{load}}, C_{\text{ch}} + C_{\text{stray}}$).
7. Distorsión por carga espacial ($\Delta E / E_0$), transición del régimen de Townsend lineal al régimen no lineal acoplado a Poisson, y cuándo dejan de ser válidos los coeficientes fijos.
8. Diferencia física entre parámetros de transporte **bulk vs. flux** ($W$ vs. $w$) y coeficientes de Townsend **pulsado (PT) vs. estacionario (SST)** ($\alpha_{\text{PT}}$ vs. $\alpha_{\text{SST}}$), incluyendo sus fórmulas de conversión exacta.

### 3.2 `explicacion/02_Matematicas_y_Algoritmo_SIMAV_Axisimetrico_v1.5.md`
Explicación matemática y algorítmica detallada de la versión final `1.5.0`, fiel al código real línea por concepto:
1. **Sistema de ecuaciones diferenciales parciales 2D axisimétricas $(r, z, t)$** para las 4 especies ($n_e, n_\nu, n_{ns}, n_p$), incluyendo ambas formulaciones de reacción (`flux_coupled_2007` de de Urquijo et al. 2007 y `standard_drift`), el tensor de difusión anisótropo rotado a lo largo del campo eléctrico local $\hat{\mathbf{e}} = \mathbf{E}/|\mathbf{E}|$ ($D_{zz}, D_{rr}, D_{rz}$) y todas las condiciones de frontera (cátodo, ánodo absorbente o flujo cero para iones positivos, eje $r=0$ y pared $r=R_{\max}$).
2. **Reducción exacta 3D→2D:** geometría axial y promedio azimutal exacto de cuerda $S_{rz}(r,z)$ para láser transversal (con cuadratura de Gauss–Legendre y aviso de simetría azimutal si $\Delta E/E_0 > 2\%$ con carga espacial).
3. **Discretización espacial y temporal:** malla cilíndrica estirada en $r$ (núcleo fino $1.2D$ + estiramiento geométrico suave) y opcionalmente en $z$ alrededor de $z_0$; volúmenes finitos conservativos con flujos Scharfetter–Gummel y MUSCL (Koren / Van Leer); integración SSPRK2/SSPRK3 con paso adaptativo CFL + difusión + $D_{rz}$ + reacción + Robin; *multirate* iónico y conmutación automática a fase iónica cuando $\delta = 0$.
4. **Solucionador de Poisson 2D cilíndrico y acoplamiento con tablas de gas:** formulación discreta de segundo orden, acoplamiento por etapa RK (`poisson_update_interval = 1` obligatorio con tablas dependientes de campo), arquitectura de doble motor (Numba CPU y TensorFlow XLA CPU/GPU) y telemetría de campo fuera de rango.
5. **Subsistema LXCat v2:** arquitectura de lectores por formato, esquema gas-pack v2, malla unión, interpolación PCHIP monótona en escala log-log, matriz de consistencia y `shared/lxcat_convert.py`.
6. **Algoritmo inverso SIMAV-Fit (`simav_fit/`):** parametrización transformada, proyección variable lineal $(A_k, b_k)$, búsqueda 1D de $t_0$ (Brent), corrección de defecto amortiguada en dos fidelidades, Jacobiano paralelo (`ProcessPoolExecutor` con `NUMBA_NUM_THREADS` acotado), covarianza *sandwich* AR(1) para ruido correlacionado, propagación de calibraciones ($\tau_{\text{RC}}, d, p, T$), diagnóstico de Durbin–Watson y verificación final de malla duplicada.
7. **Apéndice A — Pruebas de autoconsistencia, convergencia y precisión realizadas** (puede integrarse al final de `02_...md` y/o complementarse con `explicacion/03_Apendice_Pruebas_Autoconsistencia_y_Precision.md`):
   - Tabla y análisis de los **9 benchmarks contra literatura** (de Urquijo 2007 Figs. 1–9, Raether, Brambring, difusión radial 2D, conservación de carga Shockley–Ramo y orden MMS de Poisson 2D en malla uniforme y estirada en $z_0$).
   - **Paridad entre motores** (Numba CPU vs. TensorFlow XLA CPU/GPU) con y sin carga espacial y con ambas condiciones del ánodo.
   - **Pruebas de carga espacial fuerte** ($N_0$ hasta $10^{10}$, convergencia en $\Delta t$ entre CFL 0.4 y 0.1, validez de `fixed_coefficients` vs. `field_dependent_table`).
   - **Pruebas de LXCat v2** (exactitud a $10^{-12}$ de los 6 lectores, monotonía PCHIP log-log, exactitud a $10^{-12}$ de conversiones PT↔SST y bulk↔flux).
   - **Pruebas cuantitativas `A1–A10` de SIMAV-Fit** (recuperación `16×800`, detección de `malla insuficiente`, cobertura 1σ en 20 semillas con ruido blanco y correlacionado $\tau=2\text{ ns}$, máscara/Durbin–Watson, trazas múltiples, propagación $\tau_{\text{RC}}$, etapa iónica, reproducibilidad bit a bit, aceleración paralela y definiciones físicas).
   - **Trazabilidad y empaquetado:** pruebas de manifiesto, `content_sha256` y verificación de instaladores construidos desde `git archive`.

### 3.3 `explicacion/Presentacion_Metodo_Axisimetrico_SIMAV.pptx` (con fuente reproducible en `explicacion/presentacion_fuente/`)
Crea una presentación profesional de PowerPoint en español (14–18 diapositivas limpias, diseño académico ICF-UNAM, figuras reales del repositorio o generadas con Matplotlib/Node sin texto superpuesto, verificada visualmente convirtiendo las diapositivas a imágenes si dispones de LibreOffice/pdftoppm) que cubra:
1. Portada y motivación física: del experimento TRT en el ICF-UNAM al modelo 2D axisimétrico.
2. El **método axisimétrico $(r, z)$**: geometría, reducción exacta 3D→2D (axial y cuerda transversal), condiciones de frontera y circuito RC.
3. Sistema de EDP, tensor anisótropo de difusión y acoplamiento autoconsistente con Poisson 2D.
4. Discretización por volúmenes finitos (malla estirada, SG-MUSCL, SSPRK2/3, *multirate*).
5. **Seudocódigo claro y estructurado** del bucle principal de simulación directa (`SIMAV_AXISIMETRICO`) y del bucle de ajuste inverso en dos fidelidades (`SIMAV-Fit`).
6. Resumen visual de precisión y autoconsistencia (gráficas reales de `verification_results/` y tabla resumida de `9/9` literatura + `A1–A10` SIMAV-Fit).
7. Arquitectura de datos de gas (LXCat v2, PCHIP log-log, bulk/flux y criterios M9) y reproducibilidad (manifiestos, instaladores `v1.5.0`).
8. **Otros usos y fronteras de aplicación del código** (en especial con carga espacial):
   - transición avalancha → *streamer* incipiente y distorsión de campo;
   - gases eco-amigables sustitutos de SF₆ (p. ej. C₄F₇N/CO₂, C₅F₁₀O/N₂, aire seco/húmedo) y química de iones negativos (desprendimiento/estabilización);
   - diagnóstico experimental de retrodifusión catódica y efecto fotoeléctrico superficial;
   - cámaras de ionización, detectores gaseosos y descargas pulsadas de baja/media presión;
   - frontera de validez fluido vs. **Particle-in-Cell (PIC-MCC)**: dónde se complementan, dónde se traslapan y cuándo migrar a cinética de partículas.
9. Hoja de ruta futura (Fase E3: emulador GPU, inferencia bayesiana MCMC, cierre M9 con trazas reales del ICF-UNAM) y guía rápida de uso (GUI, CLI `run`/`verify`/`fit`).

---

## Formato de entrega final esperado de Claude

Al concluir, proporciona:
1. Un resumen ejecutivo claro de tu veredicto de la Auditoría A04 (`PASS` / `PASS con observaciones` / hallazgos).
2. La lista exacta de archivos creados o movidos (con verificación de que `pytest` sigue en verde).
3. Enlaces directos a:
   - `docs/es/Auditoria_A04_Final_v1.5.0_SIMAV_AXISIMETRICO.md`
   - `docs/ANTIGRAVITY_TASKS_A04_MEJORAS.md`
   - `explicacion/01_Principios_Fisicos_Descargas_Townsend.md`
   - `explicacion/02_Matematicas_y_Algoritmo_SIMAV_Axisimetrico_v1.5.md`
   - `explicacion/03_Apendice_Pruebas_Autoconsistencia_y_Precision.md` (si lo separas)
   - `explicacion/Presentacion_Metodo_Axisimetrico_SIMAV.pptx`
   - `ESTRUCTURA_DEL_PROYECTO.md`
