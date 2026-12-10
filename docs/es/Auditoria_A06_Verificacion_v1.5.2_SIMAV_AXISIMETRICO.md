# Auditoría A06 — Verificación independiente del Bloque H de SIMAV_AXISIMETRICO v1.5.2 y veredicto para M9

**Fecha:** 10 de diciembre de 2026.

**Estado auditado:**
- Etiqueta `v1.5.2-a05`: objeto `b0a18aa…`, commit `2c8caa5`.
- Rama `fase-h-a05` fusionada en `master` por avance directo.
- Instaladores `dist/SIMAV_AXISIMETRICO_{CPU,GPU}_Installer_v1.5.2.exe`.

**Referencias:**
- Tareas: `docs/ANTIGRAVITY_TASKS_A05_SEGUIMIENTO.md`.
- Cierre declarado por Antigravity: `docs/es/Cierre_A05.md`.
- Auditorías previas: A01–A05, que no se modificaron.

**Evidencia:** `verification_results/audit_A06/`, con los guiones `a06_*.py` y una salida CSV o TXT por cada cifra de este reporte.

**Entorno:**
- Linux en el contenedor de la nube, 2 núcleos físicos.
- Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, Numba 0.68.1, TensorFlow 2.22.0 (CPU).
- `NUMBA_THREADING_LAYER` sin definir.
- Clon completo del repositorio, con todas las etiquetas, a partir de un `git bundle` de la carpeta del usuario.
- Las dos corridas de pytest se hicieron **sin ningún otro proceso de cálculo en paralelo**.
- La máquina virtual del equipo del usuario no sirvió: tiene Python 3.10, y el proyecto exige Python ≥ 3.11.

---

## 1. Resumen ejecutivo

**Veredicto: `v1.5.2-a05` queda APROBADO PARA CONGELAR TABLAS DE GAS (M9) Y PARA USO EXPERIMENTAL EN EL ICF-UNAM**, con una condición operativa mientras se aplica una corrección menor (I1). En máquinas con pocos núcleos, ejecutar `fit` con el número de procesos por omisión o con `--workers 1`; no pedir más procesos que la mitad de los núcleos.

**Las tres salvaguardas que faltaban en A05 ya funcionan con el flujo por omisión, medido con los mismos casos y semillas:**
- **H1, deriva de línea base:**
  - con 2 % de deriva, `auto` escoge la línea base lineal en 20/20 semillas;
  - sin deriva, escoge la constante en 20/20;
  - el caso E2 pasa de z = 8.2 en α−η a **z = −1.88**.
- **H2, saturación:** en la traza promediada de 16 disparos, declarar el nivel del digitalizador enmascara 67 muestras y deja |z| ≤ 1.45. Sin nivel declarado, el aviso de recorte parcial aparece en la API, el JSON y la CLI (en la GUI está en el código, que revisé sin ejecutarla). No hubo **ningún falso positivo** en 80 trazas sin saturación.
- **H3, Durbin–Watson:** el umbral estadístico avisa con DW = 1.26 y DW = 1.09, y no da falsos positivos en esas mismas 80 trazas.

**Otras verificaciones:**
- `verify` da 9/9, con cifras idénticas a las de A05.
- Instaladores, versión, historial, tablas M9 y documentación: correctos.

**Hallazgo nuevo (I1), de rendimiento y no de exactitud.** SIMAV-Fit asigna 2 hilos de Numba a cada proceso trabajador, sin mirar cuántos núcleos hay. Con `--workers 2` en una máquina de 2 núcleos:
- 6 evaluaciones tardan **117.4 s frente a 0.21 s** con 1 hilo por trabajador;
- por eso `test_a04_g5b_cli_fit_parallel_workers_2` excede su límite de 180 s en Linux de 2 núcleos (falla en la corrida 1);
- no es una regresión: `v1.5.1` se comporta igual (227 s);
- con los valores por omisión no ocurre en la laptop del laboratorio (16 hilos).

Se propone una tarea corta en `docs/ANTIGRAVITY_TASKS_A06_SEGUIMIENTO.md`. **No bloquea M9.**

**Pytest en Linux, dos corridas consecutivas de la suite completa, sin carga concurrente:**
- **Corrida 1:** 82 pasan, 6 `xfail` y 1 falla (`test_a04_g5b`, por exceder 180 s), en 26 min 52 s.
- **Corrida 2:** **83 pasan, 6 `xfail` y 0 fallan**, en 22 min 35 s; la misma prueba tardó 54.7 s.

La diferencia entre corridas viene de I1: la duración de esa prueba con 2 trabajadores varía entre 55 y 473 s según cómo compitan los hilos.

---

## 2. Tabla de verificación: lo que reportó Antigravity frente a lo que midió A06

| Tarea | Reportado en `Cierre_A05.md` | Medido por A06 | Evidencia | Veredicto |
|---|---|---|---|---|
| Reglas transversales | Etiquetas intactas, M9 sin cambios, sin tolerancias aflojadas fuera de H4 | Las 9 etiquetas previas apuntan a los mismos objetos que en A05; 7 commits `A05 H0`…`H6`, sin merges, avance directo (`fase-h-a05` = `master` = `2c8caa5`). Versión `1.5.2` en `pyproject.toml`, `shared.__init__`, `--version` y `build_run_manifest`. SF₆, N₂, CO₂ y Ar: 12 campos numéricos idénticos byte a byte. `electrodeless explanation/` sin cambios; 0 archivos borrados ni renombrados. Pruebas: 80 → 84 funciones, ninguna eliminada. Las únicas líneas de prueba quitadas son las de H4 (cota de tiempo de A1; medición única y cotas de A9). La evidencia de A05 se conserva; los CSV solo cambiaron el fin de línea (CRLF → LF) | `reglas_transversales.csv` | **PASS** |
| H0 | Commit de entregables A05 | Commit `7c5d5bd`; `git status --porcelain` vacío en la carpeta del usuario y en el clon | historial | **PASS** |
| H1 | E2 con `linear` y \|z\| ≤ 2; 20/20 y 20/20; cobertura G3 en rango | `auto` por omisión en `run_multifidelity_fit`, `preprocess_trace`, CLI (`--baseline auto`) y GUI; `constant` y `linear` siguen disponibles. Selección con F/BIC sobre el χ² del ajuste completo, corregida por autocorrelación (`F_eff` < `ln N_eff` → constante); **no** usa la cola posterior al tránsito. `baseline_selection` aparece en el JSON. E2 2 %, semilla 3: `linear` (ΔBIC = +87.1); α−η z = −1.88, $D_L$ z = −0.16. E2 5 %: `linear` (ΔBIC = +489). Barrido 2 %, semillas 1000–1019: **20/20 `linear`** (ΔBIC entre 19.0 y 126.6); \|z\| ≤ 2 en 18/20 (α−η) y 20/20 ($D_L$). Sin deriva, semillas 2000–2019: **20/20 `constant`**. Cobertura G3 con `auto` (40 semillas; $v_e$/α−η/$D_L$): 70.0/60.0/75.0 % (blanco 1 %), 77.5/65.0/70.0 % (blanco 3 %), 75.0/72.5/65.0 % (AR(1)); todas en [55 %, 80 %] e idénticas a `Cierre_A05.md` | `simavfit_h1_h3.csv`, `pytest_full_corrida2_v1.5.2.txt` | **PASS** |
| H2 | 67 muestras enmascaradas, \|z\| ≤ 2; aviso; 0/20 y 0/20 falsos positivos | `--saturation-level` (con unidades) y `--saturation-margin 0.02` en la CLI, la GUI y `preprocess_trace`; nota en `README_ES.md`. Promedio de 16 con nivel declarado: 67 muestras enmascaradas; z = 0.50 ($v_e$), −1.45 (α−η), 0.28 ($D_L$). Por CLI, con el nivel en µA o en mA: resultados idénticos y mismas 67 muestras. Sin nivel: `possible_partial_saturation=True` en la API (aviso `UserWarning`), el JSON y la CLI (`[WARNING] … posible recorte parcial`); en la GUI, `st.warning` (revisión de código). Recorte exacto: \|z\| ≤ 1.86 (90 %) y ≤ 1.31 (75 %). **0/20 falsos positivos** con ruido blanco y 0/20 con AR(1) τ = 2 ns (semillas 500–519); 0/40 más en los barridos de H1. Rangos negativos separados por espacio en Python 3.13 (`--pretrigger -50:-2ns`, `--t0-bounds -30:30ns`, `--mask -45:-40ns`): código 0 | `simavfit_h1_h3.csv`, `cli_h2_h6.txt` | **PASS** |
| H3 | 0/20 y 0/20 falsos positivos; aviso en E2 5 % y E3 | `dw_eff < 1.0` reemplazado por $\max(0.5,\,2 - k\cdot 2/\sqrt{N_{\text{eff}}})$, con $k = 3$ configurable (`dw_k`). Se conserva el preblanqueo con ρ del pretrigger; `dw_threshold` aparece en el JSON. Falsos positivos: **0/20** con AR(1) y **0/20** con ruido blanco (semillas 500–519); 0/40 en los barridos de H1. Aviso en E2 5 % constante (DW = 1.261 < 1.793) y en el promedio de 16 (DW = 1.093 < 1.791). E2 2 % constante: DW = 1.805, apenas sobre 1.793; sin aviso (ver I2; con `auto` ese caso ya no ocurre) | `simavfit_h1_h3.csv` | **PASS** |
| H4 | Marcador `benchmark`; A1 sin cota de tiempo; A9 con medianas y cota ×1.15; G1 `slow`; 2 corridas en verde en Linux (WSL2, 4 núcleos) | El código coincide con lo descrito (el marcador `benchmark` está registrado, pero ninguna prueba lo usa). A1 imprime el tiempo sin afirmarlo y conserva `fine_evals ≤ 4` y las cotas de precisión. A9: 3+3 corridas y medianas. Corrida 2: serial [1.455, 1.567, 1.661] s, paralelo [0.779, 0.707, 0.813] s, **2.01× ≤ 2.30×** (2 núcleos físicos, 5 trabajadores, 1 hilo). A1: 37.6 s y 4 evaluaciones finas. **Linux de 2 núcleos, corrida 1:** 82 pasan, 6 `xfail`, **1 falla** (`test_a04_g5b_cli_fit_parallel_workers_2`, por exceder 180 s; ver I1); 26 min 52 s. **Corrida 2 (consecutiva): 83 pasan, 6 `xfail`, 0 fallan**, en 22 min 35 s; `test_a04_g5b` tardó 54.7 s. Las pruebas `slow` (G1, A1 y A3) pasan en ambas corridas. | `pytest_full_corrida1_v1.5.2.txt`, `pytest_full_corrida2_v1.5.2.txt`, `g5b_*.txt` | **PARCIAL** (I1) |
| H5 | Manuales, README, `AUDIT_PROGRESS` y nota de `sum` | Manuales EN y ES: versión 1.5.2, tabla de $D_{ef}/D$ idéntica a `audit_A05/g1_difusion_numerica.csv` (redondeada a 4 decimales), sección SIMAV-Fit, 0 `??` en el texto del PDF. README EN y ES: aborto de la CLI frente a `abort_on_insufficient_mesh=False` en la GUI, e instaladores `_v1.5.2`. `AUDIT_PROGRESS`: los archivos sueltos de la raíz figuran como ya movidos. Reporte: con `sum` fija hay 1 nota y aparece en α/N; con `sum` libre, 0 notas | revisión; `simavfit_h1_h3.csv` | **PASS** |
| H6 | Instaladores `_v1.5.2`; `verify` 9/9 | CPU y GPU: `version 1.5.2`, `git_dirty=false`, `git_describe v1.5.2-a05`, **`git_hash 2c8caa5…` = commit**. Payload idéntico a `git archive` (126 archivos, 0 SHA-256 incorrectos). `_v1.5.1.exe` en `dist/archive/v1.5.1/` con los mismos SHA-256 que midió A05. `verify`: **9/9 PASS**, con cifras idénticas a A05 (Fig. 3 $D_L$ = 5×10⁴: 0.080 %; Fig. 5: 0.489 %; Figs. 8 y 9(b): 1.22 y 1.21 %; orden de Poisson ≥ 1.81) | `instaladores_v1.5.2.txt`, `verify_v1.5.2/` | **PASS** |

---

## 3. Convergencia de las auditorías (A01 → A06)

| Auditoría | Versión auditada | Hallazgos nuevos | Tipo dominante | Cierre |
|---|---|---|---|---|
| A01 (4 dic) | base | P1–P8 y M9 | Física y numérica (incluida la falla crítica C1 de TF-XLA) | `v1.1-audit-fixes` |
| A02 (4–5 dic) | `v1.2` | R1–R8 | Física y condiciones de frontera | `v1.3-reaudit-fixes` |
| A03 (6 dic) | `v1.3.1` | F0–F6; diseño de E1.1 y E2 | Procedencia, empaquetado, tablas | `v1.4.0` → `v1.5.0` |
| A04 (7 dic) | `v1.5.0` | M1–M12, L2–L7 | Precisión de $D_L$, robustez de SIMAV-Fit, LXCat v2 | `v1.5.1-a04` (15 de 19 cerrados en A05) |
| A05 (7 dic) | `v1.5.1` | H1–H5 | Salvaguardas por omisión de SIMAV-Fit | `v1.5.2-a05` |
| **A06 (10 dic)** | **`v1.5.2`** | **I1 (rendimiento) e I2 (informativo)** | **Configuración de hilos y una nota estadística** | **Este reporte** |

**Estado de los hallazgos de A05 en A06:**
- H1, H2, H3, H5 y H6: cerrados.
- H4: parcial, solo por I1.
- Los pendientes de A04 que A05 dejó como parciales (M2, M3 y M12) quedan cerrados por H1, H2 y H4.
- M10 quedó documentado en H5.

**Lectura de la tendencia:**
- Cada auditoría encontró problemas de menor gravedad que la anterior.
- A06 no encuentra errores de física, de tablas, de procedencia ni de exactitud en SIMAV-Fit.
- El único hallazgo con efecto práctico es de **rendimiento** en una configuración de hilos poco común.

El ciclo de correcciones del código queda, en lo esencial, cerrado.

---

## 4. Hallazgos residuales

| ID | Severidad | Hallazgo | Evidencia | ¿Bloquea M9? |
|---|---|---|---|---|
| I1 | Media (rendimiento) | `numba_threads_per_worker=2` es fijo en `run_multifidelity_fit`, `ParallelJacobianEvaluator` y la CLI. Si trabajadores × 2 > núcleos, los hilos de OpenMP compiten y el ajuste se vuelve cientos de veces más lento: 6 evaluaciones tardan 117.4 s con 2×2 hilos en 2 núcleos y 0.21 s con 2×1. La CLI con `--workers 2` en 2 núcleos tarda 70–473 s frente a 2–4 s con `--workers 1`. `test_a04_g5b` falla por su límite de 180 s. Ocurre igual en `v1.5.1` (227 s). La regla por omisión de trabajadores, `min(p+1, núcleos//2)`, evita el caso salvo que el usuario pida más procesos o que el contenedor tenga cuota de CPU menor que los núcleos visibles | `g5b_cli_tiempos.txt`, `g5b_regresion.txt`, `g5b_trabajador_tiempos.txt` | **No**: los resultados son correctos y en la laptop del laboratorio los valores por omisión no lo provocan |
| I2 | Baja (informativo) | Con ruido correlacionado, el umbral DW corrige dos veces: preblanquea los residuos y además reduce $N_{\text{eff}}$ (umbral 1.18 con AR(1) τ = 2 ns frente a 1.79 con ruido blanco). En E2 5 % con línea base constante **explícita** y ruido AR(1), DW = 1.91 no avisa aunque α−η tiene z = 3.1. Con `auto` (por omisión) ese caso se corrige al elegir la línea lineal | `simavfit_h1_h3.csv` (caso informativo) | No |
| — | Informativo | Con ruido AR(1) sin deriva, `auto` eligió `linear` en 2/20 semillas, y con ruido blanco (500–519) en 1/20. Esas elecciones no sesgan: \|z\| ≤ 2 en 19/20 y 18/20 casos | `simavfit_h1_h3.csv` | No |
| — | Informativo | El marcador `benchmark` está registrado pero no se usa | `pyproject.toml` | No |

---

## 5. Siguiente paso

**El ciclo de auditoría del código queda cerrado para M9.** Lo que sigue es experimental y de datos:

1. **Fixtures reales (E3-1):** el grupo deposita sus exportaciones en `tests/fixtures/gas_data/` para convertir las 6 pruebas `xfail` en pruebas normales.
2. **Congelado M9:** de 3 a 5 trazas por gas (SF₆ y N₂ primero), en al menos dos presiones. En cada traza:
   - pretrigger ≥ 50 ns;
   - nivel de saturación del digitalizador declarado (`--saturation-level`);
   - $d$, $p$, $T$ y $\tau_{RC}$ con su incertidumbre.

   Aplicar `docs/es/Criterios_Tablas_de_Gas.md` y etiquetar `gaspack-<gas>-v1.0`.
3. **I1:** cuando convenga (puede ir como primer commit de `fase-e3`), siguiendo `docs/ANTIGRAVITY_TASKS_A06_SEGUIMIENTO.md`.
4. **Bloque E3** (emulador GPU, MCMC, ajuste multipresión y relajación dieléctrica): después de congelar al menos un gas.

---

## 6. Evidencia (`verification_results/audit_A06/`)

| Archivo | Contenido |
|---|---|
| `a06_prohibiciones.py`, `reglas_transversales.csv` | Versión, M9, pruebas, `electrodeless explanation/`, archivos borrados |
| `a06_instaladores.py`, `instaladores_v1.5.2.txt` | CArchive de los dos instaladores y SHA-256 de `dist/archive/v1.5.1/` |
| `pytest_full_corrida1_v1.5.2.txt`, `pytest_full_corrida2_v1.5.2.txt` | Dos corridas completas consecutivas en Linux, sin carga concurrente |
| `a06_simavfit_h1_h3.py`, `simavfit_h1_h3.csv` (y `_parte0`/`_parte1`, logs) | 90 ajustes de H1, H2, H3 y H5 con el flujo por omisión |
| `a06_cli_h2_h6.py`, `cli_h2_h6.txt` | CLI: nivel de saturación en µA y mA, aviso de recorte parcial, `auto`, rangos negativos |
| `a06_g5b_cli_tiempos.py`, `g5b_cli_tiempos.txt` | Tiempos de la CLI con 1 y 2 trabajadores |
| `a06_g5b_regresion.py`, `g5b_regresion.txt` | Comparación con `v1.5.1` y prueba de 2 trabajadores × 1 o 2 hilos |
| `a06_g5b_trabajador_tiempos.py`, `g5b_trabajador_tiempos.txt` | Evaluación en el proceso principal frente a un trabajador `spawn` aislado |
| `verify_v1.5.2/` | `verify` completo (9 casos) |

---

## 7. Acciones sugeridas

1. **Ahora:** hacer commit de este reporte y de `verification_results/audit_A06/`.
2. **Grupo experimental:** preparar las exportaciones de gas y las primeras trazas de SF₆ y N₂ con el nivel de saturación anotado.
3. **En ajustes reales:** usar los valores por omisión (`--baseline auto`, sin `--workers` o con `--workers 1` en máquinas de pocos núcleos) y declarar `--saturation-level`.
4. **Antigravity:** I1 (y la nota I2) como tarea corta de `v1.5.3` o al inicio de E3. La auditoría que siga solo necesita repetir `a06_g5b_regresion.py` y la suite en Linux.
