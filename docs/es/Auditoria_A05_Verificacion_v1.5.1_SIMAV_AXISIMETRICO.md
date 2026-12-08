# Auditoría A05 — Verificación independiente del Bloque G de SIMAV_AXISIMETRICO v1.5.1

**Fecha:** 7 de diciembre de 2026.

**Estado auditado:**
- Etiqueta `v1.5.1-a04`: objeto `b6327d8…`, commit `1fa3bfe`.
- Rama `fase-g-a04` fusionada en `master` por avance directo.
- Instaladores `dist/SIMAV_AXISIMETRICO_{CPU,GPU}_Installer_v1.5.1.exe`.

**Referencias:**
- Tareas: `docs/ANTIGRAVITY_TASKS_A04_MEJORAS.md`.
- Cierre declarado por Antigravity: `docs/es/Cierre_A04.md`.
- Auditorías previas: A01–A04, que no se modificaron.

**Evidencia:** `verification_results/audit_A05/`, con los guiones `a05_*.py` y una salida CSV o TXT por cada cifra de este reporte.

**Entorno de las corridas:**
- Linux en el contenedor de la nube, 2 núcleos físicos.
- Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, Numba 0.68.1, TensorFlow 2.22.0 (CPU).
- `NUMBA_THREADING_LAYER` sin definir.
- Clon completo del repositorio, con todas las etiquetas, a partir de un `git bundle` de la carpeta del usuario; árbol idéntico a `git archive v1.5.1-a04`.
- La máquina virtual del equipo del usuario no sirvió: tiene Python 3.10, sin TensorFlow ni pytest, y el proyecto exige Python ≥ 3.11.

---

## 1. Resumen ejecutivo

**Veredicto global: aprobado para uso experimental supervisado. Todavía no está aprobado para congelar tablas de gas (M9): quedan 3 pendientes bloqueantes acotados (H1–H3).**

**Lo que Antigravity resolvió.** Se verificó con mediciones propias:
- **Historial y prohibiciones:** se respetaron.
- **G1:** la convergencia de $D_L$ con la malla es monótona.
- **G2, componentes:**
  - la línea base lineal elimina el sesgo por deriva;
  - el recorte exacto del osciloscopio se enmascara;
  - la búsqueda amplia de t₀ recupera desfases de 20 ns.
- **G3:** la cobertura con 40 semillas está dentro de [55 %, 80 %].
- **G4:** las calibraciones se propagan bien (reajuste no lineal para $d$ y $\tau_{RC}$; $p$ y $T$ analíticas).
- **G5:** los avisos del solucionador llegan al reporte del ajuste.
- **G5b:** el Jacobiano en paralelo funciona en Linux. No hubo ningún `BrokenProcessPool` ni aborto por `fork` en 85 casos de pytest.
- **G6–G8:** las columnas nuevas de LXCat v2 entran en la física, con paridad entre Numba y TF-XLA.
- **G9:** los instaladores registran el commit correcto.

**Lo que sigue abierto.** Son problemas del flujo **por omisión** con trazas reales; las herramientas existen, pero no se activan solas:
1. **Deriva de línea base (H1):**
   - con `baseline_model="constant"` (el valor por omisión), una deriva de 2 % del pico con ruido de 1 % sesga α−η en +2.5 % (8.2σ);
   - el aviso de deriva nuevo salta solo en 1 de 20 semillas;
   - el modelo lineal sí corrige el sesgo, pero hay que pedirlo.
2. **Saturación en trazas promediadas (H2):** si cada disparo se recorta al 90 % y se promedian 16:
   - el detector marca 19 de 100 muestras afectadas;
   - α−η queda −3.5 % (5.5σ) y $D_L$ +16 % (3.1σ);
   - la CLI y la GUI no permiten declarar el nivel de saturación del digitalizador, aunque la función interna lo acepta.
3. **Umbral de Durbin–Watson (H3):** el aviso exige DW < 1.0. No se activó con E2 constante (DW = 1.81 y 1.26) ni con E3 promediado (DW = 1.07), aunque el sesgo llegó a 5–12σ.

**Pytest en Linux (G10):**
- Suite completa: 77 pasan, 6 `xfail` esperados y 2 fallan, en 2 h 36 min.
- Las 2 fallas no son defectos de física. Repetidas en aislamiento, ambas pasan:
  - **A1** falló por su cota de tiempo de pared de 180 s: tomó 1 361.6 s porque A05 corría otras mediciones en paralelo; aislada tarda 47 s.
  - **A9** midió una aceleración de 2.05× con 2 núcleos físicos y la prueba exige ≤ 2 sin tolerancia; aislada dio 1.90×, 1.95× y 1.60×.

  Son pruebas sensibles a la carga de la máquina (H4).

---

## 2. Tabla de verificación: lo que reportó Antigravity frente a lo que midió A05

| Tarea | Reportado en `Cierre_A04.md` | Medido por A05 | Evidencia | Veredicto |
|---|---|---|---|---|
| Reglas transversales | Etiquetas intactas; tablas M9 sin cambios; ninguna tolerancia aflojada | Etiquetas previas intactas (`v1.5.0-simav-fit` sigue en `b6ec478`, commit `d93bd18`). 12 commits `A04 G0`…`G10` + `G5b`, sin merges, avance directo; `fase-g-a04` = `master` = `1fa3bfe`. Versión `1.5.1` en `pyproject.toml`, `shared.__init__`, `--version` y `build_run_manifest`. SF6, N2, CO2 y Ar: 12 campos numéricos idénticos byte a byte. `electrodeless explanation/` sin cambios. 0 archivos borrados (solo `deurquijo2007.pdf` renombrado, R100). Pruebas: 68 → 80 funciones. Solo cambió de nombre la prueba A3 (20 → 40 semillas, más exigente). En `test_audit_p8` se cambió el valor de prueba `muscl_koren` → `sg_muscl` por el cambio de esquema por omisión; la tolerancia es la misma | `reglas_transversales.csv` | **PASS** |
| G0 | `git status` vacío | Commit `69d84f8`; `git status --porcelain` vacío en la carpeta del usuario | historial | **PASS** |
| G1 | $\|D_{ef}/D-1\| \le 1\,\%$ y monótona; sesgo de $D_L \le 2\,\%$; `verify` 9/9 | Esquema por omisión `muscl_koren`; `sg_muscl` sigue disponible. $D_{ef}/D$ = 1.3613, 1.0608, **1.00826, 1.00200, 1.00083** (nz 200…3200): estrictamente decreciente y ≤ 1 % desde nz = 800. `sg_muscl` reproduce A04: 1.00826 → **1.1971** → 1.0513. Ajuste directo de $D_L$, con la verdad en 1×3200, ruido de 1 % y el flujo por omisión: −36.6 % (1×200), −5.2 % (1×400), **−2.0 % (1×800, z = −1.29)** y **−1.5 % (1×1600, z = −0.94)**. Converge de forma monótona (A04 con `sg_muscl`: −30.4 %, +0.05 %, +3.0 %, −20.4 %). En 1×800 el sesgo queda 0.02 puntos sobre el criterio de 2 %, dentro de la incertidumbre estadística (|z| < 2); la prueba de Antigravity, sin ruido, da 0.63 %. La verificación de malla del código (800 → 1600) no se repitió por tiempo. `verify`: **9/9 PASS** (Fig. 1 RMS 0.25/0.88/0.15 %; Fig. 3 $D_L$ = 5×10⁴: 0.080 %; Fig. 5: 0.489 %; Figs. 8 y 9(b) frente al oráculo 1D: 1.22 y 1.21 %; conservación de carga 5.3×10⁻⁵; orden de Poisson ≥ 1.81 en las 6 componentes). `shared/verification.py` no cambió entre las dos etiquetas, así que las tolerancias son las mismas | `g1_difusion_numerica.csv`, `g1_ajuste_DL_malla.csv`, `verify_v1.5.1/` | **PASS** |
| G1, manuales | Manuales EN y ES actualizados | El cambio y las cifras de A04 aparecen en una viñeta de cada manual (`.tex` y `.pdf`), sin tabla. Los manuales no mencionan SIMAV-Fit ni la versión 1.5.1 | revisión de los `.tex` y del texto del PDF | **PARCIAL** (H5) |
| G2, E2 | Lineal ≤ 2σ; aviso de deriva | Lineal: α−η −0.83 % (z = −1.88), $D_L$ −0.34 % (z = −0.15) con 2 % y con 5 %. Constante, 2 %: α−η **+2.5 % (z = 8.2)**, $D_L$ +4.2 %, **sin aviso**. Aviso de deriva con ruido 1 %: 1/20 (2 %), 14/20 (5 %), 20/20 (10 % y 20 %); 0/20 falsos positivos. La prueba de Antigravity usa 5 % con ruido 0.2 % | `simavfit_g2_g4.csv` | **PARCIAL** (H1) |
| G2, E3 | 65 muestras enmascaradas; ≤ 2σ | Recorte exacto al 90 %: 65 de 66 muestras detectadas; $D_L$ −4.9 % (z = −1.86). Al 75 %: 147 de 148; z ≤ 1.31. Promedio de 16 disparos recortados al 90 %: **19 de 100** detectadas; α−η −3.5 % (z = −5.5), $D_L$ +16 % (z = 3.1) | ídem | **PARCIAL** (H2) |
| G2, E1 | ≤ 2σ con ±30 ns; aviso con ±5 ns | t₀ = 20 ns con ±30 ns: t₀ ajustado 19.92 ns, $v_e$ z = −1.28. Con ±5 ns: `t0_at_bound_warning=True`, t₀ = 5.0 ns, aviso DW (DW = 0.11). t₀ = 8 ns con ±5 ns: bandera y aviso. t₀ = 3 ns: sin bandera, z ≤ 0.9 | ídem | **PASS** |
| G2, E0b | DW ≤ 20 % de falsos positivos | Ajuste completo con el flujo por omisión, 20 semillas: 0/20 avisos con AR(1) τ = 2 ns y 0/20 con ruido blanco | ídem | **PASS** (ver H3) |
| G3 | 72.5/60/75, 77.5/65/70, 75/75/65 % | Idéntico: 72.5/60.0/75.0 %, 77.5/65.0/70.0 %, 75.0/75.0/65.0 % ($v_e$/α−η/$D_L$; blanco 1 %, blanco 3 %, AR(1)). La prueba usa 40 semillas, malla de 4 GS/s y el flujo por omisión, sin `sigma_override_a` | `pytest_A3_G3_cobertura.txt` | **PASS** |
| G4 | $d$: reajuste no lineal dentro de ±25 %; $p$ y $T$ analíticas | $d$ +1 %: método `nonlinear_refit`; $v_e$ +0.999 %, α−η −0.990 %, $D_L$ **+2.015 %** (A04 lineal: −28 %). El reajuste por separado da el mismo desplazamiento. La ley de escala con $\lambda = 1.01$ predice +1 %, −0.99 % y +2.01 %. $\tau_{RC}$ +0.2 ns: no lineal, $D_L$ −2.32 % (A04 lineal: −4.9 %). $p$ y $T$: 0 en los parámetros y exactamente ∓1 %/±1 % en $E/N$, α/N, η/N y $N D_L$. σ relativa total de $E/N$ = 1.732 % (= √3 × 1 %) | `simavfit_g2_g4.csv` | **PASS** |
| G5 | Aviso F4 sin duplicados en reporte, manifiesto, CLI y GUI | Ya no se usa `simplefilter("ignore")` en `simav_fit/`. `ForwardModel.evaluate` captura avisos con `catch_warnings(record=True)`. Se exponen en `report.py` (`solver_warnings`, `solver_flags`), la CLI y la GUI (`st.warning`). La prueba G5 pasa en Linux | código; `pytest_full_v1.5.1.txt` | **PASS** |
| G5b | `spawn`; 3.03× en Windows; CLI `--workers 2` | `mp_context=get_context("spawn")`. 0 abortos por `fork` y 0 `BrokenProcessPool` en la suite completa. Aislado: A9 pasa 3/3 (1.90×, 1.95×, 1.60×; 2 núcleos físicos, 5 trabajadores); CLI `fit --workers 2` termina con código 0. En la suite completa, A9 midió 2.05× > 2 núcleos y falló la cota | `pytest_aisladas_A1_A9_G5b.txt`, `pytest_full_v1.5.1.txt` | **PASS** funcional; prueba frágil (H4) |
| G6 | δ y σ cambian la corriente; $I_{ns} > 0$; paridad < 1e-10 | Copia de la tabla SF6 (la integrada no cambia), modo tabla con carga espacial, 6×96. δ/N = σ/N = 5×10⁻²¹ m² frente a 0: diferencia relativa de $I_{\text{Sato}}$ = 13.1 (en norma); $I_{ns}$ máx. 6.07 µA frente a 0. Paridad Numba/TF-XLA: 4.4×10⁻¹⁶ ($I_{\text{Sato}}$), 6.1×10⁻¹⁶ ($I_{ns}$). Tabla 2D η(E/N, p) con η×0.5 a 10 Torr y ×2 a 100 Torr: la carga total cambia 135.7 veces entre 10 y 100 Torr; paridad ≤ 5.5×10⁻¹⁶ en 10, 31.6 y 100 Torr | `lxcat_g6_g7_g8.csv` | **PASS** |
| G7 | L2 ≤ 1 %; L7 con 1 aviso y fracción > 0.99 | L2, un cero en 100 Td: error máximo 0.93 % entre 150 y 600 Td (A04: 15 %); el tramo de 100 a 150 Td es no negativo y monótono. El guion de A04 sin cambios da 0.85 % en modo `piecewise`. Con un cero interior en 250 Td, el error fuera de [200, 300] Td es 1.6 % (caso no pedido; informativo). L7, $v_e$ tabulada solo en 300–500 Td y corrida a 220 Td: **1 aviso** por corrida en Numba y en TF-XLA; `column_oob_fractions_max['ve_ms']` = 1.0 en ambos. A 361 Td: 0 avisos | `lxcat_g6_g7_g8.csv`; `repeticion_guiones_A04/` | **PASS** |
| G8 | L3, L4 y L5 según la especificación | L3: 0 avisos con x = 0.0026 (Fig. 1(b)), 0.10 y 0.19; avisos con x = 0.21, 0.50 y 0.95. L4 (flux + PT, `flux_coupled_2007`): `unverified` → aceptada con aviso; verificada sin justificación → `ValueError`; con `flux_pt_justification` → aceptada; flux + SST (control) → aceptada. L5 (SF₆/N₂ 10/90): verificada con fuente vacía → `ValueError`; `unverified` → aviso y 1 recomendación; fuente declarada → aceptada | `lxcat_g6_g7_g8.csv` | **PASS** |
| G9 | `git_hash` del commit; `_v1.5.0` archivados | CPU y GPU: `version 1.5.1`, `git_dirty=false`, `git_describe v1.5.1-a04`, **`git_hash 1fa3bfe…` = commit**. Payload idéntico a `git archive` (121 archivos, 0 SHA-256 incorrectos). `_v1.5.0.exe` en `dist/archive/v1.5.0/` con los mismos SHA-256 que registró A04. README EN y ES actualizados (`_v1.5.1`, `muscl_koren`, SIMAV-Fit, LXCat v2, mapa, `overwrite=True`, nota de Linux). GUI con JSON dañado y $D_T$ transversal: prueba G9 en verde | `instaladores_v1.5.1.txt` | **PASS** |
| G10 | 79 pasan, 6 `xfail`, 0 fallan (Windows) | Linux: **77 pasan, 6 `xfail`, 2 fallan** (A1 por tiempo de pared bajo carga; A9 por cota sin tolerancia), en 9 363 s. Ambas pasan en aislamiento | `pytest_full_v1.5.1.txt` | **PARCIAL** (H4) |

---

## 3. Convergencia de las correcciones (A01 → A05)

### 3.1 Trayectoria

| Auditoría | Hallazgos que generó | Cómo cerró | Estado en A05 |
|---|---|---|---|
| A01 (4 dic) | P1–P8 (incluida la falla crítica C1 de TF-XLA) y M9 | Fase A, `v1.1-audit-fixes` | Cerrados, salvo **M9**, que depende de datos del grupo y no del código |
| A02 (reauditoría, 4–5 dic) | R1–R8 | Fase D, `v1.3-reaudit-fixes` | Cerrados; sus pruebas siguen en verde |
| A03 (6 dic) | F0–F6; diseño de E1.1 (LXCat v2) y E2 (SIMAV-Fit) | `v1.4.0-a03`, `v1.4.1-lxcat-v2`, `v1.5.0-simav-fit` | Cerrados; F1 se reforzó en G9 |
| A04 (7 dic) | M1–M12 (SIMAV-Fit y esquema), L2–L7 (LXCat v2), procedencia | Bloque G, `v1.5.1-a04` | Detalle abajo |
| A05 (7 dic) | H1–H5 (residuales) | — | Este reporte |

El patrón es convergente:
- A01 y A02 encontraron errores de física y numéricos.
- A03 y A04 encontraron problemas de robustez, procedencia y precisión.
- A05 no encuentra errores en la física ni en las tablas. Solo encuentra que tres salvaguardas del ajuste quedan apagadas o son poco sensibles **con la configuración por omisión**.

### 3.2 Estado de cada hallazgo de A04

| Hallazgo A04 | Tema | Estado en A05 | Dato que lo respalda |
|---|---|---|---|
| M1 | $D_L$ no monótono con `sg_muscl` | **Cerrado** | $D_{ef}/D$ 1.00826 → 1.00200 → 1.00083; ajuste de $D_L$: −5.2 % → −2.0 % → −1.5 % (nz 400 → 1600) |
| M2 | Deriva de línea base | **Parcial** | Lineal: z ≤ 1.9. Por omisión: z = 8.2 y aviso 1/20 (H1) |
| M3 | Saturación | **Parcial** | Recorte exacto: z ≤ 1.9. Promedio de 16: z = 5.5 (H2) |
| M4 | Cotas de t₀ | **Cerrado** | ±30 ns recupera 19.92 ns; ±5 ns marca la bandera |
| M5 | Falsos positivos de DW | **Cerrado** | 0/20 con AR(1); umbral demasiado laxo (H3) |
| M6 | Calibraciones | **Cerrado** | $d$: $D_L$ +2.015 % (ley de escala: +2.01 %) |
| M7 | Avisos suprimidos | **Cerrado** | Prueba G5 y revisión de código |
| M8 | Cobertura | **Cerrado** | 40 semillas, 60–77.5 % |
| M9 (SIMAV-Fit) | $D_T = D_L$ en geometría transversal | **Cerrado** | `couple_dt_to_dl=False` por omisión con aviso |
| M10 | La GUI no aborta con "malla insuficiente" | **Abierto, baja** | No estaba en la lista de G9 de A04 (omisión del reporte A04); pasa a H5 |
| M11 | `fork` y OpenMP en Linux | **Cerrado** | 0 abortos en 85 casos; CLI `--workers 2` con código 0 |
| M12 | Aceleración de A9 por encima de los núcleos | **Parcial** | La referencia serial es justa, pero la cota sin tolerancia falla con 2.05× (H4) |
| L2 | PCHIP con un cero | **Cerrado** | 0.93 % (antes 15 %) |
| L3 | Conversión cerca del límite | **Cerrado** | Aviso a partir de x > 0.2; ninguno en Fig. 1(b) |
| L4 | flux + PT | **Cerrado** | `ValueError` en modo verificado sin justificación |
| L5 | Mezclas | **Cerrado** | `ValueError` en modo verificado; aviso en `unverified` |
| L6 | δ/N y σ/N sin efecto | **Cerrado** | Cambio de corriente ×13; paridad 4×10⁻¹⁶ |
| L7 | Rango por columna silencioso | **Cerrado** | 1 aviso por corrida y fracción 1.0 en ambos motores |
| F1/G9 | `git_hash` del objeto de etiqueta | **Cerrado** | `git_hash = 1fa3bfe…` |

**De 19 hallazgos de A04: 15 cerrados, 3 parciales (M2, M3 y M12) y 1 abierto de baja severidad (M10).** Los parciales M2 y M3, junto con el umbral de DW, son los que impiden aprobar M9.

---

## 4. Hallazgos residuales de A05

| ID | Severidad | Hallazgo | Por qué importa | Tarea |
|---|---|---|---|---|
| H1 | **Alta para M9** | El flujo por omisión usa línea base constante. El aviso de deriva solo mira el pretrigger de 48 ns: con ruido de 1 % detecta 1/20 derivas de 2 % y 14/20 de 5 %. Con 2 %, α−η queda +2.5 % (8.2σ) en silencio | En una traza real una deriva de 2 % es común (acoplamiento capacitivo, recuperación del amplificador). Una tabla congelada con ese sesgo sería errónea | `ANTIGRAVITY_TASKS_A05_SEGUIMIENTO.md`, H1 |
| H2 | **Media–alta** | La detección de saturación exige ≥ 3 muestras **exactamente** iguales al máximo. En trazas promediadas solo detecta las muestras donde todos los disparos se recortaron (19 de 100). `saturation_bounds_a` existe en `preprocess_trace`, pero la CLI y la GUI no lo exponen | El grupo promedia disparos. α−η −3.5 % (5.5σ) y $D_L$ +16 % sin aviso | H2 |
| H3 | Media | El aviso DW usa un umbral fijo DW < 1.0. Con unas 840 muestras, la dispersión esperada de DW bajo la hipótesis nula es del orden de 2/√N ≈ 0.07 (estimación analítica, no medida). Valores de 1.81, 1.26 y 1.07 con sesgos de 5–12σ no avisaron; los ajustes correctos de A05 dieron DW entre 1.98 y 2.07 | El aviso es la última defensa contra un modelo de línea base o de saturación equivocado | H3 |
| H4 | Baja | Dos pruebas dependen de la carga de la máquina: A1 afirma un tiempo de pared ≤ 180 s, y A9 afirma aceleración ≤ núcleos físicos sin tolerancia (2.05× con 2 núcleos) | La suite puede fallar en Linux sin que el código esté mal | H4 |
| H5 | Baja | Documentación incompleta: | Trazabilidad | H5 |
| | | – los manuales tienen solo una viñeta para G1, sin tabla, y no mencionan SIMAV-Fit ni la versión 1.5.1; | | |
| | | – falta documentar que la GUI no aborta con "malla insuficiente" y la CLI sí (M10); | | |
| | | – la sección de pendientes de `AUDIT_PROGRESS.md` sigue listando archivos de la raíz que ya se movieron en G0; | | |
| | | – con `sum` fija, la propagación de $d$ a α/N y η/N solo entra por α−η (α/N −0.046 % frente a −0.99 % de α−η) | | |
| — | Informativa | La prueba de G1 tardó 3 720 s en la suite completa con carga y la de A1, 1 791 s | Conviene marcarlas como `slow` | H4 |

**Sin hallazgos** en: física del solucionador, paridad entre motores, conservación, tablas integradas, procedencia de instaladores ni historial de git.

---

## 5. Recomendación para iniciar el Bloque E3

1. **Antes de E3:** cerrar H1–H3 en una versión corta, `v1.5.2-a05`, siguiendo `docs/ANTIGRAVITY_TASKS_A05_SEGUIMIENTO.md`. Son cambios acotados a `simav_fit/preprocess.py`, `simav_fit/objective.py`, la CLI y la GUI, cada uno con su prueba a partir de los casos de A05.
2. **Mientras tanto, ajustes con trazas reales:** usar `--baseline linear` siempre que el registro tenga ≥ 50 ns de pretrigger, y revisar a ojo los residuos y el tope de la traza.
3. **E3-1, fixtures reales:** el grupo deposita un archivo por formato en `tests/fixtures/gas_data/` (exportación de LXCat UNAM, BOLSIG+, LoKI-B, Magboltz y CSV del ICF) para convertir las 6 pruebas `xfail` en pruebas normales. No requiere código nuevo.
4. **E3-2, congelado M9:** después de `v1.5.2-a05`, tomar 3–5 trazas por gas (SF₆ y N₂ primero) en al menos dos presiones. En cada traza:
   - pretrigger ≥ 50 ns;
   - nivel de saturación del digitalizador anotado;
   - $d$, $p$, $T$ y $\tau_{RC}$ con su incertidumbre.

   Aplicar `docs/es/Criterios_Tablas_de_Gas.md` (χ²/gl ≤ 2, dos revisores) y etiquetar `gaspack-<gas>-v1.0`.
5. **E3-3, emulador GPU y MCMC:** son mejoras de velocidad e interpretación. Conviene empezarlas cuando M9 tenga al menos un gas congelado, porque el emulador debe entrenarse en el rango de E/N y presión que el grupo realmente mide.

---

## 6. Archivos de evidencia (`verification_results/audit_A05/`)

| Archivo | Contenido |
|---|---|
| `a05_prohibiciones.py`, `reglas_transversales.csv` | Versión, tablas M9, pruebas, carpeta `electrodeless explanation/`, archivos borrados |
| `a05_instaladores.py`, `instaladores_v1.5.1.txt` | CArchive de los dos instaladores |
| `pytest_full_v1.5.1.txt` | Suite completa en Linux (salida íntegra, con duraciones) |
| `pytest_aisladas_A1_A9_G5b.txt` | A9 ×3, G5b y A1 en aislamiento |
| `pytest_A3_G3_cobertura.txt` | Cifras de la prueba de 40 semillas |
| `a05_g1_convergencia.py`, `g1_difusion_numerica.csv`, `g1_ajuste_DL_malla.csv`, `a05_g1_convergencia.log` | G1. El CSV de ajustes se armó a partir del log, porque la corrida se detuvo antes del paso final de verificación de malla |
| `verify_v1.5.1/` | `verify` completo (9 casos) |
| `a05_simavfit_g2_g4.py`, `simavfit_g2_g4.csv` | G2 y G4 |
| `a05_lxcat_g6_g7_g8.py`, `lxcat_g6_g7_g8.csv` | G6, G7 y G8 en los dos motores |
| `repeticion_guiones_A04/a04_lxcat_casos_borde.log` | Guion de A04 repetido sin cambios sobre v1.5.1 (L1–L5; L6 se interrumpió y se midió con `a05_lxcat_g6_g7_g8.py`) |

Para reproducir, desde la raíz del repositorio en Linux:

```
SIMAV_ROOT=$PWD A05_OUT=<carpeta> python verification_results/audit_A05/<guion>.py
```

---

## 7. Acciones sugeridas

1. **Ahora:** hacer commit de este reporte y de `verification_results/audit_A05/` (tarea H0).
2. **Siguiente iteración con Antigravity:** pasar `docs/ANTIGRAVITY_TASKS_A05_SEGUIMIENTO.md` en modo Planning (H1–H5, etiqueta `v1.5.2-a05`).
3. **Grupo experimental:** preparar las exportaciones reales de gas (E3-1) y anotar el nivel de saturación del digitalizador en cada adquisición.
4. **Auditoría A06:** verificar H1–H5 repitiendo `a05_simavfit_g2_g4.py`. Correr la suite completa **sin procesos paralelos** para medir tiempos limpios.
