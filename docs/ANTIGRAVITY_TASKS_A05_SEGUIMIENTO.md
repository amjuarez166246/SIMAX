# Prompt para Antigravity — Auditoría A05: seguimiento del Bloque G (v1.5.1 → v1.5.2)

> Pegar todo el bloque siguiente en Antigravity, en modo Planning.
> Fuente de verdad: `docs/es/Auditoria_A05_Verificacion_v1.5.1_SIMAV_AXISIMETRICO.md`.
> Estado auditado: `v1.5.1-a04` (commit `1fa3bfe`).
> Evidencia y casos de prueba: `verification_results/audit_A05/`.

---

Eres responsable de cerrar los pendientes que dejó la **Auditoría A05**. La A05 verificó en Linux, con mediciones propias, que el Bloque G está implementado. La física, las tablas, la paridad entre motores, la procedencia y `spawn` en Linux están bien.

Quedan tres salvaguardas de SIMAV-Fit que, **con la configuración por omisión**, no protegen contra artefactos comunes en trazas reales. Impiden congelar tablas de gas (M9). Hay además dos tareas menores de pruebas y documentación.

## 0. Reglas (iguales a las de A04)

1. **Versiones.**
   - No muevas, borres ni reescribas ninguna etiqueta existente (`v1.1-audit-fixes` … `v1.5.1-a04`) ni el historial de `master`.
   - Crea la rama `fase-h-a05` desde `1fa3bfe`.
   - Al terminar, etiqueta `v1.5.2-a05` y haz merge a `master` solo con avance directo.
2. **Primero la prueba.** Por cada tarea:
   1. escribe la prueba con los casos y números de A05 y comprueba que falla;
   2. corrige;
   3. corre la prueba nueva y `python -m pytest -q`;
   4. haz un commit por tarea: `A05 H<n>: <resumen>`.
3. **Prohibido:**
   - aflojar tolerancias o borrar o debilitar pruebas (la excepción acotada de H4 está descrita en H4);
   - cambiar los valores numéricos de `SF6`, `N2`, `CO2` y `Ar` (M9);
   - tocar `electrodeless explanation/`;
   - borrar archivos del usuario;
   - cambios cosméticos fuera de cada tarea.
4. **Versión:** `shared/__init__.py` y `pyproject.toml` pasan a `1.5.2` en el último commit.
5. **Instaladores:** reconstruye con `packaging/build_installers.py --commit v1.5.2-a05`. Los `_v1.5.1.exe` pasan a `dist/archive/v1.5.1/`.
6. **Bitácora:**
   - una fila por tarea en `docs/AUDIT_PROGRESS.md`;
   - al final, `docs/es/Cierre_A05.md` con los números medidos.
7. **Linux:** corre la suite completa también en Linux o WSL2, sin `NUMBA_THREADING_LAYER` y sin otros procesos de cálculo en paralelo. Reporta los dos conteos (Windows y Linux).

### H0 — Commit de los entregables de A05 (sin código)

Haz un único commit, `A05 H0: reporte y evidencia de la Auditoría A05`, con:
- `docs/es/Auditoria_A05_Verificacion_v1.5.1_SIMAV_AXISIMETRICO.md`;
- `docs/ANTIGRAVITY_TASKS_A05_SEGUIMIENTO.md`;
- `docs/RESUME_HERE_2026-12-07_A05.md`;
- `verification_results/audit_A05/`.

**Aceptación:** `git status --porcelain` vacío salvo archivos ignorados.

---

## Bloque H — Correcciones (etiqueta `v1.5.2-a05`)

### H1 — Deriva de línea base con el flujo por omisión (prioridad alta)

**Hallazgo** (`simavfit_g2_g4.csv`, casos E2). Con `baseline_model="constant"`, una deriva lineal de 2 % del pico con ruido de 1 % da α−η +2.5 % (z = 8.2) y $D_L$ +4.2 %. El aviso de deriva:
- usa solo la pendiente del pretrigger (48 ns);
- salta en 1/20 semillas con 2 %, 14/20 con 5 % y 20/20 con 10 %;
- no da falsos positivos sin deriva (0/20).

Con `baseline_model="linear"` el sesgo desaparece (z = −1.88 en α−η, −0.15 en $D_L$).

**Hacer:**
- Agregar `baseline_model="auto"` y usarlo por omisión en la CLI, la GUI y `run_multifidelity_fit`:
  - ajustar con línea base constante y con lineal;
  - escoger con una prueba F, o con el criterio BIC, sobre el χ² del ajuste completo;
  - registrar en el reporte qué modelo se escogió y el estadístico.
- **No** estimar la pendiente con la cola posterior al tránsito electrónico: en Townsend pulsado esa cola contiene corriente iónica, no línea base.
- Mantener `constant` y `linear` como opciones explícitas.

**Aceptación** (pruebas nuevas en `tests/test_simav_fit_robustez.py`):
- Caso E2 de A05 (2 % de deriva, ruido 1 %, semilla 3, malla de 4 GS/s, pretrigger de 50 ns) con el flujo por omisión: |z| ≤ 2 en α−η y $D_L$.
- Barrido de detección de A05 (semillas 1000–1019): `auto` escoge `linear` en ≥ 18/20 con 2 % de deriva, y escoge `constant` en ≥ 18/20 sin deriva (semillas 2000–2019).
- La cobertura de G3 (40 semillas) sigue dentro de [55 %, 80 %].

### H2 — Saturación en trazas promediadas y nivel del digitalizador (prioridad media–alta)

**Hallazgo** (`simavfit_g2_g4.csv`, caso "E3 saturación 90 % en cada disparo, traza = promedio de 16"). `detect_saturated_samples` exige ≥ 3 muestras exactamente iguales al máximo. En una traza promediada:
- solo detecta 19 de 100 muestras afectadas;
- α−η queda −3.5 % (z = −5.5) y $D_L$ +16 % (z = 3.1).

`preprocess_trace(saturation_bounds_a=...)` ya existe, pero la CLI y la GUI no lo exponen.

**Hacer:**
- CLI: `--saturation-level <valor con unidades>` (por ejemplo `--saturation-level 0.95mA`) y `--saturation-margin <fracción>` (por omisión 0.02). Se enmascaran las muestras con $|I| \ge$ nivel × (1 − margen).
- GUI: los mismos campos en la pestaña SIMAV-Fit.
- Sin nivel declarado:
  - mantener la detección actual;
  - agregar un aviso de "posible recorte parcial" cuando la parte superior de la traza tenga una meseta anómalamente plana: varias muestras consecutivas dentro de 1σ del máximo, con curvatura del modelo incompatible;
  - reportar `possible_partial_saturation=True`.
- Documentar en `README_ES.md` que el grupo debe anotar el nivel de saturación del digitalizador en cada adquisición.

**Aceptación:**
- Caso promediado de A05 con `--saturation-level` igual al nivel de recorte: |z| ≤ 2 en $v_e$, α−η y $D_L$.
- El mismo caso sin nivel declarado: `possible_partial_saturation=True` y aviso visible en la CLI y la GUI.
- Casos de recorte exacto al 90 % y 75 % de A05: sin cambios (|z| ≤ 2).
- Sin saturación (casos E0 y E0b): 0 avisos de recorte parcial en 20 semillas.

### H3 — Umbral estadístico para Durbin–Watson (prioridad media)

**Hallazgo.** El aviso usa `dw_eff < 1.0`. En A05, con ~840 muestras, no avisó con DW = 1.81 (E2 constante 2 %, z = 8.2), DW = 1.26 (E2 5 %, z = 12) ni DW = 1.07 (E3 promediado, z = 5.5). Los ajustes correctos dieron DW entre 1.98 y 2.07.

**Hacer:**
- Reemplazar el umbral fijo por uno que dependa del número efectivo de muestras: aviso si $DW_{\text{eff}} < 2 - k \cdot 2/\sqrt{N_{\text{fit}}}$, con $k = 3$ por omisión y configurable.
- Conservar el preblanqueo con ρ del pretrigger.
- Reportar `dw_threshold` en el JSON.

**Aceptación:**
- E0b de A05 (20 semillas AR(1) τ = 2 ns y 20 de ruido blanco, semillas 500–519): ≤ 2/20 falsos positivos en cada régimen.
- Aviso **sí** en E2 5 % constante (DW = 1.26) y en E3 promediado (DW = 1.07).

### H4 — Pruebas sensibles a la carga de la máquina (prioridad baja)

**Hallazgo** (`pytest_full_v1.5.1.txt`, `pytest_aisladas_A1_A9_G5b.txt`):
- A1 afirma un tiempo de pared ≤ 180 s: falló con 1 361.6 s bajo carga y pasó con 47 s en aislamiento.
- A9 afirma `speedup <= cores_physical` sin tolerancia: falló con 2.05× en 2 núcleos y pasó con 1.60×, 1.90× y 1.95×.

**Hacer:**
- A1: mover la cota de tiempo a un marcador `benchmark`, que no corre por omisión, o reportarla sin afirmarla. Las cotas de precisión de A1 no cambian.
- A9: medir serial y paralelo 3 veces y usar la mediana. Afirmar `speedup <= 1.15 * min(workers, cores_physical)` (cota física con margen de medición) y `speedup >= 1.3` en 2 núcleos o más. Imprimir las 3 mediciones.
- Marcar como `@pytest.mark.slow` la prueba de G1 (3 720 s bajo carga en A05) sin cambiar sus criterios.

**Aceptación:** dos corridas consecutivas de la suite completa en Linux con 2 núcleos, en verde.

### H5 — Documentación (prioridad baja)

**Hacer:**
- Manuales EN y ES (`docs/ICF_UNAM_TRT2D_Manual.tex`, `docs/es/Manual_Tecnico_SIMAV_AXISIMETRICO.tex`):
  - tabla de $D_{ef}/D$ frente a nz para `muscl_koren` y `sg_muscl` con las cifras de `verification_results/audit_A05/g1_difusion_numerica.csv`;
  - una sección breve de SIMAV-Fit que remita al README;
  - versión 1.5.2.
- README EN y ES: la pestaña SIMAV-Fit de la GUI no aborta con "malla insuficiente" (`abort_on_insufficient_mesh=False`, solo informa), mientras que la CLI sí aborta.
- `docs/AUDIT_PROGRESS.md`: actualizar la sección "Pending User Decisions"; los archivos sueltos de la raíz ya se movieron en G0.
- Reporte de SIMAV-Fit: cuando `sum` no es parámetro libre, indicar que la propagación de $d$ a α/N y η/N solo entra por α−η.

**Aceptación:** revisión manual; PDFs recompilados sin referencias indefinidas.

### H6 — Cierre

- `python -m pytest -q` en verde en Windows **y** en Linux.
- `verify` 9/9.
- Instaladores `_v1.5.2` desde la etiqueta.
- `docs/es/Cierre_A05.md` con los números de aceptación de H1–H5.

---

## Fuera de este bloque

El Bloque E3 (fixtures reales, congelado M9, emulador GPU, MCMC, ajuste multipresión y relajación dieléctrica) sigue como está en `docs/ANTIGRAVITY_TASKS_A04_MEJORAS.md`. Empieza **después** de `v1.5.2-a05`. El orden recomendado está en la sección 5 del reporte A05.

## Entrega final

- Commits por tarea y etiqueta `v1.5.2-a05`, sin tocar las anteriores.
- `docs/es/Cierre_A05.md` y `docs/AUDIT_PROGRESS.md` actualizados.
- Instaladores `_v1.5.2` construidos desde la etiqueta; los anteriores en `dist/archive/v1.5.1/`.
