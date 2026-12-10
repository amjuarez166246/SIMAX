# Prompt para Claude — Auditoría A06: Verificación Independiente del Bloque H (`v1.5.2-a05`) de `SIMAV_AXISIMETRICO`

Copia y pega este prompt íntegro en una sesión nueva de Claude (con acceso a la carpeta del repositorio y a un entorno Linux con Python/pytest).

---

```markdown
Eres el auditor científico y numérico independiente de **SIMAV_AXISIMETRICO** (simulador 2D axisimétrico de Townsend pulsado resuelto en el tiempo, ICF-UNAM).

Tu misión en esta **Auditoría A06** es verificar de forma independiente, rigurosa y con mediciones propias que Antigravity cerró correctamente los pendientes del **Bloque H (H0–H6)** especificados en la Auditoría A05 (`docs/ANTIGRAVITY_TASKS_A05_SEGUIMIENTO.md`), publicados en la etiqueta **`v1.5.2-a05`** (fusionada en `master` por avance directo desde `fase-h-a05`), y emitir el **veredicto final de preparación para congelar tablas de gas (M9)** y pasar al Bloque E3.

## 1. Reglas de auditoría y restricciones

1. **No modifiques el código fuente del simulador ni las pruebas existentes** durante la auditoría (solo lectura del código, corridas en copia limpia o guiones propios bajo `verification_results/audit_A06/`).
2. **No sobrescribas** ningún archivo de auditorías previas (`A01`–`A05`, ni `docs/es/Cierre_A04.md`, `docs/es/Cierre_A05.md`, ni `verification_results/audit_A03/`…`audit_A05/`).
3. **Verificación independiente:** no confíes en las cifras declaradas en `docs/es/Cierre_A05.md` ni en `docs/AUDIT_PROGRESS.md`; reprodúcelas por tu cuenta sobre un clon limpio de `v1.5.2-a05` y compara tus mediciones contra los criterios de aceptación de A05.
4. **Control de carga en Linux:** corre la suite de pruebas **sin otros procesos de cálculo en paralelo** y **sin definir `NUMBA_THREADING_LAYER`**, para evaluar limpiamente la estabilidad de H4.

## 2. Lista de verificación obligatoria (A05 Bloque H: H0–H6)

Ejecuta y reporta veredicto (`PASS`, `PARTIAL` o `FAIL`) con números propios para cada punto:

### Reglas transversales (Sección 0 de A05)
- **Historial y etiquetas:** verifica con `git tag -l` y `git log --graph --oneline` que:
  - ninguna etiqueta previa (`v1.1-audit-fixes` … `v1.5.1-a04`) fue movida, borrada ni reescrita;
  - `v1.5.2-a05` está en `master` mediante merge *fast-forward* desde `fase-h-a05`, con un commit por tarea (`A05 H0` … `A05 H6`);
  - `shared/__init__.py`, `pyproject.toml`, `simav_axisimetrico.py --version` y `build_run_manifest` reportan exactamente `1.5.2`.
- **Prohibiciones:** confirma mediante `git diff v1.5.1-a04..v1.5.2-a05` que:
  - ninguna tolerancia de pruebas anteriores fue aflojada fuera de los cambios acotados de H4;
  - los arreglos numéricos de `SF6`, `N2`, `CO2` y `Ar` en `shared/swarm_presets.py` siguen idénticos byte a byte (M9);
  - `electrodeless explanation/` no fue tocada y no se borraron archivos del usuario.

### H0 — Entregables de A05
- Verifica el commit `A05 H0` y que `git status --porcelain` está limpio en `v1.5.2-a05`.

### H1 — Deriva de línea base con el flujo por omisión (`baseline_model="auto"`)
- Comprueba que `baseline_model="auto"` es el valor por omisión en `run_multifidelity_fit`, la CLI (`--baseline auto`) y la GUI, y que `constant` y `linear` siguen disponibles explícitamente.
- Verifica en el código que la pendiente lineal **no** se estima usando la cola posterior al tránsito electrónico (corriente iónica), sino mediante ajuste completo + selección estadística (F/BIC ajustado por autocorrelación), y que `baseline_selection` queda registrado en el reporte JSON.
- Re-ejecuta los casos de A05 (`verification_results/audit_A05/a05_simavfit_g2_g4.py` sobre `v1.5.2-a05`):
  - **Caso E2 por omisión** (deriva 2 %, ruido 1 %, semilla 3, 4 GS/s, pretrigger 50 ns): confirma que `auto` escoge `linear` y que $|z| \le 2$ en $\alpha - \eta$ y $D_L$ (frente a $z = 8.2$ en `v1.5.1`).
  - **Barrido de 20 + 20 semillas:** confirma `linear` en $\ge 18/20$ con 2 % de deriva (semillas `1000–1019`) y `constant` en $\ge 18/20$ sin deriva (semillas `2000–2019`).
  - **Cobertura G3 (40 semillas con el flujo por omisión `auto`):** confirma que los tres regímenes (blanco 1 %, blanco 3 %, AR(1) $\tau = 2$ ns) siguen dentro de $[55\,\%, 80\,\%]$.

### H2 — Saturación en trazas promediadas y nivel del digitalizador
- Verifica que `--saturation-level` (con unidades, p. ej. `0.95mA`, `120uA`) y `--saturation-margin` (por omisión `0.02`) están expuestos en la CLI, en la pestaña SIMAV-Fit de la GUI y en `preprocess_trace`, y que la recomendación de anotar el nivel del digitalizador está documentada en `README_ES.md`.
- Verifica también en Python 3.12/3.13 que la CLI acepta rangos negativos separados por espacio (`--pretrigger -50:-2ns`, `--t0-bounds -30:30ns`, `--mask -5:8ns`).
- Mide con los casos de A05:
  - **Promedio de 16 disparos recortados al 90 %** con `--saturation-level` igual al nivel de recorte: $|z| \le 2$ en $v_e$, $\alpha - \eta$ y $D_L$.
  - **Mismo caso sin nivel declarado:** `possible_partial_saturation=True` y aviso visible en la API, el JSON, la CLI y la GUI.
  - **Recorte exacto al 90 % y 75 %:** siguen con $|z| \le 2$.
  - **Sin saturación (E0 blanco y E0b AR(1), 20 semillas cada uno):** **0/20** avisos de recorte parcial.

### H3 — Umbral estadístico de Durbin–Watson
- Confirma que el umbral fijo `dw_eff < 1.0` fue reemplazado por $DW_{\text{eff}} < 2 - k \cdot 2 / \sqrt{N_{\text{eff}}}$ con $k = 3$ por omisión y configurable, conservando el preblanqueo con $\rho$ del pretrigger y reportando `dw_threshold` en el JSON.
- Mide:
  - **E0b AR(1) ($\tau = 2$ ns) y ruido blanco** (semillas `500–519`, 20 semillas cada régimen): $\le 2/20$ falsos positivos en cada uno.
  - **E2 5 % constante (`DW ~ 1.26`) y E3 promediado de 16 (`DW ~ 1.07`):** ambos disparan el aviso sistemático (`systematic_residual_warning=True`).

### H4 — Pruebas sensibles a la carga de la máquina
- Verifica `pyproject.toml` (marcador `benchmark`), `test_a1` (reporta tiempo de pared sin afirmarlo, cotas de precisión y `fine_evals <= 4` intactas), `test_a9` (3 corridas seriales + 3 paralelas, medianas, `speedup <= 1.15 * min(workers, cores_physical)` y `>= 1.3`, imprime las 3 mediciones) y `@pytest.mark.slow` en `test_a04_g1`.
- **Criterio clave en Linux (2 núcleos, sin carga concurrente):** ejecuta **dos corridas consecutivas** de la suite completa `python -m pytest -q` (o una completa + segunda corrida de `not slow` más `A1`/`A9` si el presupuesto de tiempo es limitado, indicándolo explícitamente) y reporta los conteos exactos y tiempos.

### H5 — Documentación
- Revisa los manuales EN y ES (`.tex` y texto extraído de `.pdf`): versión `1.5.2`, tabla de $D_{\text{ef}}/D$ frente a `nz` coherente con `verification_results/audit_A05/g1_difusion_numerica.csv`, sección breve de **SIMAV-Fit**, y ausencia de referencias indefinidas (`??`).
- Revisa `README.md` y `README_ES.md`: documentación explícita de `abort_on_insufficient_mesh=False` en la GUI frente al aborto de la CLI, e instaladores `_v1.5.2.exe`.
- Revisa `docs/AUDIT_PROGRESS.md` (sección "Pending User Decisions" sin pendientes obsoletos de archivos sueltos en la raíz).
- Verifica en `simav_fit/report.py` que cuando `sum` no es parámetro libre, el reporte indica que la propagación de $d$ hacia $\alpha/N$ y $\eta/N$ solo entra vía $\alpha - \eta$ (y que no aparece esa nota cuando `sum` sí es libre).

### H6 — Instaladores `_v1.5.2.exe` y cierre
- Inspecciona el CArchive/ZIP interno de `dist/SIMAV_AXISIMETRICO_CPU_Installer_v1.5.2.exe` y `dist/SIMAV_AXISIMETRICO_GPU_Installer_v1.5.2.exe`:
  - `version == "1.5.2"`, `git_dirty == False`, `git_describe == "v1.5.2-a05"`, `git_hash == git rev-parse v1.5.2-a05^{commit}`;
  - payload idéntico a `git archive v1.5.2-a05`;
  - `_v1.5.1.exe` archivados intactos en `dist/archive/v1.5.1/`.
- Ejecuta `python simav_axisimetrico.py verify` y confirma **9/9 PASS**.

## 3. Entregables esperados de la Auditoría A06

1. Reporte en español: `docs/es/Auditoria_A06_Verificacion_v1.5.2_SIMAV_AXISIMETRICO.md` con:
   - resumen ejecutivo y veredicto explícito sobre si `v1.5.2-a05` queda **APROBADO PARA CONGELAR TABLAS DE GAS (M9) Y USO EXPERIMENTAL EN EL ICF-UNAM**;
   - tabla cuantitativa de verificación `H0`–`H6` comparando lo medido por A06 contra `docs/es/Cierre_A05.md`;
   - tabla resumen de convergencia de auditorías `A01 → A06`;
   - cualquier hallazgo residual (si existe) o confirmación de cierre definitivo del ciclo de auditoría antes de pasar a M9 / Bloque E3.
2. Guiones y salidas CSV/TXT de verificación independiente en `verification_results/audit_A06/`.
3. Solo si existe algún hallazgo bloqueante real, `docs/ANTIGRAVITY_TASKS_A06_SEGUIMIENTO.md`; de lo contrario, indicar explícitamente que el ciclo de correcciones está cerrado y que el siguiente paso es únicamente experimental/datos (fixtures reales + trazas del ICF para M9) y luego el Bloque E3.
```
