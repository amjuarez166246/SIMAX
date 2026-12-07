# Retomar aquí — Auditoría A04 (7 de diciembre de 2026)

Archivo de memoria para continuar el trabajo en otra sesión, con Claude o con Antigravity.

## Estado al corte

- **Código:** `master` en `d93bd18`, etiqueta `v1.5.0-simav-fit`. A04 no hizo commits.
- **Cambios de A04 en la carpeta, pendientes de commit:**
  - `shared/__init__.py` se restauró a `1.5.0` (decía `1.4.1`);
  - reorganización de la raíz en `archivo_historico/`;
  - `.gitignore`;
  - `ESTRUCTURA_DEL_PROYECTO.md` y la línea nueva de `README_ES.md`;
  - `explicacion/`;
  - entregables en `docs/`;
  - evidencia en `verification_results/audit_A04/`.
- **pytest en A04 (Linux, 2 núcleos):** 65 pasan, 6 `xfail`, 2 fallan. La de la GUI pasa al instalar `plotly`/`streamlit`; A9 es un defecto real en Linux (G5b). Detalle en `verification_results/audit_A04/pytest_full_v1.5.0.txt` y `pytest_reruns_A04.txt`.
- **Veredicto A04:** PASS con observaciones.
  - La simulación directa está lista.
  - SIMAV-Fit está lista con supervisión.
  - No publicar $D_L$ ajustado ni congelar tablas (M9) antes del bloque G.

## Hallazgos principales

1. **G1.** `sg_muscl` (por omisión) no converge de forma monótona en $D_L$: $D_{\text{ef}}/D$ = 1.008 con 800 celdas y 1.197 con 1600. `muscl_koren` sí converge (1.002 con 1600).
2. **G2.** SIMAV-Fit no maneja:
   - deriva de línea base (2 % → α−η +2.5 % sin aviso);
   - saturación (90 % → $D_L$ +17 %);
   - t₀ > 5 ns;
   - DW con ruido correlacionado (100 % de falsos positivos).
3. **G4.** La propagación de $p$ y $T$ da cero; la de $d$ es no lineal en $D_L$.
4. **G5.** `ForwardModel` suprime los avisos del solucionador.
   **G5b.** En Linux, el Jacobiano en paralelo se cae (`fork` con GNU OpenMP de Numba); A9 falla. Se corrige con `mp_context=spawn`.
5. **G6.** δ/N y σ/N(E/N) del gas-pack v2 no se usan en la física.
6. **G7.** Rango por columna silencioso; el respaldo de interpolación degrada la precisión.
7. **G8–G9.** Definiciones y mezclas; `git_hash` de la etiqueta en lugar del commit; README desactualizados.

## Entregables

- `docs/es/Auditoria_A04_Final_v1.5.0_SIMAV_AXISIMETRICO.md`
- `docs/ANTIGRAVITY_TASKS_A04_MEJORAS.md` (G0–G10, G5b y E3)
- `explicacion/01_…`, `02_…`, `03_…`, `figuras/`, `Presentacion_Metodo_Axisimetrico_SIMAV.pptx`, `presentacion_fuente/`
- `ESTRUCTURA_DEL_PROYECTO.md`, `archivo_historico/LEEME.md`

## Siguiente paso

1. Hacer commit de los cambios (G0).
2. Pasar `docs/ANTIGRAVITY_TASKS_A04_MEJORAS.md` a Antigravity en modo Planning.
3. Mientras tanto, para ajustes manuales, usar `flux_scheme="muscl_koren"` cuando importe $D_L$, y en Linux `--workers 1`.
4. Después de `v1.5.1-a04`, pedir la auditoría A05.

## Prompt sugerido para A05

> Retoma SIMAV_AXISIMETRICO en la carpeta "Simav 3D". Lee `docs/RESUME_HERE_2026-12-07_A04.md` y `docs/es/Auditoria_A04_Final_v1.5.0_SIMAV_AXISIMETRICO.md`. Haz la auditoría A05 de lo que Antigravity implementó de `docs/ANTIGRAVITY_TASKS_A04_MEJORAS.md`: repite los guiones de `verification_results/audit_A04/` con el código nuevo, con números propios en los dos motores. Usa nombres incrementales y no sobrescribas reportes previos.

## Restricciones permanentes

- No tocar `electrodeless explanation/`.
- No borrar archivos del usuario (moverlos a `archivo_historico/` o `_to_delete/`).
- No mover etiquetas.
- No cambiar las tablas integradas (M9).
- Cero cifras sin evidencia.
- Español formal y amable.
