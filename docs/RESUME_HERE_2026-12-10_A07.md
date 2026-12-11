# RESUME HERE — 2026-12-10 — Auditoría A07 (cierre del ciclo de auditoría del código)

**Estado:** A07 completa sobre `v1.5.3-a06` (commit `f293dc1`). Bloque I (I0–I3) **PASS**. No hay hallazgos con acción; solo 2 observaciones informativas (O1, O2). No se generó archivo de tareas para Antigravity.

## Entregables (sin commit todavía)
- `docs/es/Auditoria_A07_Verificacion_v1.5.3_SIMAV_AXISIMETRICO.md`: reporte.
- `docs/es/Evolucion_y_Convergencia_A01_A07.md`: evolución de versiones y convergencia, con 3 figuras en `docs/es/figuras_convergencia/`.
- `verification_results/audit_A07/`: guiones, evidencia, datos de las figuras.

## Cifras clave medidas por A07 (Linux, 2 núcleos, Python 3.13)
- Suite completa ×2:
  - Corrida 1: 85 passed, 6 xfailed, 0 failed (22 min 10 s).
  - Corrida 2: 85 passed, 6 xfailed, 0 failed (20 min 58 s).
- `test_a04_g5b`: 4.80 s y 4.39 s.
- `fit --workers 2` (traza G5b): 4.8 s; parámetros idénticos a `--workers 1` (rel. 0).
- I2: la Opción (a) habría dado 2/20 falsos positivos en AR(1) y no detectaría el caso informativo (DW 1.909 > 1.793).
- `verify` 9/9, 45 cifras idénticas a A06.
- Instaladores:
  - `_v1.5.3`: CPU `f9f3aa24…`, GPU `9205a7b1…`, iguales a `git archive`.
  - `_v1.5.2` archivados: sin cambios.

## Convergencia
- 69 de 70 hallazgos con acción (A01–A06) están cerrados.
- Gravedad máxima: crítica → alta → media → informativa.
- Objetivo A01: 6 de 7 hitos obligatorios. Falta M9 (datos experimentales).

## Siguiente paso
1. Commit de los entregables A07.
2. M9: trazas de SF₆ y N₂ con `--saturation-level` y `--baseline auto`.
3. E3 opcional (incluye O1: paso de respaldo con √ε cuando x0 = 0).

## Notas de entorno
- La VM del equipo del usuario tiene Python 3.10: correr la suite en el contenedor de la nube.
- Usar el entorno del servicio de cómputo (tiene numba, tensorflow-cpu y pytest), no el `python3` del sistema.
- Transferencia: `git bundle --all` en `archivo_historico/respaldos_zip/a07/`.
