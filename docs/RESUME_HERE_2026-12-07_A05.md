# Retomar aquí — Auditoría A05 (7 de diciembre de 2026)

Archivo de memoria para continuar el trabajo en otra sesión, con Claude o con Antigravity.

## Estado al corte

- **Código:** `master` = `fase-g-a04` = `1fa3bfe`, etiqueta `v1.5.1-a04`. A05 no modificó código ni pruebas.
- **Entregables de A05, pendientes de commit (tarea H0):**
  - `docs/es/Auditoria_A05_Verificacion_v1.5.1_SIMAV_AXISIMETRICO.md`;
  - `docs/ANTIGRAVITY_TASKS_A05_SEGUIMIENTO.md`;
  - este archivo;
  - `verification_results/audit_A05/`.
- **Respaldos usados por A05**, en `archivo_historico/respaldos_zip/a05/`, carpeta ignorada por git:
  - `v151.tgz`, el `git archive` de la etiqueta;
  - `simav_full.bundle`, el repositorio completo con etiquetas.
- **Veredicto A05:**
  - aprobado para uso experimental supervisado;
  - no aprobado todavía para congelar M9, por los pendientes H1–H3.

## Resultado por tarea del Bloque G

- **PASS:** reglas transversales, G0, G1, G2-E1, G2-E0b, G3, G4, G5, G5b (funcional), G9.
- **PARCIAL:**
  - G1-manuales (solo una viñeta);
  - G2-E2 (el flujo por omisión no detecta 2 % de deriva);
  - G2-E3 (trazas promediadas);
  - G10 (Linux: 77 pasan, 6 `xfail` y 2 fallan; A1 y A9 son sensibles a la carga y pasan en aislamiento).
- G6, G7 y G8: ver la tabla 2 del reporte.

## Pendientes (`docs/ANTIGRAVITY_TASKS_A05_SEGUIMIENTO.md`)

1. **H1.** `baseline_model="auto"` (constante frente a lineal, con prueba F o BIC) como valor por omisión.
2. **H2.** `--saturation-level` en la CLI y la GUI, y aviso de recorte parcial.
3. **H3.** Umbral de DW que dependa de N.
4. **H4.** Cotas de tiempo y de aceleración de A1 y A9.
5. **H5.** Manuales, README (GUI frente a CLI con malla insuficiente) y `AUDIT_PROGRESS`.

## Mientras tanto (ajustes manuales)

- Usar `--baseline linear` con ≥ 50 ns de pretrigger.
- No ajustar trazas promediadas con recorte sin revisar el tope a ojo.
- Revisar los residuos aunque DW > 1.

## Siguiente paso

1. Hacer commit de H0.
2. Pasar las tareas A05 a Antigravity.
3. Pedir la auditoría A06 sobre `v1.5.2-a05`, repitiendo `verification_results/audit_A05/a05_simavfit_g2_g4.py`.

## Lección de ejecución para A06

Correr la suite completa **sola**: sin otros cálculos en paralelo, en 2 núcleos tarda 2 h 36 min con carga. Lanzar las mediciones propias después, o en otra máquina.

## Restricciones permanentes

- No tocar `electrodeless explanation/`.
- No borrar archivos del usuario: moverlos a `archivo_historico/` o `_to_delete/`.
- No mover etiquetas.
- No cambiar las tablas integradas (M9).
- Cero cifras sin evidencia.
- Español formal y amable.
