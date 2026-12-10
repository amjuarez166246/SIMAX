# Retomar aquí — Auditoría A06 (10 de diciembre de 2026)

## Estado al corte

- **Código:** `master` = `fase-h-a05` = `2c8caa5`, etiqueta `v1.5.2-a05`. A06 no modificó código ni pruebas.
- **Veredicto A06:** `v1.5.2-a05` queda aprobado para congelar tablas de gas (M9) y para uso experimental en el ICF-UNAM.
- **Resultado por tarea:** H0, H1, H2, H3, H5 y H6 en PASS. H4 en PARCIAL, solo por el hallazgo I1.
- **Pytest en Linux (2 núcleos, sin carga):**
  - corrida 1: 82 pasan, 6 `xfail` y 1 falla (G5b, por exceder 180 s);
  - corrida 2: 83 pasan, 6 `xfail` y 0 fallan.
- **`verify`:** 9/9.
- **Entregables de A06, pendientes de commit (tarea I0):**
  - `docs/es/Auditoria_A06_Verificacion_v1.5.2_SIMAV_AXISIMETRICO.md`;
  - `docs/ANTIGRAVITY_TASKS_A06_SEGUIMIENTO.md`;
  - este archivo;
  - `verification_results/audit_A06/`.

## Pendiente menor (no bloquea M9)

- **I1.** SIMAV-Fit da 2 hilos de Numba fijos a cada trabajador. Si trabajadores × 2 > núcleos, el ajuste se vuelve cientos de veces más lento (117 s frente a 0.21 s por 6 evaluaciones). Mientras no se corrija, ejecutar `fit` sin `--workers` o con `--workers 1` en máquinas de pocos núcleos.
- **I2.** El umbral DW es conservador con ruido correlacionado; es solo una nota.

## Siguiente paso

1. Hacer commit de I0.
2. El grupo prepara:
   - las exportaciones reales de gas en `tests/fixtures/gas_data/`;
   - 3–5 trazas por gas (SF₆ y N₂ primero), con pretrigger ≥ 50 ns y nivel de saturación del digitalizador anotado.
3. Congelado M9 según `docs/es/Criterios_Tablas_de_Gas.md`.
4. I1 e I2 con Antigravity cuando convenga; después, el Bloque E3.

## Lecciones de ejecución

- Correr la suite **sola**: en 2 núcleos tarda unos 25 min.
- Las mediciones propias con varios procesos deben usar `NUMBA_NUM_THREADS=1` en cada uno, para no sobresuscribir. Con eso, 90 ajustes tardaron 3.5 min.

## Restricciones permanentes

- No tocar `electrodeless explanation/`.
- No borrar archivos del usuario.
- No mover etiquetas.
- No cambiar las tablas integradas (M9).
- Cero cifras sin evidencia.
- Español formal y amable.
