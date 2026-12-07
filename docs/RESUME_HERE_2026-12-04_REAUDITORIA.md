# Punto de reanudación — Reauditoría de SIMAV_AXISIMETRICO (cierre 2026-12-04, ~19:50 h CDMX)

## 1. Estado: reauditoría terminada

| Entregable | Ubicación en el repositorio | Estado |
|---|---|---|
| Informe de reauditoría (español) | `docs/es/Reauditoria_SIMAV_AXISIMETRICO_2026-12-04.md` | Listo |
| Presentación para el grupo | `docs/es/Presentacion_SIMAV_AXISIMETRICO_ICF_UNAM.pptx` (23 diapositivas, 6 secciones) | Listo |
| Fuente de la presentación | `docs/es/presentacion_fuente/build_deck.js` y `data.json` (pptxgenjs) | Listo |
| Prompt para Antigravity (Fase D) | `docs/ANTIGRAVITY_TASKS_REAUDITORIA.md` | Listo; aún no se ejecuta |
| Scripts y resultados | `verification_results/reaudit_2026-12-04/` (scripts/, CSV, `fd_vs_fv_fig4_cutoff.png`) | Listo |

`HEAD` auditado: `c86b11c` (`v1.2-es-docs`). Los archivos de esta sesión **no tienen commit**. Antigravity los incluirá en su primer commit de la Fase D, o se pueden registrar a mano.

## 2. Resultado en una línea

Los hallazgos C1, M1–M9, m1–m14 y E1–E5 de la auditoría original están cerrados y verificados por ejecución:
- 39 de 39 pruebas aprobadas, sin `PYTHONPATH`;
- TF y Numba coinciden con carga espacial a 10⁻¹⁵, frente a 30 % antes;
- las Figs. 8 y 9(b) coinciden con el oráculo independiente a 1.5 %.

Hay **8 recomendaciones sustantivas nuevas (R1–R8)**:
- **R1:** los instaladores de `dist/` son anteriores a las correcciones.
- **R2:** el aviso de carga espacial usa el estado final de la corrida y subestima 79× en corridas largas.
- **R3:** TF da NaN en modo tabla cuando `poisson_update_interval > 1`.
- **R4:** el E/N local sale del rango de la tabla de SF6 bajo carga espacial.
- **R5:** ε₀ tiene dos convenciones distintas entre Thomson–Loeb y Robin.
- **R6:** el preset de la Fig. 5 con su malla nativa tiene 1.4 % de error.
- **R7:** la imagen Docker GPU no coincide con el lockfile.
- **R8:** el extractor de v_e no es válido si α < η.

## 3. Siguiente paso

1. Abrir Antigravity en el repositorio y pegar el bloque de `docs/ANTIGRAVITY_TASKS_REAUDITORIA.md` (Fase D, tareas D1–D8).
2. Cuando Antigravity termine (etiqueta `v1.3-reaudit-fixes`), pedir a Claude una verificación corta de D1–D8 con los scripts de `verification_results/reaudit_2026-12-04/scripts/`.
3. Decisiones pendientes del grupo, que no son de la Fase D:
   - elegir las fuentes LXCat para SF6, N₂, CO₂ y Ar (M9; debe cubrir al menos de 100 a 600 Td en SF6, ver R4);
   - recuperar el deck Fortran de la Fig. 8;
   - renombrar la carpeta `Simav 3D` a `SIMAV_AXISIMETRICO` con Antigravity cerrado;
   - hacer commit o revertir los cambios de solo espacios en blanco en el manual `.tex` y en los `.ps1` (D0 los incluye).

## 3b. Agregado el 2026-12-05: ajuste de datos experimentales

La carpeta `ajuste_datos_experimentales/`, en la raíz del repositorio, contiene:
- las recomendaciones para ajustar formas de onda medidas: Levenberg–Marquardt, amplitud calculada analíticamente, ajuste por etapas, dos fidelidades y verificación de malla;
- la evaluación de cuándo hace falta GPU;
- la prueba sintética reproducible y el borrador de la tarea D9 para Antigravity.

Se retoma en la próxima auditoría.

## 4. Notas para quien retome

- **Dónde corrió.** El cómputo se hizo en el contenedor en la nube de Claude Science (2 núcleos). La VM local no ve el repositorio. Los scripts esperan el repositorio en `$CS_WORKDIR/.cache/simav_head` y la auditoría original en `/mnt/user-data/uploads/Simav 3D/verification_results/audit_2026-12-04/`; para otra máquina, ajuste `ROOT` y `AUD`.
- **Tiempo.** La suite completa tarda unos 57 min en 2 núcleos. La prueba más pesada es `test_p6_e3_fig8_and_fig9b_against_independent_1d_oracle` (7 min sola).
- **Entorno aislado.** En entornos con `PYTHONSAFEPATH=1`, `simav3d.py` no encuentra `simav_axisimetrico`; con un intérprete estándar funciona.
- **GPU.** No se probó en hardware: `tf_xla_cpu` ejecuta la misma clase que `tf_xla_gpu`. Conviene una corrida de humo en una GPU NVIDIA real después de la Fase D.
