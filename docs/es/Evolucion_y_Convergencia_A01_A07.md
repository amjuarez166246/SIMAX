# Evolución de SIMAV_AXISIMETRICO frente a su objetivo inicial (A01 → A07)

**Fecha:** 10 de diciembre de 2026
**Versión vigente:** `v1.5.3-a06` (commit `f293dc1`)
**Elaborado con:** la Auditoría A07 (`docs/es/Auditoria_A07_Verificacion_v1.5.3_SIMAV_AXISIMETRICO.md`)

---

## 1. Respuesta corta: ¿qué tan cerca estamos?

- **El ciclo de auditoría del código ya convergió.**
  - A07 no encontró hallazgos que pidan una acción; solo dos observaciones informativas.
  - De los **70 hallazgos con acción** emitidos entre A01 y A06, **69 están cerrados y verificados** por una auditoría posterior.
  - La gravedad máxima bajó en cada etapa: de **crítica** (A01) a **alta** (A02 a A05), a **media** (A06) y a solo **observaciones informativas** (A07).
- **El objetivo inicial está cumplido en 6 de sus 7 hitos obligatorios.**
  - Los cinco usos que A01 calificó por separado están hoy "listos". En A01, tres de ellos requerían revisiones mayores.
  - Solo queda **M9: congelar las tablas de gas con trazas reales del ICF-UNAM**.
  - M9 ya no depende de código: el lector LXCat v2, los criterios de congelación y SIMAV-Fit están aprobados. Falta que el grupo aporte los datos experimentales.
- **El Bloque E3** (mejoras opcionales, `v1.6.0-e3`) no forma parte del objetivo inicial. Se cuenta aparte como opcional.

---

## 2. El objetivo inicial

La Auditoría A01 (4 de diciembre, `docs/SIMAV3D_AUDIT_REPORT_2026-12-04.md`) fijó la meta: dejar el simulador **apto para ajustar trazas experimentales del ICF-UNAM y para publicar**. Para medirlo, calificó cinco usos:

| Uso | A01 (4 dic) | A04 (7 dic) | Hoy (A07) |
|---|---|---|---|
| Numba, cátodo axial, sin carga espacial (casos del artículo de 2007) | Listo con revisiones menores | Listo | Listo |
| Láser transversal o híbrido, sin carga espacial | Listo con revisiones menores | Listo | Listo |
| TF-XLA, GPU y barridos por lotes | Revisiones mayores (C1, M2, M5) | Listo | Listo |
| Con carga espacial (cualquier motor) | Revisiones mayores (M2) | Listo | Listo |
| Ajuste de trazas experimentales | Revisiones mayores (M1, M9) | Listo con supervisión | Listo; tablas M9 pendientes de datos |

**De dónde sale cada calificación:**
- Las de A01 provienen de su tabla "Fitness by use case".
- Las de A04 provienen de su veredicto global: simulación directa verificada; ajuste "listo con supervisión"; no listo aún para congelar tablas.
- Las de hoy provienen de:
  - el veredicto de A06, que aprobó M9 y el uso experimental;
  - las mediciones de A07: `verify` 9/9 con cifras idénticas a A06, y paridad `--workers 2` / `--workers 1` exacta.

### Hitos obligatorios del objetivo

| # | Hito | Versión que lo cerró | Estado |
|---|---|---|---|
| 1 | Corregir la física y los motores (C1, M1–M8, m1–m14, E1–E5) | `v1.1-audit-fixes` | Cumplido |
| 2 | Reauditoría y correcciones R1–R8 | `v1.3-reaudit-fixes` | Cumplido |
| 3 | Procedencia de instaladores y tablas (F0–F6) | `v1.4.0-a03` | Cumplido |
| 4 | Lector de datos reales LXCat v2 | `v1.4.1-lxcat-v2` | Cumplido |
| 5 | Módulo de ajuste inverso SIMAV-Fit | `v1.5.0-simav-fit` | Cumplido |
| 6 | Robustez de SIMAV-Fit ante trazas reales: línea base, saturación, DW, paralelismo | `v1.5.1-a04` → `v1.5.3-a06` | Cumplido |
| 7 | **M9: tablas de gas congeladas con trazas del ICF-UNAM** | — | **Pendiente (datos del grupo)** |
| — | Bloque E3, mejoras opcionales | — | Opcional |

![Avance hacia el objetivo inicial](figuras_convergencia/avance_objetivo.png)

**Figura 1. Avance hacia el objetivo inicial.**
- **(a)** Calificación de cada uso en A01, en A04 y hoy.
- **(b)** Hitos obligatorios: cada uno cuenta 1, sin ponderar esfuerzo.

---

## 3. Convergencia de las auditorías

| Auditoría | Versión revisada | Hallazgos con acción | Gravedad máxima | Tipo dominante | ¿Cerrados hoy? |
|---|---|---|---|---|---|
| A01 (4 dic) | base | 29 (1 crítico, 9 altos, 14 bajos, 5 mejoras) | Crítica | Física y motores numéricos | 28 de 29; queda M9 (datos) |
| A02 (5 dic) | `v1.2` | 8 (2 altos, 5 medios, 1 bajo) | Alta | Física fuera del núcleo, distribución | 8 de 8 |
| A03 (6 dic) | `v1.3.1` | 6 (3 altos, 1 medio, 2 bajos) | Alta | Procedencia, lector de tablas | 6 de 6 |
| A04 (7 dic) | `v1.5.0` | 19 (3 altos, 8 medios, 8 bajos) | Alta | Robustez de SIMAV-Fit, LXCat v2 | 19 de 19 |
| A05 (7 dic) | `v1.5.1` | 6 (1 alto, 2 medios, 2 bajos, 1 mejora) | Alta | Salvaguardas por omisión del ajuste | 6 de 6 |
| A06 (10 dic) | `v1.5.2` | 2 (1 medio, 1 bajo) y 2 informativas | Media | Hilos de cálculo, nota estadística | 2 de 2 |
| **A07 (10 dic)** | **`v1.5.3`** | **0** y 2 informativas | **Ninguna** | — | — |

**Cómo leer la tendencia:**
- El número de hallazgos **no baja de forma monótona**. A04 subió a 19 porque fue la primera auditoría del módulo SIMAV-Fit, que era nuevo en `v1.5.0`.
- **La gravedad sí baja siempre:**
  - A01 encontró una falla crítica: corrientes de ~10²⁷⁶ A en TF-XLA.
  - De A02 a A05 hubo hallazgos altos, cada vez en capas más externas: distribución, procedencia, robustez del ajuste y valores por omisión.
  - A06 dejó un hallazgo de rendimiento.
  - A07 no deja ninguno.
- Las auditorías A05, A06 y A07 no encontraron errores de física, de tablas ni de procedencia.

![Hallazgos por auditoría y estado actual](figuras_convergencia/convergencia_hallazgos.png)

**Figura 2. Convergencia de los hallazgos.**
- **(a)** Hallazgos emitidos por cada auditoría, según la severidad que les dio su propio reporte. Se usa una escala común:
  - "major" de A01 se cuenta como alta;
  - "minor" de A01 y "baja-media" de A04 se cuentan como baja;
  - las informativas sin acción se muestran en gris claro.
- **(b)** Estado actual de los 70 hallazgos con acción de A01 a A06.

---

## 4. Evolución de las versiones

| Versión | Fecha | Qué cerró | Funciones de prueba |
|---|---|---|---|
| base (`f314eb0`) | 4 dic | Punto de partida auditado por A01 | 19 |
| `v1.1-audit-fixes` | 4 dic | Fase A: correcciones A1–A9 de A01 | 38 |
| `v1.2-rename` | 4 dic | Fase B: renombre a SIMAV_AXISIMETRICO | 39 |
| `v1.2-es-docs` | 4 dic | Fase C: documentación en español | 39 |
| `v1.3-reaudit-fixes` | 5 dic | Fase D: R1–R8 de A02 | 46 |
| `v1.3.1-lxcat-v1` | 7 dic | Estado auditado por A03: Fase D y LXCat v1 | 49 |
| `v1.4.0-a03` | 7 dic | Bloque F (F0–F6) de A03 | 53 |
| `v1.4.1-lxcat-v2` | 7 dic | E1.1: lectores LXCat v2 | 58 |
| `v1.5.0-simav-fit` | 7 dic | E2: SIMAV-Fit (criterios A1–A10) | 68 |
| `v1.5.1-a04` | 7 dic | Bloque G (G0–G10, G5b) de A04 | 80 |
| `v1.5.2-a05` | 9 dic | Bloque H (H0–H6) de A05 | 84 |
| `v1.5.3-a06` | 10 dic | Bloque I (I0–I3) de A06 | 86 |

**Cómo se midió:**
- Las fechas y lo que cerró cada versión salen de las etiquetas anotadas de git.
- Las funciones `test_` se contaron en cada etiqueta con un análisis sintáctico de `tests/`.
- En el mismo periodo, el código de los módulos (sin líneas vacías ni comentarios) pasó de **6 440** líneas en `v1.1` a **12 778** en `v1.5.3`. El aumento se debe sobre todo a LXCat v2 y SIMAV-Fit.

![Evolución de las versiones](figuras_convergencia/evolucion_versiones.png)

**Figura 3. Funciones de prueba automáticas por versión.**
- Las bandas grises marcan la versión que revisó cada auditoría externa.
- En siete días la cobertura pasó de 19 a 86 funciones de prueba, y ninguna se eliminó en el camino.

---

## 5. Qué falta para cerrar el objetivo

1. **M9 (obligatorio).** El trabajo es experimental, no de código. Los criterios están en `docs/es/Criterios_Tablas_de_Gas.md`.
   - Depositar los fixtures reales de exportación en `tests/fixtures/gas_data/`.
   - Ajustar con SIMAV-Fit de 3 a 5 trazas por gas, empezando por SF₆ y N₂. Condiciones:
     - pretrigger de al menos 50 ns;
     - nivel de saturación declarado con `--saturation-level`;
     - `--baseline auto` (el valor por omisión).
   - Publicar `gaspack-<gas>-v1.0`.
2. **Bloque E3 (opcional).** Mejoras para `v1.6.0-e3`.

Con M9 cerrado, el simulador cumpliría los 7 hitos del objetivo planteado en A01.

---

## 6. Fuentes de los números

**Datos tabulados:**
- `verification_results/audit_A07/hallazgos_por_auditoria.csv`: conteo por auditoría y severidad, con la sección de cada reporte de la que sale cada número.
- `verification_results/audit_A07/versiones_tags.csv`: fecha, número de commits, funciones de prueba y líneas de código por etiqueta.

**Código de las figuras:**
- `verification_results/audit_A07/a07_figuras_convergencia.py`: genera las tres figuras a partir de esos dos archivos.
