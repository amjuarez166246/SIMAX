# Prompt para Antigravity — Auditoría A06: seguimiento menor (v1.5.2 → v1.5.3)

> Pegar todo el bloque siguiente en Antigravity, en modo Planning.
> Fuente de verdad: `docs/es/Auditoria_A06_Verificacion_v1.5.2_SIMAV_AXISIMETRICO.md`.
> Estado auditado: `v1.5.2-a05` (commit `2c8caa5`).
> Evidencia: `verification_results/audit_A06/`.

---

La **Auditoría A06** aprobó `v1.5.2-a05` para congelar tablas de gas (M9) y para uso experimental. **Nada de este archivo bloquea M9.** Son dos ajustes menores para que la suite quede en verde también en Linux de 2 núcleos y para afinar una nota estadística. Pueden hacerse como versión corta `v1.5.3-a06` o como primeros commits de `fase-e3`.

## 0. Reglas (iguales a las de A04 y A05)

1. **Versiones:**
   - no muevas ni reescribas etiquetas existentes (`v1.1-audit-fixes` … `v1.5.2-a05`);
   - crea la rama `fase-i-a06` desde `2c8caa5`;
   - al terminar, etiqueta `v1.5.3-a06` y haz merge a `master` solo con avance directo.
2. **Primero la prueba:** escribe la prueba con los números de A06, comprueba que falla, corrige y haz un commit por tarea (`A06 I<n>: …`).
3. **Prohibido:**
   - aflojar tolerancias o quitar pruebas;
   - cambiar las tablas `SF6`, `N2`, `CO2` y `Ar` (M9);
   - tocar `electrodeless explanation/`;
   - borrar archivos del usuario.
4. **Versión:** `1.5.3` en `shared/__init__.py` y `pyproject.toml`. Instaladores `_v1.5.3` construidos desde la etiqueta; los `_v1.5.2` pasan a `dist/archive/v1.5.2/`.
5. **Linux:** corre la suite completa en Linux sin `NUMBA_THREADING_LAYER` y sin otros cálculos en paralelo. Si puedes, usa una máquina o contenedor limitado a 2 núcleos (por ejemplo `docker run --cpus 2`, o `taskset -c 0,1` en WSL2).

### I0 — Commit de los entregables de A06 (sin código)

Un único commit, `A06 I0: reporte y evidencia de la Auditoría A06`, con:
- `docs/es/Auditoria_A06_Verificacion_v1.5.2_SIMAV_AXISIMETRICO.md`;
- `docs/ANTIGRAVITY_TASKS_A06_SEGUIMIENTO.md`;
- `docs/RESUME_HERE_2026-12-10_A06.md`;
- `verification_results/audit_A06/`.

### I1 — Hilos de Numba por trabajador según los núcleos (prioridad media; rendimiento)

**Hallazgo** (`g5b_regresion.txt`, `g5b_cli_tiempos.txt`). `numba_threads_per_worker=2` es fijo en `run_multifidelity_fit`, `run_single_fidelity_fit`, `ParallelJacobianEvaluator` y la CLI.
- Con 2 trabajadores × 2 hilos en 2 núcleos, 6 evaluaciones tardan **117.4 s**; con 2 × 1 tardan **0.21 s**.
- `fit --workers 2` tarda 70–473 s, frente a 2–4 s con `--workers 1`.
- `test_a04_g5b_cli_fit_parallel_workers_2` excede su límite de 180 s.
- `v1.5.1` se comporta igual (227 s), así que no es una regresión de v1.5.2.

**Hacer:**
- Valor por omisión `numba_threads_per_worker=None`, con este significado: `max(1, núcleos_disponibles // n_workers)`.
  - Los núcleos disponibles salen de `len(os.sched_getaffinity(0))` cuando existe y, si no, de `os.cpu_count()`. Así se respetan la afinidad y los límites de `taskset`/`docker --cpus` que se reflejan en la afinidad.
- Exponer `--numba-threads-per-worker` en la CLI, con valor por omisión automático.
- Si el usuario pide trabajadores × hilos > núcleos disponibles, emitir un `UserWarning` explícito de sobresuscripción.
- Registrar en el manifiesto y en el JSON los trabajadores, los hilos por trabajador y los núcleos disponibles.

**Aceptación:**
- En Linux de 2 núcleos, `fit --workers 2` sobre la traza de `test_a04_g5b` termina en menos de 30 s y produce el mismo `fit_report.json` que con `--workers 1`, salvo los tiempos (parámetros iguales a 1e-8 relativo).
- La prueba `test_a04_g5b` pasa en Linux de 2 núcleos en dos corridas consecutivas de la suite completa.
- Prueba nueva: con 2 trabajadores y 4 hilos pedidos en una máquina de 2 núcleos se emite el aviso de sobresuscripción.
- A9 sigue en verde, con su cota física de H4.

### I2 — Umbral DW con ruido correlacionado (prioridad baja; nota)

**Hallazgo** (`simavfit_h1_h3.csv`, caso informativo). El umbral reduce $N_{\text{eff}}$ por la inflación de autocorrelación **además** de preblanquear los residuos con ρ del pretrigger. Con AR(1) τ = 2 ns, el umbral baja a 1.18 (frente a 1.79 con ruido blanco). En E2 5 % con línea base **constante explícita** y ruido AR(1), DW = 1.91 no avisa aunque α−η tiene z = 3.1.

**Hacer** (una de las dos):
- **(a)** Calcular el umbral con $N_{\text{fit}}$ cuando los residuos ya están preblanqueados, porque el preblanqueo elimina la correlación.
- **(b)** Mantener el umbral actual y documentar en el reporte (`dw_threshold_basis`) y en el README que con ruido correlacionado la prueba de DW es conservadora.

**Aceptación:**
- Si se elige (a): 0–2/20 falsos positivos con AR(1) (semillas 500–519, flujo por omisión), y el aviso **sí** aparece en el caso informativo de A06.
- Si se elige (b): el JSON lleva el campo nuevo y el README la nota.

### I3 — Cierre

- `python -m pytest -q` en verde en Windows y en Linux (2 núcleos, dos corridas).
- `verify` 9/9.
- `docs/es/Cierre_A06.md` con los números de I1 e I2.
- Etiqueta `v1.5.3-a06` e instaladores `_v1.5.3`.

---

## Fuera de este bloque

**M9** (fixtures reales y trazas del ICF) y el **Bloque E3** pueden empezar **sin esperar** este seguimiento. Mientras I1 no esté publicado, en máquinas de pocos núcleos ejecuta `fit` sin `--workers` (valor automático) o con `--workers 1`.
