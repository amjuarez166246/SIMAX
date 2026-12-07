# 3. Apéndice — Pruebas de autoconsistencia, convergencia y precisión

*Material didáctico de SIMAV_AXISIMETRICO v1.5.0 — Auditoría A04, 7 de diciembre de 2026.*

Este apéndice reúne las pruebas que respaldan el código, con sus resultados numéricos.

**Origen de cada número.** Todos provienen de una de dos fuentes:
- corridas de la Auditoría A04 sobre una copia limpia de `v1.5.0-simav-fit`, guardadas en `verification_results/audit_A04/`;
- archivos de evidencia del repositorio, citados por nombre (`verification_results/verification_report.json`, `verification_results/audit_A03/`).

**Cómo reproducirlo:**
- `python -m pytest -q` (suite completa);
- `python simav_axisimetrico.py verify` (9 casos de literatura);
- los guiones `verification_results/audit_A04/a04_*.py`.

---

## A.1 Nueve casos contra referencias externas

Fuente de los números: `verification_results/verification_report.json` del repositorio (v1.5.0). En A04, la prueba `test_full_literature_verification_suite`, que vuelve a correr los 9 casos, pasó en 538 s (`verification_results/audit_A04/pytest_full_v1.5.0.txt`). La prueba `tests/test_literature_benchmarks.py` exige que los 9 casos pasen y que el orden de Poisson sea ≥ 1.8 en las 6 componentes.

| Caso | Referencia | Métrica | Resultado |
|---|---|---|---|
| Fig. 1 (Dirac, 5 ns, 15 ns) | Raether (1964) y convolución analítica | Error RMS | 0.25 %, 0.88 %, 0.15 % |
| Fig. 1: $v_e$ extraída | $1.25\times10^7$ cm/s | Valor | 1.2516, 1.2493, 1.2428 ×10⁷ cm/s |
| Fig. 2 (difusión electrónica) | Brambring y referencia 1D | Error RMS | 0.56 % (flux_coupled), 0.60 % (standard_drift) |
| Fig. 3 (láser 5 ns + $D_L$) | Referencia 1D acoplada al flujo | Error RMS | 1.21 % ($D_L$=0), 1.27 % (2×10³), 0.40 % (5×10⁴) |
| Fig. 4 (deriva iónica, corte) | Solución analítica | Error RMS | 1.11 % (nz 200), 0.22 % (nz 1000) |
| Fig. 5 (difusión iónica, nz 750) | Volúmenes finitos 1D convergidos | Error RMS | 0.448 % (ánodo absorbente) |
| Figs. 6, 7, 9(a) (desprendimiento) | Analítica y cocientes | Varias | Fig. 6: 0.23 %; Fig. 7: cociente 1.875; Fig. 9(a): 0.549 y 1.258 |
| Figs. 8 y 9(b) | Oráculo 1D independiente | Error RMS | 1.22 % y 1.21 % |
| Difusión radial 2D | Varianza analítica | Error | 0.091 % (MSD 4.404 frente a 4.400 mm²); invariancia D = 4 frente a 8 mm: 2.2×10⁻⁵ |
| Conservación de carga y Poisson MMS | Carga total; solución manufacturada | Error; orden | Carga 5.3×10⁻⁵. Orden φ, $E_z$, $E_r$: 1.82, 1.81, 1.97 (z uniforme) y 1.82, 1.81, 1.97 (z refinada en $z_0$) |

Para la Fig. 5 con las dos condiciones del ánodo, A03 midió 4.48×10⁻³ (absorbente) y 4.85×10⁻³ (flujo cero) frente a la referencia desde $t=0$. La referencia coincide con un cálculo de volúmenes finitos independiente a 2.3×10⁻³ y 1.3×10⁻³ (`verification_results/audit_A03/tarea1_checks_C.csv`).

![Figs. 8 y 9(b)](../verification_results/verify_figs8_9b_oracle.png)

---

## A.2 Paridad entre motores (Numba frente a TensorFlow-XLA)

| Situación | Diferencia relativa | Fuente |
|---|---|---|
| Sin carga espacial, coeficientes fijos | La prueba `test_numba_vs_tf_xla_cpu_parity` pasa en A04 | pytest A04 |
| Carga espacial, coeficientes fijos (N₀ = 3×10⁸, 3×10⁹, 10¹⁰) | Corriente máxima igual a ≤ 10⁻¹⁵ relativo; mismo número de pasos | `audit_A03/r3_casos_borde_carga_espacial.csv` |
| Carga espacial, modo tabla, N₀ = 3×10⁸ y 3×10⁹ | ≤ 3×10⁻¹⁵ | ídem |
| Carga espacial, modo tabla, N₀ = 10¹⁰ | 4.6×10⁻⁴ en la corriente máxima (937 frente a 939 pasos) | ídem |
| Fase iónica con difusión electrónica (falla crítica C1 de A01) | `test_p1_tf_xla_ionic_phase_with_electron_diffusion` pasa | pytest A04 |
| Modo tabla con Poisson cada k > 1 pasos | Rechazado en ambos motores (`ValueError`) | `audit_A03/tarea1_checks_B.csv` |

---

## A.3 Carga espacial fuerte y convergencia en Δt

Caso de SF₆ en malla 24×128, `poisson_update_interval = 1` (`verification_results/audit_A03/`).

| N₀ | Modo | ΔE/E₀ máximo | Δ RMS de la corriente, CFL 0.4 frente a 0.1 | Celdas fuera de tabla |
|---|---|---|---|---|
| 3×10⁸ | fijo | 0.80 | 0.23 % | — |
| 3×10⁹ | fijo | 6.28 | 0.43 % | — |
| 10¹⁰ | fijo | 20.07 | 0.36 % | — |
| 3×10⁸ | tabla | 0.78 | 1.79 % | 0.07 % |
| 3×10⁹ | tabla | 5.81 | 1.25 % | 0.59 % |
| 10¹⁰ | tabla | 19.34 | 1.36 % | 3.5 % |

Las 12 combinaciones (dos modos, tres N₀, dos motores) terminaron con valores finitos.

Desde la v1.4.0, la prueba `test_a03_f4_fixed_coefficients_validity_warning_both_backends` verifica que con N₀ = 3×10⁹ se emite el aviso de validez y con 3×10⁷ no. La prueba pasa en A04.

![Distorsión de campo](figuras/fig06_carga_espacial_distorsion.png)

---

## A.4 LXCat v2

Fuente: `verification_results/audit_A04/lxcat_v2_casos_borde.csv`, salvo donde se indica.

| Prueba | Resultado |
|---|---|
| 6 lectores con textos que imitan cada formato (pytest `test_e1_1_all_six_format_readers_exact_to_1e12`) | Pasa en A04 |
| 6 lectores con archivos reales exportados | `xfail`: faltan los archivos del grupo |
| Los 8 casos de formato de A03 con el lector genérico | 3 importados con error ≤ 3×10⁻¹⁶, 5 rechazados con mensaje; 0 importaciones falsas |
| `read_lxcat_swarm_legacy` con bloques LXCat | Exacto (≤ 3×10⁻¹⁶) |
| PCHIP log-log, α/N de 100 a 600 Td (4 órdenes de magnitud) | Error máximo entre nodos 0.22 % |
| Misma columna con un cero en 100 Td | Cambia a interpolación lineal en $y$: error 15 % entre 150 y 200 Td |
| Conversión PT→SST→PT y bulk→flux→bulk | Ida y vuelta: 4×10⁻⁷ (Fig. 1(b)), 4×10⁻⁵ (net = 50 cm⁻¹), 1×10⁻⁴ (captura dominante); 15 % en W al 95 % del límite $W^2 = 4D_L\nu$ |
| Solución estacionaria exacta (pytest `test_e1_1_convert_bulk_flux_and_pt_sst_exact_continuity`) | Pasa (< 10⁻¹²) |
| Monotonía de PCHIP con 500 puntos (pytest `test_e1_1_gas_pack_v2_union_grid_pchip_monotone_and_v1_compat`) | Pasa |
| δ/N y σ/N dependientes de E/N en una corrida de modo tabla | Sin efecto: diferencia de corriente 0 |

![Conversión bulk/flux y PT/SST](figuras/fig07_bulk_flux_pt_sst.png)

---

## A.5 SIMAV-Fit

### Criterios de aceptación A1–A10 (`tests/test_simav_fit.py`)

Resultado en la corrida de A04 (Linux, 2 núcleos): A1–A8 y A10 pasan; **A9 falla** porque los procesos de trabajo se crean con `fork` después de que Numba cargó GNU OpenMP. Con el método `spawn` (el de Windows) A9 pasa con aceleración de 2.69×, y con `NUMBA_THREADING_LAYER=workqueue` pasa con 3.31× (`pytest_reruns_A04.txt`). Que ambas cifras superen los 2 núcleos indica que la referencia serial de la prueba incluye costos que la paralela no tiene (hallazgo M12 de A04). Las cifras detalladas de cada criterio que reporta Antigravity están en `docs/es/Cierre_A03.md`, sección 4. Por ejemplo, A3: cobertura de 55–75 % en tres regímenes; A9: aceleración de 4.14× con 5 procesos en 4 núcleos lógicos.

### Cobertura con el flujo que usaría el grupo (A04)

20 semillas por régimen, datos sintéticos de la Fig. 1(b) con ruido de 1 % del pico (`simavfit_cobertura.csv`):

| Régimen | $v_e$ | α−η | $D_L$ | Aviso DW |
|---|---|---|---|---|
| Como en A3 (malla del modelo, σ dada, sin línea base) | 75 % | 65 % | 75 % | 0 % |
| Malla de osciloscopio de 4 GS/s, σ dada | 55 % | 55 % | 85 % | 0 % |
| Malla de osciloscopio, flujo por omisión de la CLI | 60 % | 65 % | 85 % | 0 % |
| Ídem con ruido AR(1), τ = 2 ns | 75 % | 55 % | 90 % | **100 %** |

Con 20 semillas el error de cada cobertura es de unos ±11 puntos. Cambiar el paso del Jacobiano de 10⁻³ a 10⁻⁵ modifica σ en menos de 2 % (`simavfit_paso_jacobiano.csv`).

### Casos borde (`simavfit_casos_borde.csv`)

| Caso | $v_e$ | α−η | $D_L$ | Diagnóstico del código |
|---|---|---|---|---|
| Referencia: pretrigger, ruido blanco 1 % | −0.05 % | −0.5 % | −1.1 % | — |
| t₀ = +8 ns, límites ±5 ns | −1.9 % | +1.9 % | +0.9 % | t₀ en el límite; DW = 0.67 |
| t₀ = +8 ns, límites ±30 ns | +0.07 % | +0.1 % | +0.9 % | Correcto (t₀ = 8.14 ns) |
| Deriva de línea base de 2 % | +0.03 % | +2.5 % | +4.1 % | **Ninguno** (DW = 1.81) |
| Saturación al 90 % | −0.1 % | −4.8 % | +17 % | DW = 0.77 (sin identificar la causa) |
| α < η (net = −1.5 cm⁻¹) | +0.6 % | −0.4 % | +13 % | La verificación de malla 200→400 avisa (+46 %) |
| Sin pretrigger, AR(1) | −0.02 % | +0.9 % | +3.8 % | σ estimada = 0.45 de la real |

![Casos borde](figuras/fig08_simavfit_casos_borde.png)

### Convergencia de $D_L$ con la malla y esquema de flujo

**Prueba exacta.** Deriva y difusión pura, pulso de Dirac, ánodo absorbente, comparación con la solución por imágenes (`difusion_numerica_esquemas.csv`):

| nz (Pe de celda) | 200 (12.5) | 400 (6.25) | 800 (3.1) | 1600 (1.56) | 3200 (0.78) | 6400 (0.39) |
|---|---|---|---|---|---|---|
| $D_{\text{ef}}/D$, `sg_muscl` (por omisión) | 1.361 | 1.061 | 1.008 | 1.197 | 1.051 | 1.014 |
| $D_{\text{ef}}/D$, `muscl_koren` | 1.361 | 1.061 | 1.008 | 1.002 | 1.0008 | 1.0008 |
| $D_{\text{ef}}/D$, Scharfetter–Gummel puro | — | 3.152 | 1.710 | 1.197 | 1.051 | 1.014 |

**Efecto en el ajuste.** Ajuste de $D_L$ con datos generados en 1×3200 (`simavfit_malla_y_calibracion.csv`): −30.4 % (1×200), +0.05 % (1×400), +3.0 % (1×800) y −20.4 % (1×1600). La verificación de malla duplicada del código (800 → 1600) reportó −22.8 %, en acuerdo con esos ajustes directos.

![Difusión numérica](figuras/fig09_difusion_numerica_esquemas.png)

### Propagación de calibraciones (E6)

| Calibración (+1 %) | $v_e$ | α−η | $D_L$ |
|---|---|---|---|
| $d$, propagación lineal | +0.97 % | −1.06 % | −28 % |
| $d$, reajuste no lineal | +1.00 % | −0.99 % | +2.0 % |
| $p$ y $T$ | 0 | 0 | 0 (con coeficientes absolutos el modelo no depende de ellos) |
| $\tau_{RC}$ +0.2 ns | +0.13 % | −0.09 % | −4.9 % |

---

## A.6 Trazabilidad y empaquetado

| Prueba | Resultado | Fuente |
|---|---|---|
| Payload de los instaladores frente a `git archive v1.5.0-simav-fit` | 113 de 113 archivos idénticos byte a byte, en CPU y GPU | `instaladores_v1.5.0.txt` |
| SHA-256 por archivo en `installer_build_meta.json` | 113 de 113 correctos | ídem |
| `git_dirty` y versión | `false` y `1.5.0` | ídem |
| Versión única (`test_a03_f1_git_archive_payload_and_single_version`) | Pasa en una copia limpia. En la carpeta del usuario habría fallado: `shared/__init__.py` decía 1.4.1 hasta que A04 lo restauró | pytest A04; `deriva_shared_init_version_1.4.1.diff` |
| Manifiesto con `gas_table_used` y `content_sha256` (F3) | Pasa | pytest A04 |
