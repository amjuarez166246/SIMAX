> *Producto renombrado a **SIMAV_AXISIMETRICO** el 2026-12-04; los nombres de archivo citados en este informe histórico corresponden a la estructura previa al renombrado. English version: [docs/SIMAV3D_AUDIT_REPORT_2026-12-04.md](../SIMAV3D_AUDIT_REPORT_2026-12-04.md).*

# Simav 3D — Auditoría Técnica Independiente

**Fecha:** 2026-12-04 · **Alcance:** repositorio completo (`shared/`, `cpu_version/`, `gpu_version/`, `gui/`, `tests/`, `docs/`, `packaging/`, `simav3d.py`, `deurquijo2007.pdf`, `verification_results/`) · **Artículo de referencia:** J. de Urquijo, A. M. Juárez, J. C. Rodríguez-Luna, J. S. Ramos-Salas, *IEEE Trans. Plasma Sci.* 35(5), 1204–1209 (2007).

**Metodología de la auditoría.** Se revisó cada archivo fuente línea por línea. Cada afirmación numérica siguiente fue medida ejecutando el código (Numba 0.68.1, NumPy 2.5.3, SciPy 1.18.1, TensorFlow-CPU 2.22.0, Python 3.13, 2 núcleos CPU) o comparándolo con referencias escritas para esta auditoría sin compartir código con el proyecto: un solucionador 1D MUSCL/SSPRK2 de deriva-reacción, un solucionador 2D cartesiano (x, y) de difusión, un solucionador iónico 1D de volúmenes finitos con condición de frontera seleccionable en el ánodo y soluciones manufacturadas de Poisson. Los resultados numéricos brutos residen en `verification_results/audit_2026-12-04/`; el oráculo independiente 1D es `verification_results/audit_2026-12-04/independent_reference_1d.py`.

---

## 1. Dictamen ejecutivo

**Calificación global: Requiere revisiones mayores** — aunque los problemas están bien localizados y el núcleo numérico es sólido.

* **Sólido y validado:** el motor de cómputo (backend) Numba CPU en régimen de Townsend sin carga espacial y con excitación axial en cátodo. Reproduce las Figs. 1, 2, 4, 5, 6 y 9(b) de de Urquijo (2007) y resuelve correctamente las ecuaciones planteadas para la Fig. 8 (la §3.5 explica por qué no coincide con la forma publicada); es conservativo y preserva la positividad en los parámetros del artículo; la corriente inducida (Sato / Shockley–Ramo), el filtro RC, las normalizaciones de la fuente láser, la reducción de cuerda de Bessel y ambos solucionadores de Poisson coinciden hasta el error de redondeo o convergen al orden esperado.
* **Correcciones obligatorias antes de ajustar datos del ICF-UNAM o publicar:**
  1. **C1** — el motor de cómputo TF-XLA (`tf_xla_cpu`, `tf_xla_gpu`) diverge hasta ~10²⁷⁶ A y `NaN` siempre que la difusión electrónica es distinta de cero y la corrida entra en la fase iónica.
  2. **M1** — activar el sumidero de Robin duplica el conteo de la retrodifusión en el cátodo. La carga recolectada cae de 0.644 N₀ a 0.397 N₀.
  3. **M2** — el motor TF-XLA no resuelve el mismo modelo que Numba cuando la carga espacial está activa: carece de difusión cruzada D_rz, usa una rotación distinta del tensor y resuelve Poisson una vez por paso en lugar de por etapa RK.
  4. **M3** — la interfaz de línea de comandos sobrescribe silenciosamente la malla de cualquier preset o archivo JSON con 32 × 256 celdas.
  5. **M4** — la condición de frontera del ánodo para iones positivos estaba fijada a flujo nulo. Cambiarla a absorbente modifica la corriente de la Fig. 5 en 7.3 % RMS, y la referencia analítica de la Fig. 5 estaba mal descrita.
  6. **M6** — las referencias analíticas usadas en la verificación correspondían al modelo de deriva estándar y no al modelo acoplado al flujo verificado; además, la Ec. (1) impresa en el artículo contiene un error tipográfico de signo (§3.7).
  7. **M9** — las tablas de parámetros de enjambre de gases no incluyen referencia por punto ni versión, por lo que aún no respaldan un ajuste cuantitativo a datos experimentales.

| Uso | Calificación |
|---|---|
| Numba CPU, cátodo axial, sin carga espacial (casos del artículo de 2007) | Listo con revisiones menores (aplicar P1–P4, P6) |
| Láser de volumen transversal / híbrido, sin carga espacial | Listo con revisiones menores (reducción 3D→2D verificada a 0.64 %) |
| Cualquier corrida TF-XLA / GPU / barrido por lotes | Revisiones mayores (C1, M2, M5) |
| Corridas con carga espacial (cualquier motor de cómputo) | Revisiones mayores (M2; ruta Numba sin validación cruzada) |
| Ajuste de formas de onda experimentales con `thomson_loeb` + sumidero Robin o tablas de gases | Revisiones mayores (M1, M9) |

---

## 2. Hallazgos clasificados por severidad

Los números de línea corresponden al estado del repositorio en la línea base `f314eb0` (2026-12-04).

### CRÍTICO

| ID | Ubicación | Causa raíz | Impacto medido | Corrección |
|---|---|---|---|---|
| **C1** | `cpu_version/tf_xla_solver.py:543-560` | Al activarse `ionic_phase = True`, el ciclo sigue llamando el paso completo acoplado (`_step_uniform_xla`, incluyendo electrones) con el paso de tiempo iónico `dt_i_base`, ~300× por encima del límite CFL electrónico y muy superior al límite explícito de difusión para D_L,e. A diferencia de Numba (`solver.py:449-451`), `ne` nunca se pone en cero, amplificando residuos electrónicos de 10⁻²⁵⁰ en cada paso. | Preset Fig. 4 + `DL_e = 1e4 cm²/s`, `tf_xla_cpu`: max \|I_e\| tras 1 µs = **1.5 × 10²⁷⁶ A**, `I_sato` no finito. Numba en el mismo caso: 0. Con D_L,e = 0 permanece estable (RMS relativo TF vs Numba 2.8 × 10⁻⁵). | En la fase iónica fijar `ne = tf.zeros_like(ne)` e invocar un paso XLA solo de iones (omitiendo transporte y reacciones electrónicas), igual que Numba. Verificar finitud en cada muestra y lanzar excepción ante el primer valor no finito. |

### MAYORES

| ID | Ubicación | Causa raíz | Impacto | Corrección |
|---|---|---|---|---|
| **M1** | `shared/cathode.py:301-303`, `cpu_version/tf_xla_solver.py:339-344`, `shared/config.py:87-90` | El sumidero de Robin −¼ v_th (1−R_c) n_e(0⁺) solo se aplica cuando `back_diffusion_model != "ideal"`, es decir, cuando P_esc < 1 ya reduce el flujo inyectado. Ambos representan la misma pérdida por retrodifusión y la duplican. Además faltaba la tasa ¼ v_th (1−R_c)/Δz₀ en `_compute_dt`. | Electrones recolectados / N₀ (α = η = 0, pulso de 5 ns, d = 2 cm): ideal 1.0000; Thomson–Loeb 0.6442 (= P_esc); Thomson–Loeb + Robin **0.3969** (independiente del número de Courant: 0.39690 en CFL 0.4 y 0.05). Caso tipo Ar (v_e = 1.8 × 10⁶ cm/s, D_L = 2 × 10⁵ cm²/s): P_esc = 0.207; añadir el sumidero reduce a **0.038 N₀** (pérdida adicional de 5.3×). | Hacer mutuamente excluyentes los modelos: `back_diffusion_model ∈ {"ideal", "thomson_loeb", "robin"}`, donde `"robin"` fija P_esc = 1 y activa el sumidero. Rechazar `thomson_loeb + enable_robin_sink` en `validate()`. Incluir `0.25*v_th*(1-R_c)/dz_arr[0]` en `_compute_dt`. |
| **M2** | `cpu_version/tf_xla_solver.py:120-203, 559-624` | Diferencias entre TF-XLA y Numba con carga espacial: (a) sin términos cruzados D_rz; (b) solo se rotaba D de electrones y no en modo `field_dependent_table`; (c) relleno desalineado de `Er_c` en caras z; (d) Poisson resuelto una vez por paso en vez de por etapa RK; (e) `ssprk3` y `poisson_update_interval` ignorados silenciosamente; (f) uso de `grid.dz` medio en vez de `grid.min_dz`. | SF6 50 Torr, 361 Td, N₀ = 3 × 10⁸, 24 × 128, carga espacial fuerte (pico ΔE/E₀ = 0.62): modo `fixed_coefficients` RMS relativo TF vs Numba **0.42 %**; modo `field_dependent_table` **30 % RMS, +44 % corriente pico**. | Portar la construcción del tensor en caras (`build_anisotropic_tensor_faces`) y los términos D_rz a TF. Resolver Poisson por etapa RK, respetar `ssprk3` y `poisson_update_interval`, usar `min_dz` y añadir prueba de aceptación de paridad con carga espacial (P5). |
| **M3** | `simav3d.py:139-140, 62-68` | `--nr` y `--nz` tenían valores por defecto (32, 256), sobrescribiendo la malla de todo `--preset` y `--config`. | `run --preset deUrquijo2007_Fig4_IonDrift` ejecutaba 32 × 256 en lugar de 16 × 200; un JSON exportado de la GUI no se reproducía desde el CLI. | Establecer `default=None` para `--nr`/`--nz` y sobrescribir la malla solo cuando el usuario los indique. |
| **M4** | `cpu_version/numba_kernels.py:186-188`, `cpu_version/tf_xla_solver.py:172-174`, `shared/analytical.py:236-289`, `shared/verification.py:235-246` | La frontera del ánodo para iones positivos era fija a flujo nulo. La referencia analítica de la Fig. 5 omitía el término D·n(d) de la integral de Sato y tenía comentarios contradictorios; la máscara `t > 500 ns` ocultaba el error inicial. | Referencias 1D de volúmenes finitos independientes (N = 2000) para la Fig. 5: analítica vs flujo nulo 0.13 % RMS para t > 0.5 µs, pero I(0⁺) **5.9 % abajo**; flujo nulo vs ánodo absorbente difieren en **7.3 % RMS**. | Añadir `MeshConfig.positive_ion_anode_bc ∈ {"absorbing", "zero_flux"}` (absorbente por defecto tras decisión del grupo) y sustituir la referencia por una solución 1D FV convergida verificada desde t = 0. |
| **M5** | `gpu_version/batch_sweep.py:55-63, 154-194, 212-221` | El motor de barrido por lotes ignoraba silenciosamente `space_charge.enabled`, `enable_robin_sink`, refinamiento axial `z_0`, resguardo de positividad de tasas y diferencias de `r_max_cm`, `r_elec_cm`, `beta_stretch`, `flux_scheme` o `reaction_mode`. | Resultados silenciosamente distintos del solucionador individual al usar dichas opciones. | Lanzar `ValueError` para cualquier opción no soportada o parámetros de geometría/esquema inconsistentes entre configuraciones del lote. |
| **M6** | `shared/analytical.py:47-110`, `shared/verification.py:150-163`; Ec. (1) del artículo | (a) La solución de Brambring corresponde a crecimiento (α−η) v_e n_e, mientras que `flux_coupled_2007` usa (α−η)Γ_e y desplaza la velocidad del centroide a v_e + (α−η)D_L. (b) La Ec. (1) impresa en el artículo difiere de la forma conservativa en +2(α−η)D_e ∂ρ_e/∂x; el código implementa la forma conservativa consistente con Ecs. (2)–(4) y (8). (c) La Fig. 3 (tres curvas de D_L) no se verificaba. | RMS vs Brambring (nz = 400 → 800): `flux_coupled` D_L = 10⁴: 2.23 % → 1.67 %; D_L = 5 × 10⁴: 5.06 % → **4.75 %** (no converge a cero). `standard_drift`: 1.20 % → 0.60 % y 1.81 % → 1.18 % (converge). | Verificar cada modo contra su propia referencia (Brambring para `standard_drift`; referencia 1D acoplada al flujo para `flux_coupled_2007`). Documentar el error de signo de la Ec. (1) en el manual y agregar presets de la Fig. 3 para D_L = 0 y 2 × 10³. |
| **M7** | `requirements-*.txt`, `environment-*.yml`, `pyproject.toml`, `Dockerfile.gpu:13-14`, `shared/verification.py:391`, `tests/` | Dependencias sin fijar (`>=`), conflicto potencial de NumPy en `Dockerfile.gpu` con TF 2.18, uso de `np.trapezoid` incompatible con NumPy 1.26 y fallo de `pytest` sin `PYTHONPATH=.`. | Resultados no reproducibles bit a bit; 5 errores de recolección sin `PYTHONPATH=.` (con `PYTHONPATH=.`, 19/19 pasaron en 541 s). | Generar lockfiles por edición, fijar versiones núcleo, añadir `pythonpath = ["."]` en `pyproject.toml`, fijar NumPy `<2.1` en `Dockerfile.gpu` y guardar manifiesto de corrida (E5). |
| **M8** | `shared/verification.py` | Brechas de cobertura: faltaban Figs. 3, 8 y 9(b); la verificación de Poisson era un autorresiduo; TF no se probaba con carga espacial ni con D_L,e > 0 en fase iónica. | Ninguno de C1, M1, M2, M4 o M6 era detectado por la suite original de 19 pruebas. | Agregar pruebas P5 y P6 (Figs. 3/8/9(b) con oráculo 1D, solución manufacturada de Poisson con orden ≥ 1.8, TF en fase iónica con D_L,e > 0, viaje redondo de CLI). |
| **M9** | `shared/swarm_presets.py:92-149` | Las cuatro tablas (SF6, N2, CO2, Ar) no citan fuente por punto ni versión; `evaluate_si` recortaba E/N al rango tabulado sin advertencia. | Cualquier ajuste o corrida con tabla dependiente del campo hereda incertidumbres no cuantificadas. | Marcar `source="unverified"`, advertir cuando E/N salga del rango tabulado y reemplazar más adelante con tablas de fuente citada y versionada (p. ej. LXCat) elegidas por el grupo. |

### MENORES (m1–m14) Y MEJORAS (E1–E5)

| ID | Ubicación | Resumen del hallazgo y corrección |
|---|---|---|
| m1 | `shared/config.py:112` | Constante exacta de FWHM de la Ec. (7): **1.154942 T₀** (no 1.15, error de 0.43 %). |
| m2 | `shared/constants.py:78-82`, `shared/cathode.py:252` | Documentar la convención de $\varepsilon_0$ como $k_B T_e$ en `thermal_speed_from_energy` ($\sqrt{8 e \varepsilon_0/(\pi m_e)}$) y hacer explícita $v_{\text{inj}}$ en $P_{\text{esc}}$ (cociente 1.2247 frente a energía media). |
| m3 | `shared/cathode.py:109-152` | Promediado por celda mediante cuadratura de Gauss–Legendre (elimina sesgo de −0.32 % en la fracción dentro de $R_{\text{elec}}$) y escalamiento espacial por orden multifotónico $m = 2$ ($\exp(-8 m \dots / D^2)$ con `i0e(4 m r^2 / D^2)`). |
| m4 | `shared/grid.py:186-196` | Reemplazar el salto radial de 3.2× en `r_core` por estiramiento geométrico suave con `stretch_ratio_max < 1.3`. |
| m5 | `shared/cathode.py:174-176`, `shared/grid.py:161-162` | En modo equivalente 1D (`nr = 1`), asignar peso de colector igual a 1 (evita el escalamiento artificial $(R_{\text{elec}}/R_{\max})^2 = 0.6400$). |
| m6 | `cpu_version/solver.py:356-388` | Incluir la tasa del sumidero Robin y el término mixto $|D_{rz}|/(\Delta r \Delta z)$ en `_compute_dt`. |
| m7 | `shared/config.py:312` | Eliminar la bandera sin uso `use_imex_reactions` (conservando compatibilidad al leer JSON antiguos). |
| m8 | `cpu_version/numba_kernels.py:64-88` | Orden medido de MUSCL en malla $z_0$ refinada: **1.83** frente a 1.76 uniforme; conservar. |
| m9 | `shared/config.py:173-281` | Añadir `SwarmConfig.validate()` e invocarlo desde `SimulationConfig.validate()`. |
| m10 | `gui/app.py:483-532` | Construir `live_cfg` con `copy.deepcopy(cfg)`, fijar `index=` de selectores desde `cfg`, restringir superposición analítica a `axial_cathode` / `standard_drift` y exponer los tres modelos mutuamente excluyentes de retrodifusión. |
| m11 | `packaging/installer_gui.py` | Resolver el Escritorio vía `[Environment]::GetFolderPath('Desktop')`, pasar rutas por variables de entorno sin interpolación entre comillas simples, rechazar carpetas no vacías ajenas al instalador y restringir Python a versiones probadas. |
| m12 | `cpu_version/solver.py` vs `tf_xla_solver.py` | Unificar ambos motores de cómputo al promedio exacto por paso mediante CDF del pulso láser. |
| m13 | `shared/verification.py:48-84` | Corregir `_extract_drift_velocity_midpoints` para aplicar consistentemente los puntos medios de subida y bajada en los tres pulsos de la Fig. 1 (Dirac, 5 ns y 15 ns). |
| m14 | `shared/circuit.py:381-399`, Manual Teo. 1.1 | Declarar explícitamente la hipótesis de electrodo colector con anillo de guarda en el manual. |
| E1–E5 | `solver.py`, `tf_xla_solver.py`, `shared/reference_1d.py`, `shared/manifest.py` | E1: contabilizar portadores recortados en `metadata`; E2: estimar $\Delta E/E_0$ y advertir arriba de 2 % con carga espacial desactivada; E3: integrar oráculo 1D en `shared/reference_1d.py`; E4: aplicar resguardo de positividad de `rate_e` en la rama multitasa; E5: incrustar manifiesto de corrida en resultados y exportaciones. |

---

## 3. Experimentos independientes de verificación (valores medidos)

Todos los archivos de respaldo residen en `verification_results/audit_2026-12-04/`:
- **Fuente láser, constantes y $P_{\text{esc}}$:** $\int S_r 2\pi r\,dr = 1.0$; error máximo de la identidad de cuerda de Bessel `7.2 × 10⁻¹⁶`; $h\nu(355\text{ nm}) = 3.49251\text{ eV}$ ($1.787111 \times 10^{15}\text{ fotones/mJ}$); $P_{\text{esc}} = 0.6442$ por defecto.
- **Solucionadores de Poisson (solución manufacturada $\phi = J_0(j_{1,1} r/R)\sin(\pi z/d)$):** orden $L_\infty$ de 1.88–1.99 en malla uniforme y $z_0$ refinada; diferencia CPU vs TF $\le 1.8 \times 10^{-12}$.
- **Orden de precisión de transporte:** MUSCL axial 1.76 (uniforme) / 1.83 ($z_0$ refinada); SG axial 1.98–1.99; difusión radial pura 2.01 ($L_1$) / 1.99 ($L_\infty$).
- **Reducción 3D→2D para láser transversal:** diferencia máxima relativa 2D vs 3D cartesiano de **0.64 %** (en $t = 0$: 0.7975 vs 0.7999, −0.32 % por muestreo puntual, corregido en m3a).
- **Figs. 6, 8 y 9(b) frente al oráculo independiente 1D:** Fig. 6: **0.225 %**; Fig. 9(b): **1.50 %** ($N_z = 200$) → **0.55 %** ($N_z = 400$), reproduciendo los 4 rasgos publicados (pico $I_{\text{tot}} / I_p$: 1.79 vs ≈1.80; tiempo de pico: 2.5 µs vs ≈2.6 µs; semicaída de $I_p$: 37.3 µs vs ≈37 µs); Fig. 8: Simav y el oráculo 1D coinciden a **1.49 %**, pero ninguno reproduce la meseta plana de la figura publicada a partir de los parámetros del pie de figura (**pendiente para los autores:** revisar el archivo de entrada Fortran original de la Fig. 8).
- **Positividad y recorte:** 0 portadores recortados y 0 celdas con tasa de ionización negativa en las Figs. 2 y 3.
- **Circuito RC y corriente de Sato:** error en respuesta escalón `4.2 × 10⁻¹⁶`; balance de carga `−1.5 × 10⁻⁴` (escalón) y `−4.8 × 10⁻⁵` (Fig. 1a); $\tau_{RC} = 0.861\text{ ns}$ para $R = 50\,\Omega$, $C_{\text{stray}} = 15\text{ pF}$, $R_{\text{elec}} = 4\text{ cm}$, $d = 2\text{ cm}$.

---

## 4. Plan de correcciones priorizado (P1–P8) y elementos verificados correctos

Todas las correcciones P1–P8 y el seguimiento de M9 fueron implementados y verificados en la Fase A de `docs/AUDIT_PROGRESS.md` (etiqueta `v1.1-audit-fixes`), conservando intactos todos los componentes verificados correctos en la Sección 5 del informe original (polaridad de electrodos, divergencia cilíndrica FV, tensor anisotrópico Numba, neutralidad de carga en reacciones y creación de pares, normalizaciones, integral de Sato, circuito RC, solucionadores de Poisson, subciclado multitasa y aritmética `float64` sin fugas a `float32`).
