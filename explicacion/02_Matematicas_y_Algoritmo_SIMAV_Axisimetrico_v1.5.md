# 2. Matemáticas y algoritmo de SIMAV_AXISIMETRICO v1.5.0

*Material didáctico — Grupo de Física de Enjambres, ICF-UNAM. Diciembre de 2026.*

Este documento describe, concepto por concepto, lo que hace el código de la versión `1.5.0` (etiqueta `v1.5.0-simav-fit`, commit `d93bd18`).

- Cada sección indica el archivo y la función donde está implementado lo que describe.
- La física de fondo está en `01_Principios_Fisicos_Descargas_Townsend.md`.
- Las pruebas que respaldan cada componente están en `03_Apendice_Pruebas_Autoconsistencia_y_Precision.md`.
- Las limitaciones que encontró la Auditoría A04 se marcan con **[A04]**.

---

## 2.1 Sistema de ecuaciones en $(r, z, t)$

### Ecuaciones de continuidad

Con simetría azimutal ($\partial_\theta = 0$), cada especie $k \in \{e, \nu, ns, p\}$ cumple una ecuación de continuidad en forma conservativa (`cpu_version/solver.py`, `cpu_version/numba_kernels.py`):

$$
\frac{\partial n_k}{\partial t} + \frac{1}{r}\frac{\partial (r\,\Gamma_{k,r})}{\partial r} + \frac{\partial \Gamma_{k,z}}{\partial z} = S_k^{\text{react}} + S_k^{\text{vol}}(r,z,t),
\qquad
\boldsymbol\Gamma_k = \mathbf v_k\,n_k - \mathbf D_k\,\nabla n_k .
$$

La velocidad de cada especie es $\mathbf v_k = \operatorname{sgn}(q_k)\,\mu_k \mathbf E$, con el cátodo a tierra en $z=0$ y el ánodo a $V>0$ en $z=d$. Por eso los electrones y los iones negativos derivan hacia $+z$, y los iones positivos hacia $-z$.

### Tensor de difusión

El tensor de difusión se orienta con el campo local $\hat{\mathbf e} = \mathbf E/|\mathbf E|$:

$$
\mathbf D_k = D_{T,k}\mathbf I + (D_{L,k}-D_{T,k})\,\hat{\mathbf e}\hat{\mathbf e}^{\mathsf T}
\;\Rightarrow\;
D_{zz} = D_T + (D_L - D_T)\,\hat e_z^2,\quad
D_{rr} = D_T + (D_L - D_T)\,\hat e_r^2,\quad
D_{rz} = (D_L - D_T)\,\hat e_r \hat e_z .
$$

Con campo uniforme ($E_r = 0$), $D_{rz} = 0$ y el tensor es diagonal. El término cruzado $D_{rz}$ solo aparece con carga espacial. Se evalúa en las caras de las celdas (`Drz_*_zf`, `Drz_*_rf`) y entra también en el límite del paso de tiempo (sección 2.3).

### Términos de reacción: dos formulaciones

Se elige con `SwarmConfig.reaction_mode`.

**1. `flux_coupled_2007`** (por omisión; de Urquijo et al. 2007, Ecs. 1–4). Las reacciones ocurren en proporción al **flujo** en la dirección de deriva, $\Gamma_{k,\parallel} = \boldsymbol\Gamma_k\cdot(-\hat{\mathbf e})$:

$$
\begin{aligned}
S_e &= (\alpha-\eta)\,\Gamma_{e,\parallel} + \delta\,\Gamma_{\nu,\parallel}, &
S_\nu &= \eta\,\Gamma_{e,\parallel} - (\delta+\sigma)\,\Gamma_{\nu,\parallel},\\
S_{ns} &= \sigma\,\Gamma_{\nu,\parallel}, &
S_p &= \alpha\,\Gamma_{e,\parallel}.
\end{aligned}
$$

La Ec. (1) impresa en el artículo de 2007 tiene un error de signo. El código usa la forma conservativa, que es coherente con las Ecs. (2)–(4) y (8) del artículo. En esa forma el centroide electrónico avanza a $v_e + (\alpha-\eta)D_L$; es la relación bulk–flux de la sección 1.8.

**2. `standard_drift`.** Sustituye $\Gamma_{k,\parallel}$ por $|\mathbf v_k|\,n_k$ (forma clásica de deriva y reacción).

En el código, la tasa de los electrones usa el promedio de los flujos axiales en las dos caras de la celda. Un flujo negativo (contracorriente por difusión) en una celda vacía se anula para evitar fuentes negativas (`rate_e = np.where((rate<0) & (ne<=0), 0, rate)`).

### Fuente en volumen

En los modos transversal e híbrido se inyectan pares electrón–ion positivo en cantidades iguales:

$$
S_e^{\text{vol}} = S_p^{\text{vol}} = N_0\,S_{rz}(r,z)\,S_t(t),
$$

lo que conserva la neutralidad de carga local.

### Condiciones de frontera

| Frontera | Electrones e iones negativos | Iones positivos |
|---|---|---|
| Cátodo, $z=0$ | Flujo de entrada $\Gamma_{e,z} = N_0 S_r(r) S_t(t) P_{\text{esc}} + \gamma_i\lvert\Gamma_{p,z}\rvert - [\text{Robin}]$ (ver 01, sección 1.4); los iones negativos tienen flujo nulo | Absorción (salen por deriva) |
| Ánodo, $z=d$ | Absorción | `positive_ion_anode_bc`: `absorbing` ($n_p=0$, flujo difusivo saliente $2D_{L,p}n_p/\Delta z$) o `zero_flux` |
| Eje, $r=0$ | Flujo radial nulo (simetría) | Igual |
| Pared, $r=R_{\max}$ | `outer_radial_bc`: `zero_flux` (por omisión) o `absorbing` | Igual |

### Corriente y circuito

La corriente de Sato se calcula con los flujos axiales en las caras, ponderados por el área exacta de cada anillo dentro de $R_{\text{elec}}$ (`shared/circuit.py`):

$$
I_{\text{Sato}} = \frac{e}{d}\sum_{i,j} A_i^{\text{elec}}\,\Delta z_j\,\tfrac12\left[\Gamma_{z,i,j-\frac12}+\Gamma_{z,i,j+\frac12}\right]_{\text{con signo}} .
$$

La corriente medida resulta de $\tau_{RC}\,\dot I_{\text{meas}} + I_{\text{meas}} = I_{\text{Sato}}$. Se integra con un integrador exponencial exacto para entrada lineal por tramos, que es estable para cualquier paso. Con los valores por omisión, $\tau_{RC} = 0.824$ ns y $C_{\text{cámara}} = 1.48$ pF (`explicacion/figuras/registro_figuras.json`).

---

## 2.2 Reducción exacta de 3D a 2D

### Modo axial

La fuente es axisimétrica por construcción: $S_r(r) = \frac{8}{\pi D^2}e^{-8r^2/D^2}$. Se integra exactamente por celda (`shared/laser.py`), de modo que la carga inyectada no depende de la malla ni del diámetro del haz.

### Modo transversal

El haz horizontal a altura $z_0$ se reemplaza por su promedio azimutal:

$$
S_{rz}(r,z) = C_{\text{norm}}\; e^{-4mr^2/D^2}\,I_0\!\left(\tfrac{4mr^2}{D^2}\right)\; e^{-8m(z-z_0)^2/D^2}.
$$

- El factor $e^{-x}I_0(x)$ se evalúa sin desbordamiento con `scipy.special.i0e`.
- El valor por celda se obtiene con cuadratura de Gauss–Legendre de 4 puntos.
- $C_{\text{norm}}$ asegura que la integral de la fuente sea exactamente $N_0$.

La reducción es exacta sin carga espacial: la ecuación es lineal, los coeficientes no dependen de $\theta$ y el campo de ponderación del colector es axisimétrico (demostración en el manual técnico).

Con carga espacial, $\langle n\,\mathbf E\rangle_\theta \neq \bar n\,\bar{\mathbf E}$. El código vigila la distorsión de campo y emite un **aviso de simetría** si supera 2 % en modo transversal o híbrido.

---

## 2.3 Discretización espacial y temporal

### Malla (`shared/grid.py`)

**Radial.** La malla es fina y casi uniforme en el núcleo del haz, $0 \le r \le 1.2D$, donde se colocan `n_core_frac` = 45 % de las celdas. De ahí sigue un estiramiento tipo seno hiperbólico (`beta_stretch` = 2.5) hasta $R_{\max}$, sin salto de espaciamiento en la unión. La razón entre celdas vecinas queda por debajo de 1.3 según el manual.

**Axial.** La malla es uniforme en el modo axial. En los modos transversal e híbrido se refina alrededor de $z_0$:
- región $|z-z_0| \le 1.2D$;
- 40 % de las celdas (`z_core_frac`);
- estiramiento `beta_z_stretch` = 1.8.

### Volúmenes finitos

Cada celda guarda el promedio de $n_k$. Las divergencias se calculan con flujos en las caras, y la forma cilíndrica es $\frac{1}{r}\partial_r(r\Gamma_r)$ con $r$ evaluado en caras y centros.

El esquema conserva la carga: lo que sale de una celda entra a la vecina.

### Flujo en una cara: SG–MUSCL (`_face_flux_1d`, `scheme_id = 0`)

Con número de Péclet de celda $\text{Pe} = v\,\Delta s/D$:

- **Si $D > 0$ y $|\text{Pe}| \le 2$**: flujo de Scharfetter–Gummel (ajuste exponencial), exacto para deriva y difusión constantes entre dos nodos:
$$
\Gamma = \frac{D}{\Delta s}\left[B(-\text{Pe})\,n_m - B(\text{Pe})\,n_p\right],\qquad B(x) = \frac{x}{e^x-1}.
$$
- **En otro caso** (deriva dominante, o $D \to 0$): valor en la cara reconstruido con MUSCL y limitador de Koren (o van Leer con `scheme_id = 2`), más difusión centrada:
$$
\Gamma = v\,n_{\text{cara}}^{\text{MUSCL}} - D\,\frac{n_p - n_m}{\Delta s}.
$$

Esta combinación evita la difusión numérica del esquema upwind de primer orden, que vale aproximadamente $v\Delta z/2$. Por eso el código reproduce el corte abrupto de la corriente iónica de la Fig. 4 de 2007 (apéndice, A.1).

**[A04] Difusión numérica de SG en transitorios.** El flujo SG es exacto para un perfil estacionario entre dos nodos. En un transitorio dominado por deriva, en cambio, agrega una difusión longitudinal aproximada $D_{\text{num}} \approx D\,[\tfrac{\text{Pe}}{2}\coth\tfrac{\text{Pe}}{2} - 1]$, que vale cerca de 20 % de $D$ para $\text{Pe} \approx 1.6$.

Como el esquema híbrido conmuta en $|\text{Pe}| = 2$, el $D_L$ efectivo no converge de forma monótona al refinar la malla. Con deriva y difusión pura, comparado contra la solución exacta, $D_{\text{ef}}/D$ vale:

| Esquema | 800 celdas | 1600 celdas | 3200 celdas |
|---|---|---|---|
| `sg_muscl` | 1.008 | 1.197 | 1.051 |
| `muscl_koren` | 1.008 | 1.002 | 1.0008 |

El esquema `muscl_koren`, que ya está disponible en `NumericsConfig.flux_scheme`, converge de forma monótona (apéndice, A.5).

### Integración en el tiempo

Se usa **SSPRK2** o **SSPRK3** (`time_integrator`), métodos Runge–Kutta que preservan las propiedades de estabilidad del paso de Euler. El paso de tiempo es adaptativo (`_compute_dt`):

$$
\Delta t = \min\!\left(
\frac{\text{CFL}}{\frac{v_z^{\max}}{\Delta z_{\min}} + \frac{v_r^{\max}}{\Delta r_{\min}}},\;
\frac{0.22}{\frac{D_{zz}^{\max}}{\Delta z_{\min}^2} + \frac{D_{rr}^{\max}}{\Delta r_{\min}^2} + \frac{|D_{rz}|^{\max}}{\Delta r_{\min}\Delta z_{\min}}},\;
\frac{0.35}{\max\big[(\alpha+\eta)v_e,\;(\delta+\sigma)v_\nu,\;\tfrac14 v_{\text{th}}(1-R_c)/\Delta z_0\big]}
\right).
$$

- El número CFL por omisión de los casos de referencia es 0.40.
- El último término es el límite de las reacciones. Incluye el sumidero de Robin cuando ese modelo está activo.

Si una etapa produce densidades negativas, se recortan a cero y la carga recortada se acumula en `clipped_carriers`, que queda en los metadatos.

**Límite conocido [A03].** El paso de tiempo no incluye el tiempo de relajación dieléctrica $\varepsilon_0/(e\,n\,\mu)$. Con carga espacial y `poisson_update_interval = 1` no se observó inestabilidad hasta $N_0 = 10^{10}$, y la diferencia entre CFL 0.4 y 0.1 fue de 0.2–1.8 % (apéndice, A.3).

### Fase iónica acelerada y paso multitasa

**Conmutación automática a fase iónica.** Se activa cuando se cumplen todas estas condiciones:
- no hay desprendimiento ($\delta = 0$) ni emisión secundaria;
- $t > 1.25\,t_{\text{tránsito}}$;
- $\max n_e \le 10^{-13}\max n_{\text{iones}}$.

Entonces se ponen a cero los electrones residuales y se integra solo el transporte iónico, con su propio paso, mucho mayor.

**Submuestreo multitasa** (`use_multirate`). Con desprendimiento ($\delta > 0$), sin carga espacial y sin difusión iónica, los iones avanzan un paso por cada $M$ pasos electrónicos, con $M \le$ `max_subcycle_ratio`. Comienza después de $1.5\,t_{\text{tránsito}}$.

---

## 2.4 Poisson 2D y acoplamiento con tablas de gas

### Ecuación

$$
\frac{1}{r}\partial_r(r\,\partial_r\phi) + \partial_z^2\phi = -\frac{e}{\varepsilon_0}\,(n_p - n_e - n_\nu - n_{ns}),
\qquad \phi(r,0) = 0,\; \phi(r,d) = V,\; \partial_r\phi(0,z) = 0 .
$$

### Discretización (`cpu_version/poisson_cpu.py`; `gpu_version/` para TF)

Se usan diferencias de segundo orden en malla estirada.
- **Malla uniforme en $z$**: transformada seno discreta (DST) en $z$ y algoritmo de Thomas por lotes en $r$, con costo $O(N_rN_z\log N_z)$.
- **Malla refinada en $z_0$**: descomposición en modos propios radiales y Thomas en $z$.

El orden observado con soluciones manufacturadas es 1.81–1.97 (apéndice, A.1).

### Acoplamiento

El campo se recalcula en cada etapa Runge–Kutta cuando `poisson_update_interval = 1`. En modo `field_dependent_table` ese valor es obligatorio: `SpaceChargeConfig.validate()` rechaza valores mayores. Con el campo nuevo:

1. Se calcula $E/N$ local en cada celda.
2. **Modo `field_dependent_table`**: se evalúan $\alpha$, $\eta$, $v_e$, $D_L$, $D_T$ y las movilidades iónicas en ese $E/N$ (`GasSwarmTable.evaluate_si`). Las velocidades en las caras usan movilidades promediadas entre celdas vecinas.
3. **Modo `fixed_coefficients`**: los coeficientes no cambian; solo las velocidades siguen al campo local.

### Telemetría y avisos

- Fracción máxima de celdas fuera del rango de la tabla, tiempo fuera de rango, y un único aviso por corrida (R4, desde la Fase D).
- Desde la v1.4.0 (F4):
  - si la distorsión medida supera 10 % en modo de coeficientes fijos, se emite un aviso y se marca `metadata["fixed_coeff_validity_exceeded"] = True`;
  - si más de 1 % de las celdas sale del rango de la tabla, se marca `en_oob_exceeds_1pct`.

### Dos motores con el mismo modelo

`numba_cpu` (Numba, CPU) y `tf_xla_cpu` / `tf_xla_gpu` (TensorFlow XLA) implementan las mismas ecuaciones. La paridad medida está en el apéndice (A.2).

**[A04]** Las columnas $\delta/N(E/N)$, $\sigma/N(E/N)$ y las tablas en función de la presión del gas-pack v2 se guardan y se pueden evaluar, pero el solucionador **no las usa**: los términos de desprendimiento y estabilización siguen tomando los valores escalares de `SwarmConfig`. Las movilidades iónicas $K_0(E/N)$ sí se usan.

---

## 2.5 Subsistema LXCat v2 (`shared/lxcat.py`, `shared/lxcat_readers/`, `shared/lxcat_convert.py`)

### Arquitectura

```
archivo de la fuente ──► lector por formato ──► ParsedSwarmDataset (columnas SwarmColumn, cada una con su malla E/N y procedencia)
                                                         │
                                                         ▼
                                    assemble_gas_pack_v2: malla unión, PCHIP log-log, rangos por columna
                                                         │
                                                         ▼
                        GasSwarmTable + GasProvenance ──► validate_gas_table ──► registro / JSON schema 2.0
                                                         │
                                                         ▼
                      SimulationConfig.validate(): matriz de consistencia (bulk/flux, PT/SST) ⇄ reaction_mode
```

### Lectores

| Lector | Formato |
|---|---|
| `read_lxcat_swarm_legacy` | Bloques `SPECIES`/`PROCESS`/`COLUMNS` |
| `read_lxcat3_json` | JSON de LXCat 3 |
| `read_bolsig_output` | BOLSIG+ con varios bloques; convierte $\mu N$ a $v_e$ |
| `read_lokib_swarm` | LoKI-B (`RedField`, …) |
| `read_magboltz_table` | Tabla transcrita de Magboltz |
| `read_csv_with_map` | CSV con mapa de columnas explícito |

Reglas comunes:
- Las columnas se asignan por cantidad y unidad exactas; no hay coincidencias por subcadena.
- Cada lector convierte a las unidades internas: $\alpha/N$ en $10^{-21}$ m², $N D$ en $10^{24}$ m⁻¹s⁻¹ y $v$ en m/s.
- Hay rangos de cordura física por cantidad.
- Si solo se dispone de una difusión isotrópica, se exige `dt_policy` explícito.

### Ensamblado

Las columnas pueden venir con mallas de $E/N$ distintas. `assemble_gas_pack_v2` construye la unión de las mallas.

- Cada columna se interpola con **PCHIP monótona en log-log**: $\ln y$ frente a $\ln(E/N)$. Así no se crean oscilaciones ni valores negativos.
- Cada columna conserva su rango válido en `column_ranges`.
- En modo verificado, una consulta fuera del rango de una columna es un error.

**[A04]** Si una columna contiene un cero o un valor negativo (por ejemplo, $\alpha/N = 0$ por debajo del umbral), el interpolador cambia a PCHIP lineal en $y$ sobre $\ln(E/N)$ en **toda** la columna. En una columna que varía varios órdenes de magnitud, el error entre nodos sube de 0.2 % a 15 % (apéndice, A.4).

**[A04]** Durante la simulación, la tabla se evalúa con `warn_out_of_range=False`. En modo `unverified`, una consulta fuera del rango de una columna (pero dentro de la malla unión) devuelve el valor de la frontera sin ningún aviso.

### Matriz de consistencia

| Definición de la tabla | Modo compatible |
|---|---|
| bulk + PT | `standard_drift` |
| flux + SST | `flux_coupled_2007` |
| flux + PT | `flux_coupled_2007` (aceptado por el código; ver nota) |
| Mezclada o sin especificar | Ninguno en modo verificado |

Una inconsistencia es un error en modo verificado y un aviso en modo `unverified`. La GUI bloquea el botón **Run** en el primer caso.

**[A04]** La combinación flux + PT se acepta con `flux_coupled_2007`. Es discutible: en esa formulación $\alpha$ multiplica al flujo y corresponde a la definición espacial (SST).

### Conversiones (`lxcat_convert.py`)

- $w = W - (\alpha-\eta)D_L$ y su inversa, a primer orden.
- Exactas:
$$
\alpha_{\text{SST}} = \frac{2\nu}{W+\sqrt{W^2-4D_L\nu}}, \qquad \nu = \alpha_{\text{SST}}W - D_L\alpha_{\text{SST}}^2 .
$$
- Si $W^2 < 4D_L\nu$, el código lanza un error.

### Mezclas

`validate_gas_table` rechaza mezclas cuya fuente electrónica se declare como promedio de gases puros. También exige declarar la especie iónica si se aplica la ley de Blanc.

**[A04]** Una mezcla que no declara su fuente electrónica (cadena vacía) se acepta.

---

## 2.6 Algoritmo inverso SIMAV-Fit (`simav_fit/`)

### Parámetros y transformaciones (`model.py`)

| Parámetro | Transformación | Unidad |
|---|---|---|
| $v_e$ | $\ln$ | cm/s |
| $\alpha-\eta$ (`net`) | lineal | cm⁻¹ |
| $\alpha+\eta$ (`sum`) | $\ln$ | cm⁻¹ |
| $D_L$ | $\ln$ | cm²/s |
| $K_{0,p}$, $K_{0,n}$, $v_p$, $v_n$ | $\ln$ | — |
| $\delta$, $\sigma$, $\delta/N$, $\sigma/N$ | lineal | — |
| $\tau_{RC}$ | $\ln$ | s |

A partir de `net` y `sum` se reconstruyen $\alpha = \tfrac12(\text{sum}+\text{net})$ y $\eta = \tfrac12(\text{sum}-\text{net})$, imponiendo $\text{sum} \ge |\text{net}|$.

**[A04]** Por omisión, `couple_dt_to_dl=True`: el ajuste fija $D_T = D_L$. No afecta la geometría axial con `nr = 1`, pero sí la transversal.

### Modelo directo (`ForwardModel.evaluate`)

1. Copia la configuración base.
2. Aplica los parámetros.
3. Fija la malla de la fidelidad pedida y corre `run_cpu_simulation` (siempre Numba).
4. Aplica el filtro RC con $\tau_{RC}$ fijo o ajustado, y un polo opcional del amplificador.
5. Guarda el resultado en caché, con la clave (parámetros redondeados a $10^{-12}$, fidelidad).

**[A04]** Los avisos del solucionador se suprimen (`warnings.simplefilter("ignore")`). Durante un ajuste con carga espacial, el usuario no ve los avisos de validez F4 ni los de rango de tabla.

### Residuo con proyección variable (`objective.py`)

Para una traza $k$ con datos $y_i$ en tiempos $t_i$, modelo $m(t)$ y pesos $w_i$:

$$
r_i = w_i\,\frac{y_i - A_k\,m(t_i - t_{0,k}) - b_k}{\sqrt{\sigma_k^2 + (f_{\text{rel}}\,A_k m_i)^2}} .
$$

**Proyección variable de $A_k$ y $b_k$.** Para cada vector de parámetros físicos, la amplitud y la línea base se obtienen por mínimos cuadrados lineales ponderados, con un paso de reponderación porque $f_{\text{rel}}$ depende de $A_k$. Así no aumentan la dimensión del problema no lineal.

**Desfase $t_0$.** Se busca con Brent acotado sobre el modelo interpolado, sin simulaciones adicionales. Los límites por omisión son $\pm 5$ ns.

**[A04]** Un desfase mayor que 5 ns queda en el límite y sesga $v_e$ (apéndice, A.5). La CLI no permite cambiar esos límites.

**Otros elementos:**
- **Ruido** (`preprocess.py`): mediana y desviación estándar del pretrigger. Sin pretrigger, $\sigma$ se estima de las diferencias primeras (MAD), lo que supone ruido blanco. Del pretrigger se estima la autocorrelación de orden 1, $\rho_1$.
- **Pesos**: uniformes, o iguales por década de tiempo (`decade_balanced`) para equilibrar las fases electrónica e iónica.
- **Prior de $\tau_{RC}$**: residuo gaussiano adicional $(\tau-\mu_\tau)/\sigma_\tau$ cuando se ajusta $\tau_{RC}$.

### Optimización (`optimize.py`)

Se usa `scipy.optimize.least_squares(method="trf", x_scale="jac")`, región de confianza reflexiva con límites.

**Jacobiano por diferencias hacia adelante.**
- Paso $h_j = 10^{-3}\max(1, |x_j|)$ en el espacio transformado.
- Opcionalmente se calcula en paralelo (`ParallelJacobianEvaluator`), con `ProcessPoolExecutor`, `workers = min(p+1, núcleos//2)` y 2 hilos de Numba por proceso.

**[A04]** Para $\ln v_e \approx 16.3$, ese paso equivale a 1.6 % de $v_e$. A04 comprobó que bajarlo a $10^{-5}$ cambia las incertidumbres en menos de 2 %, así que el paso por omisión es adecuado en este problema.

**Otros elementos:**
- **Semilla analítica** (`estimate_analytical_seed`): $v_e \approx d/T_e$ con los cruces al 50 %, corrigiendo el crecimiento exponencial en el flanco de subida; $(\alpha-\eta) \approx (1/v_e)\,d\ln I/dt$ en la meseta; $D_L$ a partir del ancho de la caída.
- **Arranques múltiples** deterministas (`n_multistart`): perturbaciones de $\pm 0.18$ en log y $\pm 25\%$ en lineal; se conserva el de menor $\chi^2$.

### Dos fidelidades con corrección de defecto (`multifidelity.py`)

1. Ajustar con el modelo barato $m_c$ (por omisión `nr = 1` en geometría axial y `nz` = 200) y obtener $x^{(0)}$.
2. Para $k = 1, \dots, K$ (por omisión $K \le 4$):
   - calcular el defecto $\Delta^{(k)}(t) = m_f(x^{(k-1)}, t) - m_c(x^{(k-1)}, t)$ con el modelo fino $m_f$;
   - amortiguarlo: $\bar\Delta^{(k)} = (1-\lambda)\bar\Delta^{(k-1)} + \lambda\Delta^{(k)}$, con $\lambda = 0.85$ por omisión y $\lambda \in [0.5, 1]$;
   - reajustar con el modelo corregido $m_c(x) + \bar\Delta^{(k)}$ y obtener $x^{(k)}$;
   - detenerse si $\max_j |x^{(k)}_j - x^{(k-1)}_j|/\sigma_j < 0.30$.
3. **Verificación de malla duplicada**:
   - evaluar $x^*$ con la malla de referencia y con $2N_z$;
   - reajustar en una malla barata ($N_z \le 200$) con el defecto (malla duplicada − barata);
   - si $|\Delta D_L| > 1\sigma$, lanzar `MeshInsufficientError("malla insuficiente")`. La GUI no aborta: solo lo informa.

**[A04]** En la prueba de A04, la verificación reportó −22.8 % al pasar de 800 a 1600 celdas. El valor coincide con el ajuste directo con cada malla (+3.0 % y −20.4 % respecto de la verdad), así que el cálculo es correcto. El problema es que con `sg_muscl` el refinamiento cruza la conmutación SG–MUSCL y el resultado empeora (sección 2.3). Con `muscl_koren` la indicación de refinar sí mejora el resultado.

### Incertidumbres (`uncertainty.py`)

$$
\mathrm{Cov}(x) = \frac{\chi^2}{\nu}\,(J^{\mathsf T}J)^{-1}
\quad\text{o, si } \rho_{\text{ef}} \ge 0.15:\quad
\frac{\chi^2}{\nu}\,(J^{\mathsf T}J)^{-1}\,J^{\mathsf T}\Sigma(\rho_{\text{ef}})\,J\,(J^{\mathsf T}J)^{-1},
$$

con $\Sigma_{ij} = \rho^{|i-j|}$ (ruido AR(1)). El producto se calcula en $O(p^2N)$ con dos barridos recursivos, sin construir la matriz $N\times N$. $\rho_{\text{ef}}$ es el máximo entre la autocorrelación del pretrigger y la de los residuos.

En unidades físicas: para parámetros logarítmicos, $\sigma_{\text{fís}} = \text{valor}\times\sigma_x$.

**Propagación de calibraciones** (`propagate_calibration_uncertainties`):
$$
\delta x = -(J^{\mathsf T}J)^{-1}J^{\mathsf T}\left[r(c+\delta c) - r(c)\right]
$$
para $c \in \{\tau_{RC}, d, p, T\}$. Las contribuciones se suman en cuadratura a la incertidumbre estadística.

**[A04]** Con coeficientes absolutos ($v_e$, $\alpha$ en cm⁻¹, $D_L$ en cm²/s), perturbar $p$ o $T$ no cambia el modelo: la incertidumbre propagada es exactamente cero. La incertidumbre de $N$ debe propagarse analíticamente a $E/N$, $\alpha/N$ y $N D_L$ al reportar cantidades reducidas.

### Diagnóstico de Durbin–Watson

$$
\text{DW} = \frac{\sum_i(r_{i+1}-r_i)^2}{\sum_i r_i^2}.
$$

Si $\text{DW} < 1$ se marca residuo sistemático.

**[A04]** Con ruido correlacionado y un modelo perfecto, el aviso aparece en 100 % de los casos (apéndice, A.5). Hay que calcularlo sobre residuos blanqueados.

### Reporte y exportación (`report.py`, `export.py`)

El reporte es un JSON con:
- parámetros ± σ y correlaciones;
- $\chi^2$, DW y la verificación de malla;
- SHA-256 de los datos y opciones;
- figuras.

La exportación produce un gas-pack v2 con estado `experimental_icf_unam`. En modo `standard_drift` se reportan $W$ (bulk) y $\alpha_{\text{PT}}$, además de su conversión a $w$ (flux) y $\alpha_{\text{SST}}$ con `lxcat_convert`.

---

## 2.7 Seudocódigo

### Simulación directa (`run_cpu_simulation`)

```text
ENTRADA: cfg (geometría, láser, gas, circuito, carga espacial, numéricos)
validar cfg (incluye matriz de consistencia de la tabla y pui=1 en modo tabla)
construir malla estirada (r, z); fuente S_r o S_rz; coeficientes por celda
estimar ΔE/E0 con portadores máximos; avisar si > 2 % y no hay Poisson
t ← 0; n_k ← 0; registrar I(0)
MIENTRAS t < t_end:
    SI no hay δ, ni γ_i, t > 1.25·t_tránsito y max n_e ≤ 1e-13·max n_iones:
        n_e ← 0; fase_iónica ← verdadero
    SI carga espacial y (paso mod pui = 0):
        resolver Poisson 2D → E(r,z); E/N local
        SI modo tabla: α, η, v, D, μ_iones ← tabla(E/N local); registrar fracción fuera de rango
        orientar tensor D según Ê; velocidades en caras
    Δt ← min(Δt_CFL, Δt_difusión, Δt_reacción); recortar al siguiente instante de salida
    SI fase_iónica:      paso SSPRK de iones solamente
    SI NO, SI multitasa: M pasos de electrones por cada paso de iones
    SI NO:               paso SSPRK2/3 de las 4 especies:
                         flujos SG–MUSCL en caras → divergencia → fuentes (flux_coupled o standard) → recorte ≥ 0
    t ← t + Δt; acumular I_Sato con flujos en caras sobre r ≤ R_elec
aplicar filtro RC exacto → I_meas, V_meas
avisos posteriores: validez F4 (>10 %), fuera de tabla (>1 %), simetría (modo transversal)
SALIDA: SimulationResult + manifiesto (versión, git, configuración, procedencia de la tabla si se usó)
```

### Ajuste inverso en dos fidelidades (`run_multifidelity_fit`)

```text
ENTRADA: trazas (CSV/NPZ), cfg base, parámetros libres, fidelidades (barata, fina)
PARA cada traza: pretrigger → b0, σ, ρ1; máscara de disparo; resta de blanco; pesos
x0 ← semilla analítica (opcional) o valores de cfg
x ← least_squares_trf( r(x) con modelo barato ), con proyección (A_k, b_k) y t0 por traza
Cov ← χ²/ν · (JᵀJ)⁻¹ [sándwich AR(1) si ρ_ef ≥ 0.15]
SI hay fidelidad fina:
    Δ ← 0
    PARA k = 1..K:
        Δ_nuevo ← m_fino(x) − m_barato(x)   (interpolado en los tiempos de cada traza)
        Δ ← Δ_nuevo si k=1, si no (1−λ)Δ + λΔ_nuevo
        x_nuevo ← least_squares_trf( r(x) con m_barato + Δ )
        SI max|x_nuevo − x|/σ < 0.30: salir
        x ← x_nuevo
propagar calibraciones (τ_RC, d, p, T) si se pidió
verificación: m(2·N_z) frente a m(N_z) → reajuste local → |ΔD_L| ≤ 1σ, si no "malla insuficiente"
SALIDA: parámetros ± σ, correlaciones, DW, χ², verificación de malla, manifiesto, gas-pack exportable
```
