# 1. Principios físicos de las descargas de Townsend pulsadas

*Material didáctico de SIMAV_AXISIMETRICO v1.5.0 — Grupo de Física de Enjambres, ICF-UNAM. Diciembre de 2026.*

Este tutorial explica la física que modela SIMAV_AXISIMETRICO, sin suponer conocimiento previo del código. Va de lo general (qué se mide en el laboratorio) a lo particular (qué término de qué ecuación representa cada proceso). La implementación numérica se describe en `02_Matematicas_y_Algoritmo_SIMAV_Axisimetrico_v1.5.md`, y las pruebas que la respaldan en `03_Apendice_Pruebas_Autoconsistencia_y_Precision.md`.

**Origen de los valores numéricos.** Todos los valores que aparecen aquí son los valores por omisión del código (`shared/config.py`), los de los casos de referencia (`shared/swarm_presets.py`) o resultados de corridas guardadas en `explicacion/figuras/` y `verification_results/`. Cuando un número es solo un ejemplo, se indica.

---

## 1.1 El experimento de Townsend pulsado con resolución temporal (TRT)

### Idea central

Se libera un paquete de electrones en un instante bien definido, en un gas uniforme sometido a un campo eléctrico uniforme. Luego se mide la **corriente que ese paquete induce en un electrodo mientras se mueve**. La forma temporal de esa corriente contiene las propiedades de transporte del gas:
- velocidad de deriva;
- difusión;
- ionización;
- captura de electrones;
- reacciones de los iones negativos.

### Montaje del ICF-UNAM

La cámara es un capacitor de placas paralelas dentro de un recipiente metálico, evacuado y llenado después con el gas de estudio a presión $p$ y temperatura $T$ conocidas.

| Elemento | Valor por omisión en el código | Archivo |
|---|---|---|
| Separación entre electrodos $d$ | 3.0 cm | `MeshConfig.gap_d_cm` |
| Radio del electrodo colector $R_{\text{elec}}$ | 4.0 cm (rodeado por anillo de guarda) | `MeshConfig.r_elec_cm` |
| Pared exterior del dominio $R_{\max}$ | 5.0 cm | `MeshConfig.r_max_cm` |
| Láser | Nd:YAG triplicado, $\lambda = 355$ nm ($h\nu = 3.4925$ eV) | `LaserCathodeConfig.wavelength_nm` |
| Diámetro del haz ($1/e^2$) $D$ | 4.0 mm | `beam_diameter_1e2_mm` |
| Duración del pulso (FWHM) | 5.0 ns | `fwhm_ns` |
| Resistencia de medición $R_{\text{load}}$ | 50 Ω | `CircuitConfig.r_load_ohm` |
| Capacitancia parásita $C_{\text{stray}}$ | 15 pF | `CircuitConfig.c_stray_pf` |

El cátodo ($z = 0$) es de aluminio con una capa de óxido ($\mathrm{Al/Al_2O_3}$). Se conecta a tierra y el ánodo ($z = d$) a alto voltaje $V$, de modo que el campo es $E_0 = V/d$.

Un pulso láser de pocos nanosegundos arranca electrones del cátodo por efecto fotoeléctrico. Los electrones derivan hacia el ánodo. La corriente inducida pasa por $R_{\text{load}}$ y se registra en un osciloscopio digital.

![Esquema de la cámara](figuras/fig01_esquema_camara.png)

*Figura 1. Esquema de la cámara en coordenadas $(r, z)$. El láser puede incidir sobre el cátodo (modo axial) o cruzar el espacio entre electrodos a una altura $z_0$ (modo transversal). Solo la corriente que cruza el colector de radio $R_{\text{elec}}$ llega al circuito de medición.*

### Densidad del gas y campo reducido

El parámetro que controla el transporte no es $E$ sino el **campo reducido** $E/N$, donde $N$ es la densidad numérica del gas:

$$
N = \frac{p}{k_B T}, \qquad \frac{E}{N}\ [\text{Td}], \qquad 1\ \text{Td} = 10^{-21}\ \text{V m}^2 .
$$

A igual $E/N$, los electrones ganan en promedio la misma energía entre colisiones, sin importar la presión. Por eso se reportan los coeficientes "reducidos" ($\alpha/N$, $\eta/N$, $N D_L$).

El caso por omisión del código es SF₆ a 50 Torr, 293.15 K y 361 Td (`SwarmConfig`). Ese valor está cerca del campo crítico de SF₆ que cita la tabla integrada (`shared/swarm_presets.py`, descripción de la tabla `SF6`).

---

## 1.2 Transporte de enjambres

Un **enjambre** es un conjunto de partículas cargadas tan diluido que:
- no interactúan entre sí;
- no modifican el campo aplicado.

Cada partícula sólo choca con moléculas neutras del gas. En ese régimen, **lineal**, todo el comportamiento colectivo se resume en unos pocos coeficientes.

### Velocidades de deriva

Bajo un campo uniforme, el centro de masa de cada especie se mueve con velocidad constante:

| Especie | Símbolo en el código | Sentido (cátodo en $z=0$) |
|---|---|---|
| Electrones | $v_e$ (`ve_cms`) | hacia el ánodo, $+z$ |
| Iones negativos inestables (pueden perder el electrón) | $v_\nu$ (`vnu_cms`) | hacia el ánodo |
| Iones negativos estables | $v_{ns}$ (`vns_cms`) | hacia el ánodo |
| Iones positivos | $v_p$ (`vp_cms`) | hacia el cátodo, $-z$ |

Los iones son unas mil veces más pesados que el electrón y derivan unas cien veces más lento. En el caso por omisión: $v_e = 1.25\times10^{7}$ cm/s y $v_p = v_\nu = v_{ns} = 6.3\times10^{4}$ cm/s.

Por eso la señal tiene dos escalas de tiempo:
- **fase electrónica**: decenas de nanosegundos ($T_e = d/v_e \approx 240$ ns para $d = 3$ cm);
- **fase iónica**: decenas de microsegundos ($T_p = d/v_p \approx 48$ µs).

Para los iones se usa la **movilidad reducida** $K_0$, referida a la densidad de Loschmidt $N_0 = 2.686780111\times10^{25}\ \text{m}^{-3}$:

$$
v_i = K_0\,\frac{N_0}{N}\,E .
$$

### Coeficientes de reacción espaciales

Los coeficientes se expresan "por unidad de longitud recorrida en la dirección del campo" ($\text{cm}^{-1}$):

| Coeficiente | Proceso | Efecto |
|---|---|---|
| $\alpha$ | ionización: $e + M \to 2e + M^+$ | crea un electrón y un ion positivo |
| $\eta$ | captura (*attachment*): $e + M \to M^-$ | convierte un electrón en ion negativo inestable |
| $\delta$ | desprendimiento (*detachment*): $M^- + M \to e + \dots$ | devuelve el electrón al enjambre |
| $\sigma$ | estabilización: $M^{-} \to M^{-}_{\text{estable}}$ | el ion negativo ya no puede desprender |

La combinación que controla el crecimiento del número de electrones es el **coeficiente de ionización neto** $\alpha - \eta$:
- si $\alpha > \eta$, el número de electrones crece al avanzar (**avalancha**);
- si $\alpha < \eta$, decrece.

### Campo crítico en gases electronegativos

En un gas que captura electrones, como SF₆, $\eta$ domina a campos bajos y $\alpha$ a campos altos. El **campo crítico** $(E/N)_{\text{crit}}$ es donde $\alpha = \eta$.
- Por debajo de ese campo, una descarga no puede sostenerse.
- Por encima, puede crecer.

Por eso $(E/N)_{\text{crit}}$ define la rigidez dieléctrica del gas. Es la razón de que SF₆ se use como aislante en equipo de alto voltaje, y de que se busquen sustitutos con menor impacto climático (sección 1.9 y presentación).

![Efecto de alfa menos eta](figuras/fig02_formas_de_onda_alpha_eta.png)

*Figura 2. Corriente electrónica simulada para el caso de referencia de la Fig. 1(b) de de Urquijo et al. (2007), variando solo $\alpha - \eta$. La pendiente de $\ln I$ durante el tránsito mide $(\alpha-\eta)\,v_e$; la caída final, en $t \approx T_e$, marca el tránsito. Datos generados con `explicacion/figuras/generar_figuras.py`.*

---

## 1.3 Difusión anisótropa

Además de derivar, el enjambre se ensancha por difusión. En un campo eléctrico la difusión no es igual en todas las direcciones:
- **$D_L$** (longitudinal) actúa a lo largo del campo;
- **$D_T$** (transversal) actúa perpendicular a él.

En general $D_L \neq D_T$. En SF₆, el caso por omisión usa $D_L = 1.0\times10^4$ y $D_T = 1.5\times10^4$ cm²/s.

El código usa el tensor completo, orientado según el campo local $\hat{\mathbf e} = \mathbf E/|\mathbf E|$:

$$
\mathbf D = D_T\,\mathbf I + (D_L - D_T)\,\hat{\mathbf e}\otimes\hat{\mathbf e}.
$$

Cada coeficiente afecta la señal de una manera distinta:

1. **$D_L$ suaviza la caída de la corriente en $t \approx T_e$.**
   - Sin difusión, todos los electrones llegarían al ánodo al mismo tiempo y la corriente caería de golpe.
   - Con difusión, el paquete llega extendido y la caída tiene un ancho temporal $\Delta t \sim \sqrt{2 D_L T_e}/v_e$.
   - Este ancho es la principal fuente de información para medir $D_L$, y también la cantidad más sensible a la resolución de la malla (sección 6 del documento 02 y apéndice).
2. **$D_T$ ensancha el paquete en $r$.**
   - En el modo axial con $R_{\text{elec}} \gg D$, ese ensanchamiento casi no cambia la corriente, porque casi toda la carga sigue sobre el colector.
   - Importa cuando el paquete se acerca al borde del colector, en el modo transversal y con carga espacial (el campo radial depende de la forma radial de la nube).

![Efecto de D_L](figuras/fig03_efecto_DL.png)

*Figura 3. Efecto de $D_L$ sobre la caída final de la corriente electrónica (mismo caso que la Fig. 2).*

**Consecuencia práctica.** El ajuste de $D_L$ exige un modelo numérico bien resuelto cerca de la caída. Con la malla gruesa de 200 celdas axiales, el ajuste directo subestima $D_L$ de forma apreciable. Por eso SIMAV-Fit usa dos fidelidades y verifica la malla (documento 02, sección 6; apéndice, sección A.5).

---

## 1.4 Emisión fotoeléctrica y retrodifusión hacia el cátodo

### Fotoemisión

Un fotón de 3.4925 eV arranca un electrón del cátodo de Al/Al₂O₃ con energía cinética inicial $\varepsilon_0$. El código usa por omisión $\varepsilon_0 = 0.30$ eV, que corresponde a una velocidad de eyección:

$$
v_{\text{inj}} = \sqrt{2 e \varepsilon_0 / m_e} \approx 3.25\times10^{5}\ \text{m/s}.
$$

### Retrodifusión

Cerca del cátodo, el electrón recién emitido todavía no ha alcanzado el equilibrio con el campo. Puede chocar con una molécula y regresar al cátodo, donde se pierde (o se refleja con probabilidad $R_c$).

Por eso no todos los fotoelectrones emitidos se incorporan al enjambre. La fracción que escapa depende de la competencia entre:
- la velocidad de deriva $v_e$, que aleja al electrón;
- la velocidad térmica o de inyección, que lo regresa al azar.

### Modelos disponibles

El código ofrece tres modelos que se excluyen entre sí (`back_diffusion_model`), para no contar dos veces la misma pérdida:

| Modelo | Tratamiento | Uso |
|---|---|---|
| `ideal` | Escapan todos ($P_{\text{esc}}=1$) | Casos de referencia de 2007 |
| `thomson_loeb` (por omisión) | Factor de escape aplicado al flujo emitido: $P_{\text{esc}} = \dfrac{4 v_e}{(1-R_c)\,v_{\text{inj}} + 4 v_e}$ | Corrección sencilla de la carga inicial |
| `robin` | Condición de frontera cinética: sumidero $-\tfrac14\,v_{\text{th}}\,(1-R_c)\,n_e(r,0^+,t)$ en el flujo del cátodo, con $v_{\text{th}} = \sqrt{8 e E_{\text{th}}/(\pi m_e)}$ | La pérdida depende de la densidad local junto al cátodo, durante todo el pulso |

El valor por omisión es $R_c = 0.15$. En el modelo `robin`, la energía térmica $E_{\text{th}}$ se toma de `robin_thermal_energy_ev`; si no se da, se usa $\max(\varepsilon_0, 0.025\ \text{eV})$.

Ambos modelos se basan en el mismo argumento cinético: el flujo de partículas que cruza una superficie desde un gas con velocidad media $\bar v$ es $\tfrac14 n \bar v$. Sin embargo, usan velocidades distintas:
- Thomson–Loeb usa $v_{\text{inj}}$;
- Robin usa $v_{\text{th}} = \sqrt{4/\pi}\,v_{\text{inj}} \approx 1.128\,v_{\text{inj}}$ si $E_{\text{th}} = \varepsilon_0$.

Por eso **un parámetro ajustado con un modelo no se puede usar directamente en el otro** (`docs/es/Manual_Tecnico_SIMAV_AXISIMETRICO.tex`, sección de fotoemisión).

![Modelos de retrodifusión](figuras/fig05_retrodifusion_modelos.png)

*Figura 4. Carga colectada relativa con los tres modelos de retrodifusión en función de $\varepsilon_0$ (caso de la Fig. 1(b)).*

### Cómo contrastarlo experimentalmente

La retrodifusión reduce la carga efectiva inicial $N_0$ y depende de $E/N$ a través de $v_e$. Dos estrategias:

1. **Variar $E/N$ a energía láser fija.** Comparar la carga colectada normalizada con la predicción de cada modelo. Si la carga inicial sigue $4 v_e / [(1-R_c) v_{\text{inj}} + 4 v_e]$, el modelo de Thomson–Loeb es suficiente.
2. **Variar la longitud de onda o el estado de la superficie (cambia $\varepsilon_0$) a $E/N$ fijo.** Esto separa el efecto de $\varepsilon_0$ del de $R_c$.

En ambos casos la amplitud absoluta depende de la energía del láser y de la eficiencia cuántica del cátodo. Por eso conviene trabajar con cocientes entre series medidas en la misma sesión.

---

## 1.5 Excitación axial, transversal e híbrida

| Modo (`excitation_mode`) | Dónde se crean los electrones | Fuente |
|---|---|---|
| `axial_cathode` | En el cátodo, $z = 0$ | Fotoemisión, perfil radial gaussiano $S_r(r) = \frac{8}{\pi D^2}\,e^{-8r^2/D^2}$ |
| `transverse_volume` | En el volumen, a lo largo de un haz horizontal a altura $z_0$ | Fotoionización o fotodesprendimiento de orden $m$ |
| `hybrid_volume_cathode` | Ambos | Fuente en volumen más una fracción de fotoemisión parásita del cátodo (`hybrid_cathode_fraction`, por omisión 0.10) |

### Modo transversal

El haz que cruza la cámara crea pares electrón–ion positivo con una distribución que depende de la distancia al eje del haz. El número de pares por pulso es

$$
N_0 = \eta_{\text{vol}}\,N_{\text{ph}}(E_{\text{ref}})\left(\frac{E_{\text{pulso}}}{E_{\text{ref}}}\right)^m,
$$

donde $N_{\text{ph}} \approx 1.7871\times10^{15}$ fotones/mJ a 355 nm y $\eta_{\text{vol}}$ es el rendimiento efectivo (por omisión $10^{-9}$ pares/fotón).

El orden $m$ distingue dos procesos:
- **$m=1$**: un fotón por evento (fotodesprendimiento de un ion negativo, o ionización de impurezas);
- **$m=2$**: ionización resonante con dos fotones (REMPI 1+1). La señal crece con el cuadrado de la energía del pulso y el perfil efectivo del haz se estrecha por un factor $\sqrt m$.

Un haz horizontal parece romper la simetría cilíndrica. Sin carga espacial, el problema es lineal y el campo de ponderación del colector no depende del ángulo. Por eso basta el promedio azimutal de la fuente, que tiene forma cerrada:

$$
\frac{1}{2\pi}\int_0^{2\pi}\exp\!\left(-\frac{8 m r^2\sin^2\theta}{D^2}\right)d\theta = e^{-4mr^2/D^2}\,I_0\!\left(\frac{4mr^2}{D^2}\right).
$$

La demostración completa está en el manual técnico, teorema de reducción azimutal. Con carga espacial esa reducción deja de ser exacta; el código emite un aviso de simetría si la distorsión de campo supera 2 % en modo transversal o híbrido.

### Para qué sirve cada modo

- **Axial**: mide el transporte de **electrones** desde el cátodo, como en la técnica clásica.
- **Transversal**: crea los portadores lejos de los electrodos. Permite:
  - estudiar iones negativos por fotodesprendimiento;
  - medir la contribución de electrones e iones creados a mitad del espacio;
  - comprobar si una señal proviene del cátodo o del volumen (el tema de `electrodeless explanation/`).

---

## 1.6 Corriente inducida: teorema de Sato (Shockley–Ramo) y circuito RC

### Por qué se mide corriente antes de que la carga llegue al electrodo

Una carga $q$ que se mueve entre dos placas a potencial fijo induce en ellas cargas imagen. Al moverse, la distribución de esas cargas imagen cambia y circula corriente por el circuito externo, **aunque la carga todavía no haya llegado al electrodo**.

### Derivación en placas paralelas

1. Se parte de la conservación de la corriente total (de conducción más desplazamiento):
$$
\nabla\cdot\left(\mathbf J + \varepsilon_0\,\partial_t \mathbf E\right) = 0 .
$$
2. Se integra sobre el volumen entre los electrodos.
3. Se usa que el voltaje aplicado es constante, $\int_0^d E_z\,dz = -V$.

El resultado (Sato 1980; Shockley 1938 y Ramo 1939 para una carga puntual) es que la corriente externa es el promedio espacial de la corriente de conducción:

$$
I_{\text{Sato}}(t) = \frac{1}{d}\sum_k q_k \int_V \Gamma_{k,z}\,dV
\quad\text{(para } r \le R_{\text{elec}}\text{, por el anillo de guarda).}
$$

Cada portador contribuye con $q\,v_z/d$ mientras se mueve. Por eso:
- la fase electrónica produce corrientes grandes y breves;
- la fase iónica produce corrientes pequeñas y largas.

La carga total entregada por un par electrón–ion que recorre todo el espacio es exactamente $e$.

### Filtro RC

El osciloscopio no ve $I_{\text{Sato}}$ directamente. El colector y los cables forman una capacitancia $C = \varepsilon_0 \pi R_{\text{elec}}^2/d + C_{\text{stray}}$, en paralelo con $R_{\text{load}}$, que filtra la señal:

$$
\tau_{RC}\,\frac{dI_{\text{meas}}}{dt} + I_{\text{meas}} = I_{\text{Sato}}, \qquad \tau_{RC} = R_{\text{load}}\,C .
$$

Con los valores por omisión ($R_{\text{load}} = 50$ Ω, $R_{\text{elec}} = 4$ cm, $d = 3$ cm, $C_{\text{stray}} = 15$ pF), $\tau_{RC}$ es de alrededor de un nanosegundo. Este valor es comparable con la duración del pulso láser y con el ancho de la caída por difusión.

**Consecuencia para el ajuste.** Un error en $\tau_{RC}$ se confunde con difusión: los dos ensanchan la caída. Por eso SIMAV-Fit trata $\tau_{RC}$ como cantidad calibrada (respuesta al escalón del circuito) y propaga su incertidumbre a $D_L$ y $v_e$ (apéndice, A.5).

---

## 1.7 Carga espacial: del régimen lineal al acoplado

### Cuándo aparece

Si se liberan muchos electrones, o si la avalancha crece mucho, la carga del enjambre modifica el campo. Una nube de $N$ cargas de radio $\sim D/2$ produce un campo propio comparable a

$$
\frac{\Delta E}{E_0} \approx \frac{e N}{\varepsilon_0\,\pi (D/2)^2\,E_0}.
$$

El código usa esa estimación antes de cada corrida, con el máximo de portadores esperado, y avisa cuando supera 2 %.

### Qué cambia con carga espacial

Por encima de ese umbral, el problema deja de ser lineal:
1. el campo local $\mathbf E(r,z,t)$ se obtiene de la ecuación de Poisson con la densidad de carga neta $e(n_p - n_e - n_\nu - n_{ns})$;
2. el campo local cambia la velocidad de cada especie y, si los coeficientes dependen de $E/N$, también $\alpha$, $\eta$ y $D$.

### Dos modos de coeficientes

| Modo (`swarm_scaling_mode`) | Qué hace | Validez |
|---|---|---|
| `fixed_coefficients` | Los coeficientes se quedan en su valor a $E_0$; solo las velocidades siguen al campo local | Distorsiones pequeñas. Desde la v1.4.0 el código avisa si la distorsión medida supera 10 % (bandera `fixed_coeff_validity_exceeded`) |
| `field_dependent_table` | Los coeficientes se evalúan en el $E/N$ local con una tabla de gas | Distorsiones grandes, siempre que el $E/N$ local quede dentro del rango de la tabla; si sale, el código lo reporta |

![Distorsión de campo](figuras/fig06_carga_espacial_distorsion.png)

*Figura 5. Distorsión máxima de campo medida en función del número inicial de electrones, para los dos modos (datos de la Auditoría A03, `verification_results/audit_A03/r3_casos_borde_carga_espacial.csv`). Con $N_0 = 10^{10}$ la distorsión llega a 20 veces el campo aplicado; en ese régimen los coeficientes fijos no tienen sentido físico.*

### Límite del modelo de fluido

Cuando la distorsión es tan grande que la avalancha empieza a convertirse en **streamer**, aparecen gradientes de campo en escalas comparables al camino libre medio. Las hipótesis del modelo de fluido de enjambre (equilibrio local con el campo) dejan de cumplirse. La presentación (sección "Fronteras de aplicación") discute cuándo conviene pasar a un modelo de partículas (PIC-MCC).

---

## 1.8 Definiciones *bulk* y *flux*, y coeficientes de Townsend pulsado y estacionario

### Bulk frente a flux

Un mismo enjambre puede describirse con dos definiciones de velocidad:

| Definición | Símbolo | Qué mide |
|---|---|---|
| **Bulk** (de centro de masa) | $W$ | Velocidad del centroide del enjambre: $W = d\langle z\rangle/dt$ |
| **Flux** (de flujo) | $w$ | Flujo medio por partícula: $w = \langle v_z \rangle$ |

Sin reacciones, $W = w$. Con ionización o captura no coinciden:
- los electrones que ionizan son, en promedio, los más energéticos, y se encuentran adelante del paquete;
- la creación de electrones nuevos desplaza el centroide hacia adelante, sin que ningún electrón individual vaya más rápido.

A primer orden en la difusión:

$$
W \approx w + (\alpha - \eta)\,D_L .
$$

Lo mismo ocurre con la difusión ($D_L$ bulk frente a flux).

### Townsend pulsado (PT) frente a estacionario (SST)

| Experimento | Coeficiente | Definición |
|---|---|---|
| **Townsend pulsado (PT)**, como el del ICF-UNAM | $\alpha_{\text{PT}} = \nu / W$ | Se mide la tasa temporal de crecimiento $\nu$ del número de electrones |
| **Townsend estacionario (SST)** | $\alpha_{\text{SST}}$ | Corriente continua; se mide el crecimiento espacial $n(z) \propto e^{\alpha_{\text{SST}} z}$ |

Al sustituir $n \propto e^{\alpha_{\text{SST}} z}$ en la ecuación estacionaria de continuidad con coeficientes bulk,
$W\,\partial_z n - D_L\,\partial_z^2 n = \nu\,n$, se obtiene la relación exacta:

$$
\nu = \alpha_{\text{SST}}\,W - D_L\,\alpha_{\text{SST}}^2
\quad\Longrightarrow\quad
\alpha_{\text{SST}} = \frac{W - \sqrt{W^2 - 4 D_L \nu}}{2 D_L} = \frac{2\nu}{W + \sqrt{W^2 - 4 D_L \nu}} .
$$

La segunda forma evita la cancelación numérica cuando $D_L \to 0$. La raíz existe solo si $W^2 \ge 4 D_L \nu$.

### Por qué importa

1. **Comparación con LXCat.** Una tabla de LXCat puede contener coeficientes de cualquiera de los cuatro tipos. Comparar un $W$ medido en el ICF con un $w$ calculado por un programa Boltzmann sin convertir introduce un error sistemático. Ese error es pequeño cerca del campo crítico, porque $\alpha - \eta \approx 0$, y crece cuando $|\alpha - \eta|$ es grande.
2. **Coherencia con el modelo del código.**
   - `flux_coupled_2007` (de Urquijo et al., 2007) usa el flujo como fuente de reacciones. Es coherente con coeficientes de tipo flux.
   - `standard_drift` es coherente con coeficientes bulk/PT.
   
   El código verifica esa coherencia al cargar una tabla (matriz de consistencia, documento 02, sección 5).

![Conversión bulk/flux y PT/SST](figuras/fig07_bulk_flux_pt_sst.png)

*Figura 6. Cociente $\alpha_{\text{SST}}/\alpha_{\text{PT}}$ y $w/W$ en función de $4 D_L \nu / W^2$. Cerca del límite $4 D_L\nu/W^2 \to 1$ las dos definiciones divergen y la relación lineal $W \approx w + (\alpha-\eta) D_L$ deja de ser confiable (apéndice, A.4).*

---

## 1.9 Resumen: qué parte de la señal mide cada cantidad

| Rasgo de la forma de onda | Cantidad física | Sensibilidad principal |
|---|---|---|
| Tiempo de tránsito $T_e$ (mitad de la caída) | $v_e$ (o $W$) | Alta; también depende de $d$ |
| Pendiente de $\ln I$ durante el tránsito | $(\alpha - \eta)$ | Alta |
| Ancho de la caída final | $D_L$ y $\tau_{RC}$ | Media; muy sensible a la malla numérica |
| Amplitud de la corriente iónica relativa a la electrónica | $\alpha + \eta$ (con la fase iónica) | Baja con una sola traza; mejora con trazas a distinta ganancia |
| Forma de la cola iónica (µs) | $K_0$, $\delta$, $\sigma$ | Media |
| Carga total temprana | $N_0$ efectivo (retrodifusión) | Depende del modelo de cátodo |

Estas relaciones guían la semilla analítica de SIMAV-Fit y la elección de qué parámetros se fijan y cuáles se ajustan (documento 02, sección 6).

---

## Referencias

1. J. de Urquijo, A. M. Juárez, J. C. Rodríguez-Luna, J. S. Ramos-Salas, *IEEE Trans. Plasma Sci.* **35**, 1204–1209 (2007). Copia local: `archivo_historico/referencias/deurquijo2007.pdf`.
2. H. Raether, *Electron Avalanches and Breakdown in Gases* (Butterworths, 1964).
3. W. Shockley, *J. Appl. Phys.* **9**, 635 (1938); S. Ramo, *Proc. IRE* **27**, 584 (1939); N. Sato, *J. Phys. D* **13**, L3 (1980).
4. Manual técnico del código: `docs/es/Manual_Tecnico_SIMAV_AXISIMETRICO.tex` (y su PDF).
5. Criterios de tablas de gas: `docs/es/Criterios_Tablas_de_Gas.md`.
