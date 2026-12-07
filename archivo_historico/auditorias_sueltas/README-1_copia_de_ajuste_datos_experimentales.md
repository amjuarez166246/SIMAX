# Ajuste de datos experimentales con SIMAV_AXISIMETRICO

**Estado:** recomendaciones y prueba de concepto. Fecha: 2026-12-05.
**Retomar:** en la próxima auditoría, junto con la Fase D (`docs/ANTIGRAVITY_TASKS_REAUDITORIA.md`) y la incorporación de tablas LXCat (M9).
**Código auditado:** `HEAD` = `c86b11c` (`v1.2-es-docs`).

---

## 1. Resumen

- **Para ajustar formas de onda individuales sin carga espacial no hace falta GPU.**
- El método adecuado es Gauss–Newton / Levenberg–Marquardt (el método de Newton aplicado a mínimos cuadrados), apoyado en tres elementos:
  - la estructura física del problema: amplitud calculada analíticamente, parámetros bien condicionados, semilla analítica y ajuste por etapas;
  - un esquema de **dos fidelidades**: un modelo barato hace casi todas las iteraciones y unas pocas corridas finas corrigen el error de discretización;
  - una **verificación de malla** al final.
- **Lo que más daña el ajuste no es el optimizador, sino la malla.** Con una malla gruesa, la difusión numérica se confunde con D_L física. En la prueba, D_L salió **37 % baja** con nz = 200.
- **La GPU conviene para generar bibliotecas** de miles de simulaciones (modelo sustituto o emulador) y para mallas muy grandes. No hace falta para el ajuste rutinario.

## 2. Evidencia: prueba con datos sintéticos

**Montaje.**
- "Medición" sintética de la Fig. 1(b) de de Urquijo et al. (2007), pulso de 5 ns, generada con SIMAV en malla fina con ruido gaussiano de 1 % del pico.
- Parámetros verdaderos: v_e = 1.25 × 10⁷ cm/s, α − η = 0.8 cm⁻¹, α + η = 16.4 cm⁻¹ y D_L = 10⁴ cm²/s.
- Punto de partida lejano: v_e +15 %, α − η = 0.5 cm⁻¹, α + η +30 % y D_L al doble.
- Optimizador: `scipy.optimize.least_squares` (región de confianza), con Jacobiano por diferencias finitas.
- Máquina: contenedor de 2 núcleos. Script: `scripts/prueba_ajuste_sintetico.py`.

### 2.1 Costo de una simulación (Fig. 1(b), 210 ns, 2 núcleos)

| Malla | Tiempo por corrida |
|---|---|
| nr = 1, nz = 200 | 0.13 s |
| 16 × 200 | 0.34 s |
| 16 × 400 | 1.2 s |
| nr = 1, nz = 800 (durante el ajuste) | ≈ 12.6 s |
| 16 × 800 (con otro proceso compitiendo) | ≈ 52 s |

El costo crece más rápido que el número de celdas: con difusión, el paso de tiempo baja como Δz².

### 2.2 Resultados

| Estrategia | Simulaciones | Tiempo | v_e | α − η | α + η | D_L |
|---|---|---|---|---|---|---|
| Directo, nr = 1, nz = 200 | 59 | 16 s | −0.12 % | −0.29 % | −0.78 % | **−37.5 %** |
| Directo, nr = 1, nz = 400 | 72 | 227 s | −0.02 % | −0.14 % | +0.37 % | −6.7 % |
| Directo, nr = 1, nz = 800 | 75 | 942 s | +0.01 % | +0.01 % | +1.29 % | −3.8 % |
| **Dos fidelidades:** barato (nr = 1, nz = 200) + 3 corridas finas (16 × 800) | 167 baratas + 3 finas | 181 s* | +0.01 % | +0.02 % | +1.15 % | −2.0 % |

\* Compartiendo los 2 núcleos con otro proceso.

**Incertidumbre estadística (1σ) con ruido de 1 %:**
- v_e: 0.02 %
- α − η: 0.0025 cm⁻¹
- α + η: 1.6 %
- D_L: 4.4 %

**Correlaciones** con la parametrización (v_e, α − η, α + η, D_L): |ρ| ≤ 0.38.

**Lectura de los resultados:**
1. El método tipo Newton converge en **60–75 simulaciones** (6–8 iteraciones) para 4 parámetros, aun partiendo lejos.
2. **v_e y α − η son robustos en cualquier malla. D_L no:** depende de la malla (−37 % con nz = 200 y −6.7 % con nz = 400). El sesgo con nz = 800 (−3.8 %) y el de dos fidelidades (−2.0 %) ya son ruido. Es la misma lección que la recomendación R6 de la reauditoría.
3. **Dos fidelidades = exactitud de malla fina con 3 corridas finas,** unas **5 veces más rápido** que el ajuste fino directo.
   - La corrección oscila: D_L pasó por +10 %, −8 % y −2 %.
   - Conviene amortiguarla (`damping` < 1 en el script) o hacer 3–4 correcciones.
4. **En geometría axial con el haz dentro del colector, el modo 1D (nr = 1) da lo mismo que el 2D:** 61 simulaciones cada uno y errores idénticos con nz = 200. El 1D es unas 3 veces más rápido. El 2D solo hace falta para:
   - el láser transversal o híbrido;
   - un haz comparable al colector;
   - la carga espacial.

Los CSV están en `resultados/`. Los de la "prueba 2" con ajuste directo se transcribieron de la salida impresa, porque esa corrida se canceló antes de escribir su archivo.

## 3. Proceso de ajuste recomendado

1. **Fijar lo que se calibra por separado y no ajustarlo:**
   - τ_RC del circuito (R, C de la cámara y C parásita);
   - forma temporal del láser (FWHM medida);
   - d, p y T;
   - diámetro del haz y R_elec.
   
   Si se dejan libres, se confunden con D_L.
2. **Quitar del ajuste no lineal lo que no requiere simular:**
   - Sin carga espacial, la corriente es lineal en N₀. La amplitud (N₀ por la ganancia del amplificador) sale exacta por mínimos cuadrados lineales en cada evaluación; esto se llama "proyección variable".
   - Lo mismo aplica a un desfase de línea base.
   - Un retraso de disparo t₀ se ajusta por interpolación, sin simular de nuevo.
3. **Parametrizar bien:** (v_e, α − η, α + η, D_L) en lugar de (α, η). Usar logaritmos para las cantidades positivas.
4. **Partir de una semilla analítica** obtenida de la propia forma de onda:
   - v_e = d/T_e, con el tiempo de tránsito;
   - α − η, de la pendiente de ln I(t);
   - D_L, del ancho del frente de caída.
   
   En un barrido de E/N, el resultado del punto anterior es la semilla del siguiente.
5. **Ajustar por etapas según la escala de tiempo:**
   - **Fase electrónica (ns),** con t_end corto: v_e, α − η, D_L y α + η. Esta última sale de la razón entre la corriente iónica y la electrónica.
   - **Fase iónica (µs),** con lo anterior fijo: movilidades iónicas, δ y σ. Es la etapa cara (minutos por corrida), así que debe tener pocos parámetros.
6. **Usar dos fidelidades:**
   - Modelo barato para iterar: nr = 1 en geometría axial; 2D grueso para el láser transversal.
   - 2–4 correcciones con el modelo fino (malla convergida, y 2D o Poisson donde haga falta), con la corrección amortiguada.
7. **Verificar:**
   - repetir la última evaluación con la malla duplicada; si D_L cambia más que su incertidumbre, la malla no es suficiente;
   - reportar la covarianza (Jacobiano de la última iteración) con incertidumbres y correlaciones.
8. **Paralelizar en CPU:**
   - Las p + 1 simulaciones de cada Jacobiano son independientes: se lanzan en procesos separados, con 1–2 hilos de Numba cada uno.
   - Con muchas formas de onda, una por proceso.
9. **Declarar el modelo en cada ajuste.** La elección cambia los coeficientes obtenidos:
   - `reaction_mode`: en los presets de Ar y N₂, la carga colectada cambia 3–6 % entre modos;
   - el modelo de retrodifusión y la convención de ε₀ (R5);
   - el tipo de coeficiente de las tablas (bulk o flux; Townsend pulsado o estacionario). Ver la sección LXCat del informe de reauditoría y la discusión de M9.

## 4. ¿Cuándo usar GPU?

| Uso | ¿GPU? | Motivo |
|---|---|---|
| Ajuste de una forma de onda, geometría axial, sin carga espacial | No | Con el proceso de §3, se estima 1–2 min por forma de onda en la laptop de 16 núcleos (estimación con el rendimiento que supone el propio código; no medido ahí) |
| Barrido de decenas de formas de onda | Por lo general no | Basta paralelizar por forma de onda en CPU |
| Biblioteca de 10³–10⁴ simulaciones para un emulador | Sí | `run_gpu_parameter_sweep`: misma malla, sin carga espacial ni Robin |
| Mallas > 1024 × 2048, o láser transversal con malla radial fina | Sí | El costo crece más que linealmente |
| Ajustes con carga espacial | Poco, hoy | El barrido por lotes no admite Poisson |

**Lo que no está medido:** no se midió en GPU real. En CPU, TensorFlow fue más lento que Numba en mallas chicas (7.8 s frente a 1.1 s en 16 × 400). El factor de unas 20× que el código supone para GPU frente a 16 núcleos es una estimación del guardarraíl, no una medición.

## 5. Opciones para cuando crezca el volumen de datos

- **Modelo sustituto (emulador):**
  1. una biblioteca de simulaciones en GPU sobre la región de parámetros;
  2. compresión de las formas de onda (componentes principales);
  3. un proceso gaussiano o un caos polinomial.
  
  Cada ajuste toma milisegundos y se refina con 1–2 iteraciones del modelo real. También permite inferencia bayesiana (MCMC) con incertidumbres completas.
- **Gradientes exactos por diferenciación automática (motor TF).** Hoy no conviene:
  - el paso de tiempo adaptativo, los recortes de positividad y las llamadas al CPU lo complican;
  - con 4–8 parámetros, las diferencias finitas en paralelo cuestan lo mismo.
  
  Solo valdría la pena con decenas de parámetros, por ejemplo al ajustar directamente secciones eficaces.
- **El descenso por gradiente simple no se recomienda.** Converge lento en problemas con parámetros de escalas muy distintas; Levenberg–Marquardt es la opción correcta.

## 6. Tarea propuesta para Antigravity (borrador D9, aún no incluida en la Fase D)

**Objetivo:** módulo `fit/` en SIMAV_AXISIMETRICO.

**Contenido del módulo:**
- **Interfaz:** `fit_waveform(t, I, config, free=[...], fixed={...}, stages=[...])`.
- **Amplitud, línea base y t₀** calculados analíticamente.
- **Parametrización** (v_e, α − η, α + η, D_L, ...) con transformaciones logarítmicas.
- **Semilla analítica** a partir de la forma de onda.
- **Ajuste por etapas:** fase electrónica y fase iónica.
- **Dos fidelidades** con corrección amortiguada y criterio de parada (cambio de parámetros < 0.3 σ).
- **Jacobiano en paralelo** (`concurrent.futures`, con hilos de Numba limitados por proceso).
- **Reporte:** parámetros, covarianza, correlaciones, verificación de malla, residuos, y manifiesto con el modelo y la configuración.
- **CLI:** `simav_axisimetrico.py fit --data medicion.csv --config base.json --free ve,net,sum,DL`.

**Aceptación:**
- La prueba sintética de `scripts/prueba_ajuste_sintetico.py` recupera los 4 parámetros dentro de 1σ, en menos de 3 min en la laptop de 16 núcleos.
- La verificación de malla detecta el sesgo de D_L con nz = 200.
- Hay prueba en `tests/`.

## 7. Pendientes para la próxima sesión

- [ ] Decidir si D9 entra en la Fase D o en una fase posterior.
- [ ] Elegir 3–5 formas de onda reales del ICF (SF6, N₂, Ar) como casos de validación del ajuste.
- [ ] Definir con el grupo el tipo de coeficiente (bulk o flux) que se reportará, en relación con las tablas LXCat (M9).
- [ ] Medir el desempeño real en la laptop de 16 núcleos y, si se dispone de una, en una GPU NVIDIA.
- [ ] Probar el esquema de dos fidelidades en el láser transversal y con carga espacial moderada.

## 8. Archivos de esta carpeta

| Archivo | Contenido |
|---|---|
| `README.md` | Este documento |
| `scripts/prueba_ajuste_sintetico.py` | Reproduce las pruebas: `--parte 1` (1D frente a 2D y covarianza), `--parte 2` (ajuste directo por malla), `--parte 3` (dos fidelidades) |
| `resultados/prueba1_1D_vs_2D_malla200.csv` | Ajuste directo 2D frente a 1D (datos de 16 × 400) y correcciones 2D |
| `resultados/prueba2_ajuste_directo_por_malla.csv` | Ajuste directo con nz = 200, 400 y 800 (datos de 16 × 800) |
| `resultados/prueba2_dos_fidelidades.csv` | Dos fidelidades: modelo barato más 1, 2 y 3 correcciones finas |
