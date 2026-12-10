# SIMAV_AXISIMETRICO — Suite de Simulación Axisimétrica 2D de Townsend Pulsado Resuelto en el Tiempo (TRT)

*English version: [README.md](README.md)*

*Mapa de carpetas y archivos del proyecto: [ESTRUCTURA_DEL_PROYECTO.md](ESTRUCTURA_DEL_PROYECTO.md). Material didáctico: [explicacion/](explicacion/).*

Desarrollado para el **Instituto de Ciencias Físicas, Universidad Nacional Autónoma de México (ICF-UNAM)**, generalizando la formulación 1D de **J. de Urquijo, A. M. Juárez, J. C. Rodríguez-Luna y J. S. Ramos-Salas, *IEEE Trans. Plasma Sci.*, Vol. 35, No. 5, pp. 1204–1209 (2007)** a una cámara experimental cilíndrica axisimétrica 2D `(r, z)` de placas paralelas (separación por defecto `d = 3.0 cm`, cátodo de Al/Al₂O₃, láser UV Nd:YAG triplicado en frecuencia de 355 nm).

## Capacidades Principales

1. **Modelo de Continuidad Acoplado Axisimétrico 2D de 4 Especies (`shared/`, `cpu_version/`, `gpu_version/`)**
   - Evolución acoplada de electrones (`e`), iones negativos inestables (`nu`), iones negativos estables (`ns`) e iones positivos (`p`) en coordenadas cilíndricas `(r, z, t)` con simetría azimutal (`∂/∂θ = 0`).
   - Tensor completo de difusión anisotrópica $\mathbf{D}_k = D_{T,k}\mathbf{I} + (D_{L,k} - D_{T,k})(\mathbf{E}\otimes\mathbf{E})/|\mathbf{E}|^2$.
   - Selección entre **reacciones acopladas al flujo difusivo (2007)** (Ecs. 1–4 de de Urquijo et al. 2007) y **términos fuente estándar de deriva-reacción**.
   - Perfil radial gaussiano de láser Nd:YAG de 355 nm $S_r(r) = \frac{8}{\pi D^2} e^{-8 r^2 / D^2}$ con normalización exacta integrada por celda, garantizando invariancia estricta de $N_0$ respecto al diámetro `1/e²` $D$.
   - Perfil temporal tipo delta de Dirac y pulso láser UV de la Ec. (7) $S_t(t) = \frac{4}{\sqrt{\pi} T_0}(t/T_0)^2 e^{-(t/T_0)^2}$ (`FWHM = 1.154942 T_0`, por defecto `5.0 ns`).
   - Energía cinética inicial de fotoelectrones $\varepsilon_0$ (por defecto `0.30 eV` para Al/Al₂O₃ a 355 nm), modelos mutuamente excluyentes de retrodifusión en el cátodo (`"ideal"`, `"thomson_loeb"` o sumidero cinético `"robin"`), coeficiente de reflexión superficial $R_c$ y emisión secundaria $\gamma_i$.
   - **Corriente inducida (Sato / Shockley–Ramo)** exacta a partir de flujos en las caras de las celdas de volúmenes finitos descompuesta en `I_e`, `I_p`, `I_nu`, `I_ns`, más **circuito externo de medición RC** (`R_load = 50 Ω`, `C_stray = 15 pF`, `C_chamber = ε_0 π R_elec² / d`) con salida de osciloscopio `I_meas(t)` y `V_meas(t)`.
   - **Solucionador de Poisson cilíndrico 2D para carga espacial** activable mediante DST 1D exacta de orden `O(Nr Nz log Nz)` a lo largo de `z` uniforme más algoritmo de Thomas por lotes en `r` estirada (y descomposición espectral radial en mallas refinadas alrededor de `z_0`), compatible con los modos *coeficientes fijos* y *tablas de parámetros de enjambre dependientes del campo*.

2. **Métodos Numéricos en `float64`**
   - Malla estirada radial de volúmenes finitos adaptada al láser (núcleo fino cuasi-uniforme en `0 ≤ r ≤ 1.2 D` y estiramiento geométrico suave hasta `R_max` sin salto de espaciamiento en `r_core`).
   - Limitador de flujo de 2.º orden TVD **MUSCL-Koren** por defecto (`muscl_koren`, con convergencia monótona de $D_L$ al refinar la malla), manteniendo `sg_muscl`, `muscl_vanleer` y `scharfetter_gummel` como opciones seleccionables.
   - Integración temporal adaptativa **SSPRK2 / SSPRK3** por número de Courant (`CFL ≤ 0.45`), con subciclado multitasa de iones y aceleración automática de la fase iónica posterior al tránsito electrónico.

3. **Pipeline de Tablas de Gas LXCat v2 (`shared/lxcat.py`, `shared/lxcat_readers/`, `shared/lxcat_convert.py`)**
   - Seis lectores dedicados por formato (LXCat clásico, LXCat3 JSON, BOLSIG+, LoKI-B, Magboltz y CSV experimental con mapa), conversiones exactas *bulk*/*flux* y PT/SST, interpolación PCHIP log-log monótona por tramos, rangos válidos por columna, tablas locales de $\delta(E/N)$, $\sigma(E/N)$ y presión 2D en Numba y TF-XLA.
   - **Carga en GUI frente a CLI:** al arrancar, la GUI autocarga `shared/gas_data/*.json` (excepto `TEMPLATE_*`) con `overwrite=True` y muestra en la barra lateral cualquier archivo que falle; la CLI **no** autocarga `shared/gas_data/` (requiere `--gas-table <archivo.json>`). Cada corrida registra la tabla usada y su SHA-256 en `manifest["gas_table_provenance"]`.

4. **Arquitectura Dual Orientada a Hardware**
   - `cpu_version/`: Optimizado para **ASUS Zenbook DUO UX8407** (Intel Core Ultra 9 386H, 16 hilos, 32 GB RAM) con motores de cómputo (backends) `float64` en Numba `@njit(parallel=True)` y TensorFlow XLA `@tf.function(jit_compile=True)`, además de semáforos de malla Verde/Ámbar/Rojo (`≤ 512×1024`, `≤ 1024×2048`, `> 1024×2048`).
   - `gpu_version/`: Kernels vectorizados `float64` en TensorFlow XLA / NVIDIA CUDA para mallas `2048×4096+`, solucionador de Poisson GPU FFT-DST + `tf.linalg.tridiagonal_solve` y motor de barrido multiparámetro simultáneo de tamaño `batch_size` (`gpu_version/batch_sweep.py`).

5. **Interfaz Gráfica Interactiva (`/gui`) y Ajuste Inverso `SIMAV-Fit` (`simav_fit/`)**
   - Construida con **Streamlit + Plotly**, con paneles de Hardware y Malla (con vista previa en vivo de la malla estirada y del haz `1/e²`), Láser de 355 nm y Cátodo de Al₂O₃, Gas/Enjambre/Circuito, Carga Espacial (Poisson 2D) y pestaña **SIMAV-Fit** para ajuste inverso multifidelidad con corrección de defecto amortiguada, línea base constante/lineal, enmascaramiento automático de saturación, búsqueda global+Brent de $t_0$, verificación automática de malla duplicada, propagación de calibraciones ($d$, $\tau_{RC}$, $p$, $T$) y covarianza sándwich AR(1).
   - **Nota sobre paralelismo en Linux / Docker (SIMAV-Fit):** el cálculo paralelo de Jacobianos utiliza `mp_context="spawn"` y ajusta automáticamente `--numba-threads-per-worker` a `max(1, núcleos_disponibles // workers)` (respetando `os.sched_getaffinity` en `taskset`/Docker, con aviso si `workers × hilos > núcleos_disponibles`).
   - **Nota sobre Durbin–Watson con ruido correlacionado (`dw_threshold_basis`):** cuando el ruido del pretrigger está autocorrelacionado ($\rho_1 > 0.10$), SIMAV-Fit evalúa DW sobre residuos preblanqueados AR(1) y además escala el umbral con $N_{\text{eff}} = N_{\text{fit}}/\text{infl}$, por lo que la prueba DW es intencionalmente **conservadora** frente a falsos positivos (registrado en `dw_threshold_basis` en el reporte JSON). Mantenga `--baseline auto` por omisión para detectar deriva lineal por F/BIC aun con ruido correlacionado.
   - **Nota experimental sobre saturación en trazas promediadas (SIMAV-Fit):** se recomienda que el grupo anote el **nivel de saturación del digitalizador** en cada adquisición y lo declare explícitamente mediante `--saturation-level <valor>` (p. ej. `--saturation-level 0.95mA`, `--saturation-margin 0.02`) en la CLI o en la pestaña SIMAV-Fit de la GUI, ya que al promediar varios disparos recortados el tope pierde su planicidad exacta.
   - **Verificación de malla duplicada en GUI frente a CLI:** cuando $|\Delta D_L| > 1\sigma$ (`malla insuficiente`), la CLI (`simav_axisimetrico.py fit`) **aborta** con `MeshInsufficientError`, mientras que la pestaña SIMAV-Fit de la GUI corre con `abort_on_insufficient_mesh=False` (no aborta; muestra una alerta de error en pantalla para que el usuario inspeccione el ajuste y refine la malla).

## Inicio Rápido

### Opción A — Instaladores para Windows (Recomendado para PCs de Laboratorio y Laptops)
Ejecute el asistente de instalación versionado construido desde un commit/etiqueta limpia con `python packaging/build_installers.py --commit <tag>` en `dist/`:
- **Edición CPU (Zenbook UX8407 / PCs estándar con Windows):** `dist\SIMAV_AXISIMETRICO_CPU_Installer_v1.5.3.exe` (versiones previas archivadas en `dist\archive\`, p. ej. `v1.5.2`)
- **Edición GPU (Estaciones de trabajo con NVIDIA CUDA):** `dist\SIMAV_AXISIMETRICO_GPU_Installer_v1.5.3.exe`

Ambos instaladores admiten instalación desatendida:
```powershell
dist\SIMAV_AXISIMETRICO_CPU_Installer_v1.5.3.exe --silent --install-dir "C:\SIMAV_AXISIMETRICO_CPU"
```

### Opción B — Contenedores Docker (Recomendado para Servidores GPU Linux y HPC)
```bash
# Edición CPU (GUI en http://localhost:8501)
docker compose up --build simav-axisimetrico-cpu

# Edición GPU NVIDIA CUDA (GUI en http://localhost:8502)
docker compose up --build simav-axisimetrico-gpu
```

### Opción C — Entorno Local de Python / Conda
```bash
pip install -r requirements-cpu.txt       # o requirements-gpu.txt en Linux CUDA
python simav_axisimetrico.py gui          # Iniciar interfaz gráfica interactiva
python simav_axisimetrico.py verify       # Ejecutar casos de referencia de de Urquijo (2007)
pytest -v                                 # Ejecutar la suite completa de pruebas automatizadas
```

Consulte [docs/es/Estrategia_de_Portabilidad.md](docs/es/Estrategia_de_Portabilidad.md) para una comparación completa de las estrategias de despliegue.
