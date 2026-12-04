# SIMAV_AXISIMETRICO — Traspaso del Modelo y Hoja de Ruta de Desarrollo

*English version: [docs/MODEL_HANDOFF_AND_ROADMAP.md](../MODEL_HANDOFF_AND_ROADMAP.md)*

**Proyecto:** Suite de Simulación Axisimétrica 2D de Townsend Pulsado Resuelto en el Tiempo (TRT) (`SIMAV_AXISIMETRICO`)  
**Institución:** Instituto de Ciencias Físicas, Universidad Nacional Autónoma de México (ICF-UNAM)  
**Referencia base:** J. de Urquijo et al., *IEEE Trans. Plasma Sci.*, Vol. 35, No. 5, pp. 1204–1209 (2007)

---

## 1. Resumen de Arquitectura y Responsabilidad por Módulo

| Directorio / Archivo | Responsabilidad | Puntos de entrada clave |
| :--- | :--- | :--- |
| `shared/constants.py` | Constantes SI CODATA, conversiones de unidades, energía de fotón a 355 nm ($h\nu = 3.4925\text{ eV}$, $1.7871\times 10^{15}\text{ fotones/mJ}$) | `gas_number_density`, `pulse_energy_to_photons` |
| `shared/config.py` | Dataclasses tipadas (`MeshConfig`, `LaserCathodeConfig`, `SwarmConfig`, `CircuitConfig`, `SpaceChargeConfig`, `NumericsConfig`, `SimulationResult`) | `SimulationConfig`, `LaserCathodeConfig.n0_volume_pairs` |
| `shared/grid.py` | Malla cilíndrica estirada $(r, z)$ de volúmenes finitos (núcleo radial `r <= 1.2 D` con estiramiento geométrico suave; refinamiento axial opcional alrededor de `z_0`) y resguardos de hardware para Zenbook UX8407 | `CylindricalGrid`, `assess_hardware_mesh` |
| `shared/cathode.py` | Perfil radial gaussiano en cátodo $S_r(r)$, pulso temporal de la Ec. (7) $S_t(t)$, probabilidad de escape de Thomson–Loeb $P_{\text{esc}}$ y fuente de cuerda transversal promediada por celda $S_{rz}(r, z)$ | `radial_profile_fv_cells`, `transverse_chord_source_2d`, `compute_escape_probability` |
| `shared/circuit.py` | Integral exacta de corriente inducida (Sato / Shockley–Ramo) a partir de flujos en caras (compatible con $\Delta z_j$ uniforme y estirada) + filtro exponencial del circuito RC | `sato_current_from_face_fluxes`, `apply_rc_circuit_filter` |
| `shared/swarm_presets.py` | Tablas de parámetros de enjambre con splines cúbicos (`SF6`, `N2`, `CO2`, `Ar`) y presets exactos de las Figs. 1–9 de de Urquijo (2007) | `GAS_SWARM_TABLES`, `get_deurquijo_2007_presets` |
| `shared/reference_1d.py` | Oráculos independientes 1D (deriva-reacción MUSCL-van Leer + Crank–Nicolson acoplado al flujo) para verificación | `run_1d_drift_reference`, `run_1d_flux_coupled_electron_reference` |
| `cpu_version/` | Motores de cómputo (backends) Numba JIT paralelo y TensorFlow XLA CPU de 16 hilos; solucionador de Poisson cilíndrico 2D exacto (DST-II/DST-I y modos propios radiales en $z$ estirada) | `TRT2DCPUSolver`, `CylindricalPoissonCPU`, `TRT2DTFXLACPU` |
| `gpu_version/` | Motor de cómputo CUDA/TF-XLA `float64`, solucionador de Poisson GPU FFT-DST / modos propios + `tf.linalg.tridiagonal_solve` y barrido vectorizado por lotes `(B, Nr, Nz)` | `TRT2DGPUSolver`, `CylindricalPoissonTF`, `run_gpu_parameter_sweep` |
| `gui/app.py` | Interfaz gráfica Streamlit + Plotly con 4 paneles de control, vista previa en vivo de malla/fuente de cuerda, mapas de calor 2D reflejados e insignia de advertencia de simetría por carga espacial | `python simav_axisimetrico.py gui` |
| `docs/` | Manual técnico en LaTeX (`ICF_UNAM_TRT2D_Manual.tex` / `.pdf`), guía de migración, traducciones al español en `docs/es/` y este documento | `docs/ICF_UNAM_TRT2D_Manual.pdf` |
| `packaging/` y `dist/` | Evaluación de portabilidad, compilador PyInstaller, Dockerfiles, manifiestos Conda/pip e instaladores ejecutables de Windows CPU y GPU | `dist/SIMAV_AXISIMETRICO_CPU_Installer.exe`, `dist/SIMAV_AXISIMETRICO_GPU_Installer.exe` |

---

## 2. Módulo de Láser Gaussiano Transversal Parametrizado por Energía

### Detalles Físicos y de Implementación
- **Modos de excitación (`LaserCathodeConfig.excitation_mode`):**
  1. `axial_cathode`: Fotoemisión estándar en el cátodo en $z = 0$ (totalmente compatible con los casos de referencia del artículo de 2007).
  2. `transverse_volume`: Láser gaussiano transversal fuera del cátodo que cruza la cámara perpendicularmente a $\hat{\mathbf{z}}$ a altura axial $z_0 \in (0, d)$ (por defecto `1.5 cm` en una separación de `3.0 cm`).
  3. `hybrid_volume_cathode`: Creación simultánea de pares en volumen ($N_{0,\text{vol}}$) y fotoemisión por luz dispersa en el cátodo ($N_{0,\text{cath}} = f_{\text{stray}} N_{0,\text{vol}}$) en $z = 0$.
- **Conversión de energía a pares:**
  - Número de fotones a $\lambda = 355\text{ nm}$: $N_{\text{ph}} = E_{\text{pulse}} / (h c / \lambda) \approx 1.7871 \times 10^{15}\text{ fotones/mJ}$.
  - Rendimiento de pares: $N_0 = \eta_{\text{vol}}\,N_{\text{ph}}(E_{\text{ref}})\,(E_{\text{pulse}} / E_{\text{ref}})^m$, compatible con procesos lineales de un fotón ($m = 1$, por defecto $\eta_{\text{vol}} = 10^{-9}\text{ pares/fotón}$) y procesos cuadráticos REMPI 1+1 de impurezas traza ($m = 2$).
- **Fuente de cuerda exacta libre de desbordamiento (`shared/cathode.py::transverse_chord_source_2d`):**
  $$S_{rz}(r, z) = C_{\text{norm}}\,\operatorname{i0e}\!\left(\frac{4 m r^2}{D^2}\right)\exp\!\left(-\frac{8 m (z - z_0)^2}{D^2}\right)$$
  evaluada mediante `scipy.special.i0e` ($e^{-x} I_0(x)$) e integrada por cuadratura de Gauss–Legendre de 4 puntos en cada celda de volúmenes finitos $(i, j)$, con $C_{\text{norm}}$ normalizada sobre los volúmenes discretos $A_i \Delta z_j$ de modo que $\sum_{i,j} S_{rz}(r_i, z_j) A_i \Delta z_j = 1$ a precisión de máquina `float64`.
- **Inyección simétrica con neutralidad de carga y refinamiento axial:**
  - Inyecta $+S_{\text{vol}}(r, z, t) = N_0 S_{rz}(r, z) S_t(t)$ de forma idéntica en `n_e` y `n_p` (conservando carga neta $\rho = 0$ en el instante de creación).
  - Refina automáticamente $\Delta z_j$ alrededor de $|z - z_0| \le 1.2 D$ (`MeshConfig.refine_z_around_z0 = True`), soportado en todos los kernels Numba, TF-XLA, integrales de Sato y solucionadores de Poisson 2D en malla $z$ estirada (`CylindricalPoissonCPU` y `CylindricalPoissonTF`).

### Controles de la Interfaz Gráfica y Criterio de Validez de Simetría por Carga Espacial
- **Panel 2 de la GUI (`gui/app.py`):** Expone el selector de modo de excitación, energía del pulso ($E_{\text{pulse}}$ en mJ o µJ), rendimiento $\eta_{\text{vol}}$, orden de fotoionización $m \in \{1, 2\}$, diámetro $1/e^2$ $D = 2 w_0$ [mm], duración FWHM [ns], control deslizante de altura axial $z_0 \in [0.05, d - 0.05]\text{ cm}$, telemetría en vivo de $N_{\text{ph}}$ y $N_0$, y mapa de calor 2D de $S_{rz}(r, z)$.
- **Criterio de validez de simetría:**
  - **Régimen de Townsend sin carga espacial (Poisson desactivado):** El promediado azimutal del haz gaussiano transversal 3D es **matemáticamente exacto** para la corriente inducida (Sato / Shockley–Ramo) y la señal de osciloscopio $I_{\text{meas}}(t)$ (véase Teorema 1.1 en `docs/es/Manual_Tecnico_SIMAV_AXISIMETRICO.pdf`).
  - **Régimen con carga espacial (Poisson activado):** El acoplamiento no lineal de deriva $\nabla\cdot(\mu_k n_k \mathbf{E})$ no conmuta con el promediado azimutal ($\langle n_k \mathbf{E}\rangle_\theta \ne \langle n_k\rangle_\theta \langle \mathbf{E}\rangle_\theta$). Cuando `excitation_mode != "axial_cathode"` y $\max|\mathbf{E} - \mathbf{E}_0|/|\mathbf{E}_0| > 2\%$, `SimulationResult.azimuthal_symmetry_warning` se activa en `True` y la GUI muestra una insignia de advertencia visible.

---

## 3. Hoja de Ruta Recomendada para Desarrollo Futuro

1. **Ajuste inverso de parámetros de enjambre (Levenberg–Marquardt / Evolución Diferencial):**
   - Envolver `run_gpu_parameter_sweep` o `run_cpu_simulation` en un optimizador de mínimos cuadrados no lineales para ajustar directamente las formas de onda experimentales de osciloscopio $V_{\text{meas}}^{\text{exp}}(t)$ del ICF-UNAM y determinar $(\alpha/N, \eta/N, \delta/N, \sigma/N, v_e, D_L, v_p, v_n)$, cumpliendo la perspectiva planteada en la Sección IV de de Urquijo et al. (2007).
2. **Módulo cartesiano 3D completo `(x, y, z)` con carga espacial (solo GPU):**
   - Para pulsos láser transversales de alta energía que excedan el criterio de distorsión de campo $>2\%$ (por ejemplo, iniciación de streamers inducidos por láser), implementar un solucionador 3D en GPU FFT-Poisson + MUSCL reutilizando las tablas de gases y la formulación de corriente de Sato de `shared/`.
3. **Química iónica extendida y acoplamiento de fotoionización:**
   - Ampliar el sistema de 4 especies a redes de reacción arbitrarias de $N$ especies (por ejemplo, $\mathrm{SF}_6^- \to \mathrm{SF}_5^- + \mathrm{F}$, ionización de Penning en mezclas $\mathrm{Ar}/\mathrm{N}_2$ y fotoionización de Helmholtz en gas para transición a streamer).
4. **Importador directo de LXCat:**
   - Añadir un analizador en `shared/swarm_presets.py` para cargar archivos `.txt` tabulados estándar de LXCat / Magboltz / BOLSIG+ directamente desde la interfaz gráfica.
