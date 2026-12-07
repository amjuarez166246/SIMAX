# Criterios para Congelar las Tablas de Gas de SF₆, N₂, CO₂ y Ar (Cierre de M9)

**Proyecto:** SIMAV_AXISIMETRICO (ICF-UNAM)
**Referencia:** Auditoría A03 (Sección E1.1) y Hallazgo M9 de la Auditoría A01
**Estado:** Criterios de validación implementados en código (`shared/lxcat.py`, `shared/lxcat_readers/`, `shared/lxcat_convert.py`, `gui/app.py`). La selección final de fuentes científicas y la aprobación de cada gas-pack corresponde al grupo de investigación del ICF-UNAM.

---

## Propósito

Las cuatro tablas de gas integradas actualmente en `shared/swarm_presets.py` (`SF6`, `N2`, `CO2`, `Ar`) permanecen **numéricamente intactas** y marcadas con `verification_status="unverified"` (Hallazgo M9). Para sustituirlas o congelar gas-packs oficiales en `shared/gas_data/*.json` bajo esquema `2.0`, cada gas debe cumplir los **seis criterios** siguientes antes de pasar a estado verificado.

---

## Criterio 1 — Jerarquía de fuentes (procedencia por columna)

Cada columna de un gas-pack v2 declara su propia procedencia (`source`, `doi`, `download_date`, `file_sha256`, `transport_definition`, `townsend_definition`, `uncertainty`), siguiendo el orden de prioridad:

1. **Mediciones de Townsend pulsado de la base UNAM en LXCat** (o mediciones directas del ICF-UNAM) para $W$ (velocidad de deriva *bulk*), $N D_L$ (difusión longitudinal), y $\alpha/N$, $\eta/N$ (o $\alpha_{\text{eff}}/N = (\alpha - \eta)/N$).
2. **Otra base experimental medida** (ETHZ, Dutton, LAPLACE) para rellenar huecos en $E/N$ donde falten mediciones UNAM.
3. **BOLSIG+ o Magboltz** con un conjunto de secciones eficaces explícitamente citado (DOI, versión y fecha de descarga de LXCat), empleado únicamente para $N D_T$ y para extender el rango en $E/N$ donde no haya datos experimentales.

**Reglas físicas adicionales (verificadas por `validate_gas_table`):**
- **Mezclas de gases:** las tablas electrónicas deben provenir de mediciones de la mezcla o de un solucionador de Boltzmann corrido para esa composición exacta; **nunca** de un promedio lineal de gases puros (`mixture_electron_source` no puede ser `"linear_average"`).
- **Movilidades iónicas ($K_{0,p}, K_{0,\nu}, K_{0,ns}$):** LXCat cubre únicamente electrones; la fuente iónica debe citarse en `ion_mobility_source`, preferiblemente dependiente de $E/N$ (`K0_p_en`, `K0_nu_en`, `K0_ns_en`). La ley de Blanc (`blanc_law_applied=True`) solo es válida si se declara explícitamente `ion_species`.
- **Consistencia de definiciones (`validate_table_model_consistency`):**
  - `bulk` + `pulsed_townsend` $\leftrightarrow$ `reaction_mode="standard_drift"`.
  - `flux` + `steady_state_townsend` $\leftrightarrow$ `reaction_mode="flux_coupled_2007"`.
  - `flux` + `pulsed_townsend` con `flux_coupled_2007`: emite aviso en modo `unverified` y error bloqueante en modo verificado, salvo que la procedencia documente explícitamente `flux_pt_justification` (p. ej. $4D_L\nu/W^2 \ll 1$).
  - Combinaciones `mixed` o `unspecified` son **error bloqueante** en modo `verified` (y en el botón "Run" de la GUI).
  - Las conversiones explícitas residen en `shared/lxcat_convert.py` (con aviso automático cuando $x = 4D_L\nu/W^2 > 0.2$):
    - $w_{\text{flux}} \approx W_{\text{bulk}} - (\alpha - \eta) D_L$,
    - $\alpha_{\text{SST}} = \dfrac{W - \sqrt{W^2 - 4 D_L \nu}}{2 D_L} = \dfrac{2\nu}{W + \sqrt{W^2 - 4 D_L \nu}}$,
    - $\nu = \alpha_{\text{SST}} W - D_L \alpha_{\text{SST}}^2$.

---

## Criterio 2 — Rango mínimo de $E/N$

| Gas | Rango mínimo requerido de $E/N$ [Td] | Notas |
|---|---|---|
| **SF₆** | **100 – 600 Td** | Cubre el campo crítico $(E/N)_{\text{crit}} \approx 361\text{ Td}$ y márgenes de distorsión por carga espacial; se recomienda $K_{0,i}(E/N)$ y $\delta/N(E/N)$ dependientes de campo. |
| **N₂** | **50 – 400 Td** | Gas de referencia no electronegativo ($\eta = 0$). |
| **CO₂** | **50 – 400 Td** | Incluye región de captura y de ionización neta. |
| **Ar** | **10 – 300 Td** | Gas noble de referencia; verificar $D_L/D_T$ fuertemente anisótropo. |

Cada columna conserva su rango válido independiente en `column_ranges`; en modo `verified`, consultar $E/N$ fuera del rango de **cualquier** columna lanza `ValueError`. La interpolación oficial del esquema v2 es **PCHIP monótona en escala log-log** (`interp_method="pchip_loglog"`), evitando oscilaciones y valores negativos.

---

## Criterio 3 — Contraste independiente entre fuentes

- En **≥ 80 % de los puntos** de la malla común de $E/N$, $W$ y $\alpha - \eta$ deben concordar con una **segunda fuente independiente** dentro de la incertidumbre combinada $\sigma_{\text{comb}} = \sqrt{\sigma_1^2 + \sigma_2^2}$.
- Toda discrepancia fuera de la incertidumbre combinada (por ejemplo, diferencias entre definiciones *bulk* y *flux* a alto $E/N$ o efectos de presión a tres cuerpos) debe documentarse en el campo `notes` del gas-pack.

---

## Criterio 4 — Prueba de cierre experimental con SIMAV-Fit

- Antes de congelar un gas-pack, debe validarse con **SIMAV-Fit** (`simav_axisimetrico.py fit`) reproduciendo **3 a 5 formas de onda experimentales** medidas en el experimento de Townsend pulsado del ICF-UNAM con bondad de ajuste **$\chi^2/\text{gl} \le 2$** (sin residuo sistemático de Durbin–Watson $< 1$ fuera de la máscara de disparo) y verificación de malla duplicada aprobada.

---

## Criterio 5 — Procedimiento de congelado y trazabilidad

Un gas-pack congelado debe cumplir simultáneamente:

1. `verification_status` establecido en `"verified_lxcat"` o `"experimental_icf_unam"`.
2. **Revisión por dos integrantes del grupo** registrada en `provenance.reviewers` (lista de `{"name": "...", "date": "YYYY-MM-DD"}`).
3. Etiqueta de Git dedicada por gas-pack: **`gaspack-<gas>-v1.0`** (por ejemplo, `gaspack-sf6-v1.0`).
4. El hash **`content_sha256`** del contenido numérico del gas-pack queda **fijado en una prueba automatizada** en `tests/` para impedir alteraciones silenciosas.
5. Cualquier modificación posterior a los arreglos numéricos obliga a publicar una **versión nueva** del gas-pack (`v1.1`, `v2.0`, etc.), sin reescribir la etiqueta anterior.

---

## Criterio 6 — Citación y permisos de LXCat

- Todo gas-pack basado en LXCat debe citar explícitamente el **nombre de la base**, la **URL exacta**, el **conjunto de secciones eficaces**, el **solucionador de Boltzmann** y la **fecha de descarga** (`lxcat_download_date`).
- Si las tablas descargadas de LXCat van a distribuirse **dentro de los instaladores** (`dist/SIMAV_AXISIMETRICO_*_Installer_v*.exe`), se requiere **permiso escrito del propietario de la base** (UNAM para la base UNAM) y **notificación a LXCat** conforme a sus términos de distribución.

---

## Carga automática en GUI frente a CLI

- **GUI (`gui/app.py`):** al iniciarse, carga automáticamente todos los archivos `shared/gas_data/*.json` (excepto `TEMPLATE_*`) con `overwrite=True`, de modo que un gas-pack oficial en esa carpeta reemplaza en la interfaz a la tabla integrada sin editar `shared/swarm_presets.py`. Si algún archivo falla al leerse o validarse, la GUI muestra explícitamente el nombre del archivo y el motivo del error en la barra lateral sin abortar la carga del resto.
- **CLI (`simav_axisimetrico.py`):** **no** autocarga `shared/gas_data/`; para usar un gas-pack externo debe pasarse `--gas-table <ruta.json>` explícitamente.
- **Trazabilidad:** en ambos modos, el manifiesto de corrida (`manifest["gas_table_provenance"]`) registra el nombre de la tabla efectivamente utilizada, su estado de verificación y su hash `content_sha256`.

---

## Fixtures reales pendientes del grupo

Para activar las pruebas de integración reales en `tests/test_lxcat_v2.py` (actualmente en estado `xfail`), depositar en `tests/fixtures/gas_data/` un archivo real sin editar por cada formato listado en `tests/fixtures/gas_data/README.md`.
