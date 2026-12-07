# Estructura del proyecto SIMAV_AXISIMETRICO (v1.5.0)

*Mapa actualizado en la Auditoría A04, 7 de diciembre de 2026. Enlazado desde `README_ES.md`.*

## Raíz

Lo que está en la raíz es lo que necesitan `pyproject.toml`, `pytest`, los `Dockerfile.*`, `packaging/build_installers.py` y los instaladores. **No mover.**

```
Simav 3D/
├── simav_axisimetrico.py        Punto de entrada: run, verify, fit, gui, gas-tables, validate-gas, import-gas, --version
├── simav3d.py                   Alias de compatibilidad con el nombre anterior
├── pyproject.toml               Versión (1.5.0) y paquetes instalables
├── requirements-cpu.txt / .lock, requirements-gpu.txt / .lock, requirements-gpu-docker.lock
├── environment-cpu.yml, environment-gpu.yml
├── Dockerfile.cpu, Dockerfile.gpu, docker-compose.yml
├── README.md (inglés), README_ES.md (español)
├── ESTRUCTURA_DEL_PROYECTO.md   Este mapa
├── .gitignore, .gitattributes (finales de línea LF)
│
├── shared/                      Núcleo común a todos los motores
│   ├── config.py                SimulationConfig y validación (malla, láser, gas, circuito, carga espacial, numéricos)
│   ├── grid.py                  Malla cilíndrica estirada en r y refinada en z0
│   ├── cathode.py, circuit.py   Fotoemisión y retrodifusión; corriente de Sato y filtro RC
│   ├── swarm_presets.py         Casos de referencia de 2007, tablas de gas integradas (M9) y GasSwarmTable
│   ├── lxcat.py                 Esquema gas-pack v1/v2, procedencia, validación, matriz de consistencia
│   ├── lxcat_readers/           Lectores por formato (LXCat, LXCat3 JSON, BOLSIG+, LoKI-B, Magboltz, CSV con mapa)
│   ├── lxcat_convert.py         Conversiones bulk↔flux y PT↔SST
│   ├── manifest.py              Manifiesto reproducible de cada corrida
│   ├── analytical.py, reference_1d.py, verification.py   Soluciones de referencia y suite verify (9 casos)
│   └── gas_data/                Gas-packs JSON que la GUI carga al iniciar (hoy solo la plantilla)
├── cpu_version/                 Motores Numba y TensorFlow-XLA en CPU, Poisson 2D, solucionador principal
├── gpu_version/                 TensorFlow-XLA en GPU y barridos por lotes
├── simav_fit/                   Ajuste inverso SIMAV-Fit (10 módulos: io → export)
├── gui/                         Interfaz Streamlit (app.py), incluida la pestaña SIMAV-Fit
├── packaging/                   Construcción de instaladores (git archive, SHA-256 por archivo)
├── tests/                       Pruebas automáticas (pytest); fixtures/gas_data/ espera archivos reales del grupo
│
├── docs/                        Documentación (se incluye en el instalador)
│   ├── *.md, *.tex, *.pdf       Auditorías A01–A04, tareas para Antigravity, bitácora, guías en inglés
│   └── es/                      Manual técnico, guía de instalación, reportes y presentaciones en español
├── explicacion/                 Material didáctico (tutoriales 01–03, figuras, presentación del método)
├── verification_results/        Evidencia: suite verify y carpetas por auditoría (audit_A03/, audit_A04/, …)
├── ajuste_datos_experimentales/ Notas y guiones sobre el ajuste de datos (antecedente de SIMAV-Fit)
├── dist/                        Instaladores vigentes _v1.5.0.exe; archive/ con versiones previas
├── logs/                        Bitácoras de compilación y pruebas de Antigravity (ignorada por git)
├── archivo_historico/           Copias y respaldos que estaban sueltos en la raíz (ver su LEEME.md)
└── electrodeless explanation/   Manuscrito Physica Scripta (no se modifica)
```

## Qué va a dónde

| Si vas a… | Usa |
|---|---|
| Correr una simulación o la GUI | `python simav_axisimetrico.py run …` / `gui` |
| Ajustar formas de onda | `python simav_axisimetrico.py fit --data …` o la pestaña SIMAV-Fit |
| Importar una tabla de gas | `import-gas` (estado `unverified` por omisión) y `docs/es/Criterios_Tablas_de_Gas.md` |
| Aprender el modelo | `explicacion/01_…`, `02_…`, `03_…` |
| Revisar el estado de calidad | `docs/es/Auditoria_A04_Final_v1.5.0_SIMAV_AXISIMETRICO.md` |
| Pedir mejoras a Antigravity | `docs/ANTIGRAVITY_TASKS_A04_MEJORAS.md` |
| Guardar evidencia de una auditoría nueva | `verification_results/audit_A0N/` |
| Guardar respaldos o duplicados | `archivo_historico/` (sin borrar) |

## Reglas que conviene mantener

1. Los paquetes Python y los puntos de entrada se quedan en la raíz. `packaging/build_installers.py` empaqueta las carpetas `shared`, `cpu_version`, `gpu_version`, `gui`, `simav_fit`, `tests` y `docs`, más los archivos de configuración de la raíz.
2. Todo lo que se agregue a `docs/` entra al instalador. Los PDF de terceros (por ejemplo, artículos con derechos de autor) van en `archivo_historico/referencias/`.
3. Los respaldos binarios (`.zip`, `.tar.gz`) van en `archivo_historico/respaldos_zip/`, excluido de git.
4. No se borra nada del usuario: lo que sobra se mueve a `archivo_historico/` o a `_to_delete/`.
