# SIMAV_AXISIMETRICO — Estrategia de Portabilidad y Despliegue en Múltiples Equipos

*English version: [packaging/PORTABILITY_STRATEGY.md](../../packaging/PORTABILITY_STRATEGY.md)*

Este documento evalúa las estrategias de despliegue para exportar **SIMAV_AXISIMETRICO** (Suite de Simulación Axisimétrica 2D de Townsend Pulsado Resuelto en el Tiempo del ICF-UNAM) a laptops de colaboradores, estaciones de trabajo de laboratorio y servidores de cómputo con GPU.

## Matriz de Evaluación de Estrategias

| Estrategia | Reproducibilidad | Tamaño | Soporte GPU / CUDA | Facilidad para no programadores | Mejor caso de uso |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Instaladores nativos para Windows (`.exe`)** *(Recomendado para PCs de laboratorio y laptops)* | Alta (ruedas fijadas + `.venv` aislado) | **~12–20 MB** cada uno | Detecta GPU NVIDIA + aprovisiona CUDA vía WSL2 / Docker | **Máxima** (asistente de doble clic + accesos directos en Escritorio y Menú Inicio) | Equipos de escritorio y laptops con Windows 10/11 (p. ej. ASUS Zenbook DUO UX8407, PCs de laboratorio en ICF-UNAM) |
| **2. Contenedores Docker / OCI (`Dockerfile.cpu`, `Dockerfile.gpu`)** *(Recomendado para servidores GPU y HPC Linux)* | **Máxima** (SO + CUDA + cuDNN + Python idénticos bit a bit) | ~1.8 GB (CPU) / ~5.5 GB (GPU) | **Óptimo** (`tensorflow:2.18.0-gpu` + NVIDIA Container Toolkit, sin conflictos de controladores/cuDNN) | Moderada (requiere Docker Desktop / Apptainer) | Servidores Linux con GPU (RTX / A100 / H100), Windows + Docker Desktop con WSL2, clústeres HPC |
| **3. Conda / Mamba / `venv` + `pyproject.toml`** | Alta | < 2 MB (código fuente) | Nativo en Linux (`tensorflow[and-cuda]`) | Orientado a desarrolladores | Colaboradores de investigación que editan directamente la física o las tablas de parámetros de enjambre |
| **4. Paquete monolítico PyInstaller sin conexión** | Alta | 800 MB (CPU) / >2.5 GB (GPU — supera el límite PE de 2 GB de Windows) | Deficiente (las DLL de CUDA/cuDNN no son portables entre versiones de controlador) | Alta (descomprimir y ejecutar), pero propenso a falsos positivos de antivirus | Equipos aislados exclusivamente con CPU |

## Arquitectura Híbrida Recomendada (Implementada)

1. **Instaladores para Windows (`dist/SIMAV_AXISIMETRICO_CPU_Installer.exe` y `dist/SIMAV_AXISIMETRICO_GPU_Installer.exe`)**:
   - Compilados con PyInstaller (`python packaging/build_installers.py`) como asistentes gráficos compactos e independientes para Windows (compatibles tanto con interfaz gráfica interactiva como con despliegue silencioso `--silent`).
   - Empaquetan el código fuente completo de SIMAV_AXISIMETRICO (`simav_axisimetrico_payload.zip`), detectan el hardware local (CPU/RAM/GPU), crean un entorno `.venv` aislado con dependencias fijadas, generan accesos directos en el Escritorio y el Menú Inicio (`SIMAV_AXISIMETRICO (CPU)` / `SIMAV_AXISIMETRICO (GPU)`), crean lanzadores de interfaz (`Launch_SIMAV_AXISIMETRICO_GUI.bat`), línea de comandos (`simav_axisimetrico_cli.bat`) y desinstalador (`Uninstall_SIMAV_AXISIMETRICO.bat`), y ejecutan una prueba de autodiagnóstico al concluir la instalación.
   - **Nota técnica sobre TensorFlow + CUDA en Windows:** A partir de TensorFlow ≥ 2.11, el soporte oficial de aceleración GPU CUDA se proporciona a través de **Linux / WSL2 / Docker** (TensorFlow nativo en Windows se ejecuta solo en CPU). Por ello, `SIMAV_AXISIMETRICO_GPU_Installer.exe` detecta `nvidia-smi`, instala de inmediato el entorno local de GUI/CLI **y** genera scripts listos para usar (`setup_wsl2_cuda.sh` y `Launch_SIMAV_AXISIMETRICO_GPU_Docker.bat`) para habilitar la aceleración CUDA XLA sin configuración manual de CUDA/cuDNN.
2. **Contenedores Docker (`Dockerfile.cpu`, `Dockerfile.gpu`, `docker-compose.yml`)**:
   - Arranque reproducible en un solo comando en Linux, macOS y Windows con WSL2:
     - CPU: `docker compose up simav-axisimetrico-cpu` → abrir `http://localhost:8501`
     - GPU: `docker compose up simav-axisimetrico-gpu` → abrir `http://localhost:8502`
3. **Entornos estándar de Python / Conda (`pyproject.toml`, `requirements-*.txt`, `requirements-*.lock`, `environment-*.yml`)**:
   - Compatibles con `pip install -e .`, `pip install -r requirements-cpu.lock` y `conda env create -f environment-cpu.yml` / `environment-gpu.yml`.
