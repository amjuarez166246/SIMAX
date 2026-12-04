# Antigravity work plan — fixes, rename to SIMAV_AXISIMETRICO, Spanish documentation

This file is the agent's brief. Run it in three phases, in this order. Phase A uses the line numbers in the audit, so do it before Phase B renames files. Phase C translates the fixed and renamed documentation.

Source of truth for Phase A: `docs/SIMAV3D_AUDIT_REPORT_2026-12-04.md`. Its IDs are C1, M1–M9, m1–m14, E1–E5 and patches P1–P8.

---

## Phase 0 — Done by the user before starting (5 minutes)

1. Make a safety copy: zip the whole `Simav 3D` folder somewhere outside OneDrive.
2. Put the folder under git, since there is no repository yet. In Antigravity's terminal, from the project folder:
   ```
   git init
   git add -A
   git commit -m "Baseline before audit fixes (2026-12-04)"
   ```
   Add a `.gitignore` with `__pycache__/`, `.pytest_cache/`, `*.pyc`, `dist/*.exe`, `.venv*/`. Every change can then be reviewed as a diff and undone.
3. Open the folder in Antigravity. Use Planning mode (`/plan`) and the "Request Review" artifact policy, so that every implementation plan waits for your approval.
4. Add the workspace rule below in Antigravity's Customizations → Rules.

### Workspace rule (paste as a Rule)
```
Project: SIMAV_AXISIMETRICO (formerly "Simav 3D"), a 2D axisymmetric (r,z) pulsed-Townsend
simulator, ICF-UNAM. Numba CPU backend is the reference implementation.
- Never change physics outside the task at hand.
- Every bug fix starts with a failing test in tests/, then the fix, then the full suite:
  python -m pytest -q   (until pythonpath is configured: PYTHONPATH=. python -m pytest -q)
- TF-XLA results must match Numba (relative RMS < 1e-3) on the same configuration.
- Do not touch the folder "electrodeless explanation/" (manuscript drafts) or dist/*.exe by hand.
- When a task says DECIDE, stop and ask the user; never choose silently.
- After each task, append one line to docs/AUDIT_PROGRESS.md: date | ID | files | test | result.
```

---

## Phase A — Code fixes from the audit (one Antigravity conversation per item)

Start each conversation with:
> `/plan` Read `docs/SIMAV3D_AUDIT_REPORT_2026-12-04.md`. Implement patch **P1** only, following its "Accept" criterion. Write the acceptance test first and show me that it fails on the current code.

Then repeat for the next patch. Order and expected size:

| Step | Patch | Findings | What you review |
|---|---|---|---|
| A1 | P1 | C1 — TF backend blow-up in ionic phase | new ion-only XLA step; test with Fig. 4 + D_L,e = 1e4 |
| A2 | P2 | M1, m6 — Robin sink double counting | new `back_diffusion_model="robin"`; validation error for the old combination |
| A3 | P3 | M3 — CLI overrides mesh | `--nr/--nz` default None; CLI round-trip test |
| A4 | P4 | M4 — positive-ion anode BC, Fig. 5 reference | **DECIDE:** zero-flux or absorbing anode as default |
| A5 | P7 | M7 — pinned dependencies, pytest config | lock files, `pythonpath` in pyproject, Dockerfile.gpu |
| A6 | P5 | M2 — TF space-charge parity | D_rz terms and tensor rotation in TF; Poisson per RK stage |
| A7 | P6 | M6, M8 — verification suite | Figs. 3/8/9(b) with `verification_results/audit_2026-12-04/independent_reference_1d.py`; Poisson manufactured-solution test |
| A8 | P8 | M5, m1–m14, E1–E5 | batch-sweep validation, FWHM constant, chord-source fixes, GUI config handling, installer quoting |
| A9 | — | M9 — gas tables | **DECIDE:** which cited data source (LXCat database/version) per gas |

Decisions only the user can make (the agent must ask): positive-ion anode BC (A4); whether ε₀ is a mean energy or k_BT (m2); the source of the gas tables (A9); what to do with Fig. 8 as a benchmark (the published curve does not follow from its caption; check the original Fortran input).

Close Phase A with: `python -m pytest -q` all green, `python simav3d.py verify` regenerated, git tag `v1.1-audit-fixes`.

---

## Phase B — Rename "Simav 3D" to SIMAV_AXISIMETRICO

Prompt:
> `/plan` Rename the product from "Simav 3D" to **SIMAV_AXISIMETRICO** following `docs/ANTIGRAVITY_TASKS.md`, Phase B. Show me the full rename map and the list of files before changing anything.

### Rename map

| Item | Old | New |
|---|---|---|
| Product name (titles, GUI, banners, docs) | Simav 3D / Simav3D | SIMAV_AXISIMETRICO |
| CLI script | `simav3d.py` | `simav_axisimetrico.py` (keep `simav3d.py` as a 5-line shim that prints a deprecation notice and calls the new `main()`) |
| pyproject `name` and console script | `simav3d`, `simav3d = "simav3d:main"` | `simav_axisimetrico`, `simav_axisimetrico = "simav_axisimetrico:main"` |
| Conda environments | `simav3d-cpu`, `simav3d-gpu` | `simav-axisimetrico-cpu`, `simav-axisimetrico-gpu` |
| Docker images and services (must be lower case) | `icfunam/simav3d:cpu`, `simav3d-cpu` | `icfunam/simav-axisimetrico:cpu`, `simav-axisimetrico-cpu` (same for gpu) |
| Installers | `Simav3D_CPU_Installer.exe`, `Simav3D_GPU_Installer.exe` | `SIMAV_AXISIMETRICO_CPU_Installer.exe`, `SIMAV_AXISIMETRICO_GPU_Installer.exe` (rebuild with `packaging/build_installers.py`) |
| Default install folders, shortcuts, batch launchers | `Simav3D_CPU`, `Simav 3D (CPU Edition)`, `simav3d_cli.bat` | `SIMAV_AXISIMETRICO_CPU`, `SIMAV_AXISIMETRICO (CPU)`, `simav_axisimetrico_cli.bat` |
| Export file names | `simav3d_config.json`, `simav3d_waveforms.csv`, `simav3d_fields.npz` | `simav_axisimetrico_config.json`, `..._waveforms.csv`, `..._fields.npz` |
| Deployment guide | `docs/Simav3D_Migration_and_Deployment_Guide.tex/.pdf` | `docs/SIMAV_AXISIMETRICO_Migration_and_Deployment_Guide.tex/.pdf` |

### Rules for the rename
- **Do not replace "3D" blindly.** Physics text such as "3D→2D azimuthal reduction", "full 3D (x, y, z) solver" and "3D Gaussian beam" must stay. Only product-name occurrences change. Statements that imply the code itself is 3D must be corrected to "2D axisymmetric (r, z)".
- **Leave historical records unchanged:** `docs/SIMAV3D_AUDIT_REPORT_2026-12-04.md`, `docs/SESSION_LOG_*.md`, `docs/CLAUDE_AUDIT_PROMPT.md`, `verification_results/verification_report.json`, and everything in `electrodeless explanation/`. Add one line at the top of the audit report: "Product renamed to SIMAV_AXISIMETRICO on <date>; file names in this report refer to the pre-rename layout."
- Rebuild the manual and guide PDFs after editing the `.tex` files, with the same engine used before (tectonic).
- The project folder itself (`...\OneDrive\Desktop\Simav 3D`) is renamed by the user at the end, with Antigravity closed. The code does not depend on the folder name.

### Acceptance
- `git grep -n -i -E "simav ?3d|simav3d"` returns only the shim `simav3d.py` and the historical files listed above.
- The test suite passes; `python simav_axisimetrico.py list-presets` and `python simav3d.py list-presets` (shim) both work.
- The GUI title, browser tab, installer wizard and Start-menu entries all show SIMAV_AXISIMETRICO.
- Commit and tag `v1.2-rename`.

---

## Phase C — Spanish versions of the documentation

Prompt:
> `/plan` Create Spanish versions of the documentation following `docs/ANTIGRAVITY_TASKS.md`, Phase C. Translate one document per step and show me the glossary first.

### Documents and target names (English originals stay; Spanish files go to `docs/es/`)

| Original | Spanish version |
|---|---|
| `README.md` | `README_ES.md` (repository root) |
| `docs/ICF_UNAM_TRT2D_Manual.tex` (+ PDF) | `docs/es/Manual_Tecnico_SIMAV_AXISIMETRICO.tex` (+ PDF) |
| `docs/SIMAV_AXISIMETRICO_Migration_and_Deployment_Guide.tex` (+ PDF) | `docs/es/Guia_Migracion_e_Instalacion_SIMAV_AXISIMETRICO.tex` (+ PDF) |
| `docs/MODEL_HANDOFF_AND_ROADMAP.md` | `docs/es/Traspaso_y_Hoja_de_Ruta.md` |
| `packaging/PORTABILITY_STRATEGY.md` | `docs/es/Estrategia_de_Portabilidad.md` |
| `docs/SIMAV3D_AUDIT_REPORT_2026-12-04.md` | `docs/es/Informe_Auditoria_2026-12-04.md` |
| `docs/AUDIT_PROGRESS.md` | keep bilingual (one table) |

### Translation rules
- Formal, neutral technical Spanish (Mexico). No exaggerated adjectives. The text must read as written in Spanish, not as a literal translation.
- Do not translate: equations, code, identifiers, configuration keys, CLI flags, file paths, preset names, bibliographic references, units.
- Keep the decimal point (1.25 × 10⁷), as is usual in Mexico. In LaTeX use `\usepackage[spanish,es-nodecimaldot,es-noshorthands]{babel}` and check in the compiled PDF that no decimal point became a comma.
- Put a cross-link at the top of each pair: "English version: …" / "Versión en español: …".
- Recompile each PDF and fix every LaTeX warning about undefined references.
- Keep the Spanish files in step: any later change to an English document must update its Spanish twin in the same commit (add this to the workspace rule after Phase C).

### Glossary (use consistently; show it before translating)

| English | Spanish |
|---|---|
| Time-resolved pulsed Townsend (TRT) | Townsend pulsado resuelto en el tiempo (TRT) |
| swarm / swarm parameters | enjambre / parámetros de enjambre |
| drift velocity | velocidad de deriva |
| longitudinal / transverse diffusion | difusión longitudinal / transversal |
| ionization coefficient α | coeficiente de ionización α |
| attachment coefficient η | coeficiente de captura electrónica (attachment) η |
| detachment δ | desprendimiento electrónico δ |
| negative-ion stabilization σ | estabilización de iones negativos σ |
| space charge | carga espacial |
| induced (Sato / Shockley–Ramo) current | corriente inducida (Sato / Shockley–Ramo) |
| displacement current | corriente de desplazamiento |
| collector electrode, guard ring | electrodo colector, anillo de guarda |
| escape probability, back-diffusion | probabilidad de escape, retrodifusión |
| boundary condition (Robin, Dirichlet, Neumann) | condición de frontera (Robin, Dirichlet, Neumann) |
| mesh, stretched grid, cell | malla, malla estirada, celda |
| flux limiter, time step, Courant number | limitador de flujo, paso de tiempo, número de Courant |
| order of accuracy, convergence | orden de precisión, convergencia |
| benchmark, acceptance test | caso de referencia, prueba de aceptación |
| backend | motor de cómputo (backend) |
| finding (audit), patch | hallazgo, corrección |

### Acceptance
- Every file in the table exists, compiles (LaTeX) or renders (Markdown) and has the cross-link.
- A spot check of 10 numbers per document shows the same values as the English original.
- Commit and tag `v1.2-es-docs`.

---

## Optional Phase D — Spanish GUI (only if the user asks)

Add a language selector (Español / English) to `gui/app.py` with all user-visible strings in a dictionary file `gui/i18n.py`. Default language: Español.
