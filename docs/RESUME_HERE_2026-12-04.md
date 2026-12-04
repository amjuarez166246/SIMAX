# RESUME HERE — SIMAV_AXISIMETRICO (formerly "Simav 3D")

**Session date:** 2026-12-04 (audit with Claude, 01:41–03:13 Mexico City time)
**Project folder:** `C:\Users\unam1\OneDrive\Desktop\Simav 3D` (to be renamed `SIMAV_AXISIMETRICO` at the end of Phase B)
**Purpose of this file:** pick up the work exactly where it was left: what was done, where everything is, what is decided, what is pending, and the prompts to continue.

---

## 1. Where we are (snapshot at the end of the session)

| Item | State |
|---|---|
| Independent audit of the whole repository | **Done.** Report: `docs/SIMAV3D_AUDIT_REPORT_2026-12-04.md` |
| Measured evidence for the audit | **Done.** `verification_results/audit_2026-12-04/` (22 files) |
| Work plan for Antigravity (fixes, rename, Spanish docs) | **Done.** `docs/ANTIGRAVITY_TASKS.md` |
| Git repository | **Started** by Antigravity: baseline commit `f314eb0` "Baseline before audit fixes (2026-12-04)"; `git fsck` clean at 09:11 |
| Phase A (code fixes) | **Update 2026-12-04 09:11:** A1–A6 committed and logged as passing (`8b1f1e0` A1 … `c9f9f12` A6; 27/27 tests at A6). **A7 (P6) was interrupted by a computer restart**: partial, uncommitted, unverified changes in `docs/AUDIT_PROGRESS.md`, `docs/ICF_UNAM_TRT2D_Manual.tex`, `shared/swarm_presets.py`, `shared/verification.py`, `tests/test_poisson.py`, plus new `shared/reference_1d.py`, `tests/test_verification_p6.py`. `Claude outputs/` is a duplicate copy of this file. Use the recovery prompt in §5. |
| Phase B (rename to SIMAV_AXISIMETRICO) | Not started |
| Phase C (Spanish documentation) | Not started |
| Progress log kept by Antigravity | `docs/AUDIT_PROGRESS.md` (bilingual) |

**First thing to do when resuming:** open `docs/AUDIT_PROGRESS.md` and run `git log --oneline` to see how far Antigravity got after this file was written. If `git status` shows uncommitted changes, ask Antigravity to finish or revert the step in progress before starting a new one.

---

## 2. Map of the files produced today

| File | What it is | Who reads it |
|---|---|---|
| `docs/SIMAV3D_AUDIT_REPORT_2026-12-04.md` | Full audit: verdict, findings C1/M1–M9/m1–m14/E1–E5 with file:line, measured experiments, patch plan P1–P8, checklist of verified items, Antigravity prompt | You, Antigravity |
| `docs/ANTIGRAVITY_TASKS.md` | Phase-by-phase brief: Phase 0 setup and workspace rule, Phase A fixes, Phase B rename map, Phase C Spanish docs with glossary, optional Phase D Spanish GUI | Antigravity |
| `docs/AUDIT_PROGRESS.md` | Running log, one line per completed step (written by Antigravity) | You, Antigravity |
| `docs/RESUME_HERE_2026-12-04.md` | This file | You, any assistant |
| `verification_results/audit_2026-12-04/independent_reference_1d.py` | Independent 1D solver (no Simav code) used as the oracle for Figs. 6, 8, 9(b) | Antigravity (step A7), you |
| `verification_results/audit_2026-12-04/*.csv`, `audit_fig9b_fig8_vs_reference.png` | Raw numbers behind every claim in the audit | You |
| `docs/SESSION_LOG_2026-12-04.md` | Earlier development session log (written before the audit) | Background only |

Line numbers in the audit refer to the baseline commit `f314eb0`. After Phase A changes the code, use the finding IDs, not the line numbers.

---

## 3. Audit results in one page

**Verdict:** Major Revisions Required overall. The Numba CPU backend without space charge is sound and validated; the problems are concentrated in the TF-XLA backend, the cathode back-diffusion options, the CLI, boundary-condition choices, verification coverage and packaging.

**Must fix before fitting experimental data or publishing**

| ID | Problem | Measured |
|---|---|---|
| C1 | TF-XLA backend blows up in the ionic phase when electron diffusion is non-zero | I_e reaches 1.5 × 10²⁷⁶ A, then NaN (Numba: correct) |
| M1 | Robin sink + Thomson–Loeb P_esc double-count back-diffusion | collected 0.644 N₀ → 0.397 N₀ (SF6-like); 0.203 → 0.038 (Ar-like) |
| M2 | TF-XLA ≠ Numba with space charge | gas-table mode: 30 % RMS, +44 % peak; fixed coefficients: 0.42 % |
| M3 | CLI `--nr/--nz` always override preset and JSON meshes | from code reading |
| M4 | Positive-ion anode BC hard-coded zero-flux; Fig. 5 reference misdescribed | absorbing vs zero-flux: 7.3 % RMS; reference I(0⁺) 5.9 % low |
| M6 | Verification compares flux-coupled runs with a standard-drift analytic; paper Eq. (1) has a sign typo | 4.75 % residual at D_L = 5 × 10⁴ cm²/s that does not converge away |
| M7 | Unpinned dependencies; `pytest` fails without `PYTHONPATH=.` | 19/19 pass with `PYTHONPATH=.` |
| M9 | Gas tables have no cited sources | — |

**Verified correct (leave alone):** laser normalisations, Bessel chord identity (7 × 10⁻¹⁶), 3D→2D transverse reduction (0.64 % vs direct 3D), Poisson solvers (order ≈ 1.9–2.0, CPU = GPU to 10⁻¹²), transport order (MUSCL ≈ 1.8, SG ≈ 2.0), Sato current and RC filter, no positivity clipping at paper parameters, Figs. 1, 2, 4, 5, 6, 9(b) reproduced, multirate error ≤ 0.2 %.

**Open scientific question for the authors:** Simav and the independent solver agree on Fig. 8 (1.5 %), but neither reproduces the published Fig. 8 shape from its caption parameters (flat top, smaller negative-ion hump). Check the original Fortran input deck for Fig. 8 (δ, σ, v_n, number of cells).

---

## 4. Decisions

**Taken today (given to Antigravity as defaults in the autonomous prompt):**
- Product name: **SIMAV_AXISIMETRICO**. `simav3d.py` stays as a deprecation shim.
- P4: positive-ion anode BC becomes an option; **default = absorbing**, zero-flux still selectable.
- m2 (meaning of ε₀ in the thermal speed): keep the current formula and document the convention.
- M9: gas-table numbers unchanged for now; mark them `source="unverified"` and warn when E/N leaves the table range.
- Fig. 8 benchmark: use `independent_reference_1d.py` as the oracle, not the published curve.
- Spanish documentation goes to `docs/es/`; English originals stay; decimal point kept; glossary in `ANTIGRAVITY_TASKS.md`.

**Still pending (yours):**
1. Confirm or change the absorbing-anode default (P4).
2. Choose cited sources for the SF6, N2, CO2 and Ar tables (M9), e.g. a specific LXCat database and version.
3. Look up the Fortran input for the published Fig. 8.
4. Decide whether you want Phase D (Spanish GUI).
5. Rename the project folder after Phase B, with Antigravity closed.

---

## 5. How to resume in Antigravity

**Settings:** Planning mode; review policy "Always Proceed" for autonomous runs (or "Request Review" to approve each plan); allow terminal commands.

**Recovery prompt after a crash or restart (use this one; it supersedes the short prompt below):**
```
Antigravity se detuvo antes de terminar (la computadora se reinició). Antes de continuar,
deja el repositorio limpio y verificado. Sigue estos pasos en orden, sin saltarte ninguno.

LEE PRIMERO: docs/ANTIGRAVITY_TASKS.md, docs/SIMAV3D_AUDIT_REPORT_2026-12-04.md,
docs/AUDIT_PROGRESS.md y docs/RESUME_HERE_2026-12-04.md.

ESTADO CONOCIDO (verificado el 2026-12-04 a las 09:11):
- Commits completos: f314eb0 (línea base) y A1–A6 (8b1f1e0 … c9f9f12, 27/27 pruebas en A6).
  No los modifiques ni reescribas el historial (prohibido rebase, reset --hard a commits
  anteriores, commit --amend o push --force).
- El paso A7 (P6) quedó a medias y sin commit. Esos cambios NO son confiables.
- docs/RESUME_HERE_2026-12-04.md es legítimo (consérvalo). La carpeta "Claude outputs/" es una
  copia duplicada de ese archivo.

PASO 1 — RECUPERACIÓN (no cambies código en este paso)
 a. Si existe algún archivo *.lock dentro de .git y no hay un proceso git en ejecución,
    bórralo.
 b. Ejecuta `git fsck --no-progress`. Si reporta errores, DETENTE y avísame.
 c. `git add docs/RESUME_HERE_2026-12-04.md` y commit "docs: session handoff 2026-12-04".
 d. Todo cambio sin commit (modificado o nuevo, fuera de .gitignore) pertenece al paso
    interrumpido. Guárdalo sin perderlo:
    `git stash push --include-untracked -m "<ID> parcial antes del reinicio (no verificado)"`.
    No borres ese trabajo.
 e. Mueve "Claude outputs/" a _to_delete/ (no la borres). Agrega _to_delete/ y logs/ a
    .gitignore.
 f. Borra todas las carpetas __pycache__ y .pytest_cache: son cachés de Numba y pytest que
    pudieron quedar corruptas con el reinicio (no son archivos del usuario).
 g. `git status` debe mostrar el árbol limpio. Confirma que HEAD es el último commit de paso
    completado más el commit de docs.
 h. Ejecuta `python -m pytest -q > logs/pytest_recovery.txt 2>&1` y revisa el resultado.
    Todas las pruebas deben pasar (27 al cerrar A6). Si alguna falla, DETENTE y avísame.
 i. Agrega a docs/AUDIT_PROGRESS.md la línea
    "fecha | RECOVERY | — | — | Reinicio durante <ID>; trabajo parcial en git stash;
    pasos previos verificados (N/N pruebas)" y haz commit.

PASO 2 — REHACER EL PASO INTERRUMPIDO DESDE CERO (hoy: A7 / P6)
 Rehaz ese paso completo según docs/ANTIGRAVITY_TASKS.md y la auditoría. Puedes leer el stash
 como borrador (`git stash show -p stash@{0}`), pero NO lo apliques de golpe (prohibido
 `git stash pop` o `git stash apply`): cada parte que reutilices pasa de nuevo por el ciclo
 prueba que falla → corrección → suite completa en verde → commit. Cuando el paso quede en
 commit y verificado, elimina ese stash (`git stash drop`) y anótalo en el registro.

PASO 3 — CONTINUAR DE FORMA AUTÓNOMA
 Continúa con los pasos pendientes de la Fase A (A8, A9), luego la Fase B (renombrar a
 SIMAV_AXISIMETRICO) y la Fase C (documentación en español), con el mismo ciclo de trabajo:
 1) plan breve en docs/AUDIT_PROGRESS.md; 2) prueba de aceptación que falla primero;
 3) suite completa en verde (`python -m pytest -q`), TF-XLA igual a Numba (RMS relativo
 < 1e-3) donde la auditoría lo exige; 4) si tras 3 intentos reales una prueba sigue
 fallando, revierte ese paso, registra la razón y sigue con el siguiente; nunca debilites ni
 borres pruebas ni aflojes tolerancias; 5) commit "<ID>: <resumen>" y una línea en el
 registro; 6) al cierre de cada fase, `verify` y la etiqueta indicada en el brief.
 No hagas la Fase D.

DECISIONES YA TOMADAS (úsalas sin preguntar):
- P4 (ya aplicado): frontera del ánodo para iones positivos = "absorbing" por defecto,
  "zero_flux" seleccionable.
- m2 (significado de epsilon_0): conservar la fórmula actual y documentar la convención.
- M9 (tablas de gases): no cambiar los números; marcar source="unverified", advertir cuando
  E/N salga del rango y dejarlo como pendiente para mí.
- Fig. 8: usar verification_results/audit_2026-12-04/independent_reference_1d.py como
  oráculo, no la curva publicada.

PROTECCIÓN CONTRA NUEVAS INTERRUPCIONES
- Antes de empezar cada paso escribe en docs/AUDIT_PROGRESS.md "EN CURSO: <ID>" y quítalo en
  el commit de ese paso. Nunca dejes más de un paso sin commit.
- Envía la salida de las corridas largas (pytest completo, verify, compilación de PDFs) a
  logs/<ID>.txt.
- Si al iniciar encuentras cambios sin commit, aplica de nuevo el PASO 1 y el PASO 2 a ese
  paso.

DETENTE Y PREGÚNTAME SOLO SI: un cambio alteraría física no cubierta por la auditoría, habría
que modificar "electrodeless explanation/" o dist/*.exe, se podrían perder datos, o aparece
una decisión no listada arriba.

REGLAS ESTRICTAS: nunca modifiques "electrodeless explanation/"; nunca borres archivos del
usuario (muévelos a _to_delete/); conserva los originales en inglés al traducir; no
reemplaces "3D" en texto de física durante el renombrado.

INFORME FINAL: tabla (fase | ID | archivos | prueba | resultado | commit), lista de pendientes
para mí y los comandos para reconstruir los instaladores y los PDF.
```

**Short prompt to continue after an interruption (superseded by the recovery prompt above):**
```
Read docs/RESUME_HERE_2026-12-04.md, docs/ANTIGRAVITY_TASKS.md, docs/AUDIT_PROGRESS.md and
`git log --oneline`. Determine the last completed step. If `git status` shows uncommitted
changes, either finish that step (test first, full suite green, commit) or revert it and
record why in docs/AUDIT_PROGRESS.md. Then continue autonomously with the next pending step
of the brief, following the same work loop, decisions and stop rules as before, until all of
Phases A, B and C are done. Finish with the walkthrough table and the list of items pending
for me.
```

**Full autonomous prompt (first run, kept here for reference):**
```
You are working autonomously in this repository. Your brief is docs/ANTIGRAVITY_TASKS.md and
your source of truth for code fixes is docs/SIMAV3D_AUDIT_REPORT_2026-12-04.md. Read both
completely before doing anything.

GOAL: Execute Phase A (all patches, in the order of the Phase A table), then Phase B
(rename to SIMAV_AXISIMETRICO), then Phase C (Spanish documentation), following every rule,
rename map, glossary and acceptance criterion in the brief. Do not do Phase D.

WORK LOOP — repeat for each step until all phases are done:
1. Pick the next pending step. Write a short implementation plan in docs/AUDIT_PROGRESS.md.
2. For code fixes: first add the acceptance test from the audit's "Accept" line to tests/,
   run it and confirm it FAILS on the current code. Then implement the fix.
3. Run the full suite: python -m pytest -q (use PYTHONPATH=. until pyproject has pythonpath).
   Every test must pass, old and new. TF-XLA must match Numba (relative RMS < 1e-3) where the
   audit requires parity.
4. If a test still fails after 3 genuine attempts, revert that step (git checkout), record the
   reason in docs/AUDIT_PROGRESS.md, and move to the next step. Do not weaken or delete tests
   to make them pass. Do not loosen tolerances.
5. Commit with message "<ID>: <one-line summary>" and append one line to
   docs/AUDIT_PROGRESS.md: date | ID | files changed | test added | result.
6. At the end of each phase, run python simav3d.py verify (python simav_axisimetrico.py verify
   after Phase B), commit, and create the tag named in the brief.

DECISIONS ALREADY TAKEN (use these; do not stop to ask):
- P4 positive-ion anode boundary: add the option, default = "absorbing"; keep "zero_flux"
  selectable; make the Fig. 5 reference match the chosen BC.
- m2 (meaning of epsilon_0): keep the current formula, rename nothing, and document the
  convention clearly in docstrings and the manual.
- M9 gas tables: do NOT change the numbers. Add a warning when E/N leaves the table range,
  add a "source: unverified" field per table, and record the item in AUDIT_PROGRESS as
  pending for the user.
- Fig. 8: use verification_results/audit_2026-12-04/independent_reference_1d.py as the
  oracle, not the published curve.

STOP AND ASK ME ONLY IF: a change would alter physics not covered by the audit, a file in
"electrodeless explanation/" or dist/*.exe would have to change, data could be deleted, or a
decision appears that is not listed above.

HARD RULES: never modify "electrodeless explanation/"; never delete user files (move
obsolete ones to _to_delete/ instead); keep English originals when translating; do not
replace "3D" in physics text during the rename.

FINAL REPORT: when finished, produce a walkthrough with a table
(phase | ID | files changed | test | result | commit) plus the list of items left pending
for me, and the commands I should run to rebuild the installers and the PDFs.
```

---

## 6. Suggested next session with Claude (after Antigravity finishes)

1. **Independent re-audit of the fixes:** give Claude this file plus `docs/AUDIT_PROGRESS.md` and ask it to re-run the audit's experiments (TF blow-up case, Robin/P_esc case, space-charge parity, Fig. 5 with both anode BCs, Figs. 8/9(b) vs the independent reference) on the new commit, and to check that no finding was closed by loosening a test.
2. **Review of the Spanish manual** (`docs/es/`) for terminology and numbers against the English original.
3. **Physics follow-ups:** gas tables from cited sources (M9), Fig. 8 inputs, and the paper-level note on the Eq. (1) sign typo for the methods paper in preparation.

---

## 7. Environment notes

- Your local environment (from the session log): Python 3.14.6, NumPy 2.5.1, SciPy 1.18.0, Numba 0.68.1, TensorFlow 2.22.0, venv at `C:\Users\unam1\simav3d_env`, LaTeX via `C:\Users\unam1\tectonic_bin\tectonic.exe`.
- The audit ran in a cloud sandbox: Python 3.13, NumPy 2.5.3, SciPy 1.18.1, Numba 0.68.1, TensorFlow-CPU 2.22.0, 2 cores. The test suite took 541 s there.
- Until Phase A step A5 adds `pythonpath` to `pyproject.toml`, run tests as `PYTHONPATH=. python -m pytest -q` (PowerShell: `$env:PYTHONPATH="."; python -m pytest -q`).
- Keep the virtual environment outside OneDrive (as the deployment guide already says).
