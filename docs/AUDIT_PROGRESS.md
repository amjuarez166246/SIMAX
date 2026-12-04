# SIMAV_AXISIMETRICO (formerly Simav 3D) — Audit Remediation & Upgrade Progress / Progreso de Correcciones de Auditoría

This bilingual log tracks every step of Phases A, B, and C from `docs/ANTIGRAVITY_TASKS.md` and `docs/SIMAV3D_AUDIT_REPORT_2026-12-04.md`.

## Progress Log / Registro de avance

| Date / Fecha | ID | Files changed / Archivos modificados | Test added / Prueba agregada | Result / Resultado |
|---|---|---|---|---|
| 2026-12-04 | Phase 0 | `.gitignore`, `docs/AUDIT_PROGRESS.md` | — | Baseline git repository initialized |

## Active Step Implementation Plans / Planes de implementación

(Appended prior to each step.)

## Pending User Decisions & Follow-ups / Pendientes para el usuario

- **M9 (Gas swarm tables):** Keep numerical values unchanged; tables are marked `source="unverified"` and out-of-range `E/N` warnings are emitted. User to select cited LXCat/literature sources and update values later.
- **Fig. 8 (de Urquijo 2007):** Uses `independent_reference_1d.py` as oracle. User to check original Fortran input deck for Fig. 8 (`delta`, `sigma`, `v_n`, cell count) before adopting the published figure as an acceptance benchmark.
- **Project folder rename:** After closing Antigravity, user to rename `...\OneDrive\Desktop\Simav 3D` to `SIMAV_AXISIMETRICO`.
