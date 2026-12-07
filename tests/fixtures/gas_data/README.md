# Real Gas-Data Export Fixtures (ICF-UNAM Group)

Per Audit A03 (Section E1.1), place one **real, unmodified export file** per format from the ICF-UNAM
pulsed-Townsend / Boltzmann workflow in this directory so the integration tests in
`tests/test_lxcat_v2.py` automatically transition from `xfail` to verified `PASS`:

1. `unam_lxcat_legacy.txt` — Legacy LXCat multi-block swarm export (`DATABASE: UNAM`, `SPECIES:`, `PROCESS:`, `COLUMNS:`).
2. `lxcat3_swarm.json` — LXCat 3 JSON swarm export.
3. `bolsig_output.txt` — Real BOLSIG+ multi-run output file.
4. `lokib_swarm.txt` — Real LoKI-B swarm output table (`RedField`, `RedMob`, `RedDiff`, `RedTow`, `RedAtt`).
5. `magboltz_table.txt` — Real transcribed Magboltz table with `±%` uncertainties.
6. `icf_unam_experimental.csv` + `icf_unam_experimental.map.yaml` — Own ICF-UNAM experimental CSV with explicit column mapping.

Do **not** fabricate synthetic files under these exact names; synthetic unit tests already live in `tests/test_lxcat_v2.py`.
