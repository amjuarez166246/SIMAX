"""Auditoría A03 — Tarea 2: pruebas del cargador LXCat v1 con formatos representativos.
Los encabezados reproducen la estructura típica de cada programa (tabla única de BOLSIG+ con movilidad*N y
frecuencias, bloques LXCat de dos columnas separados por guiones, salida de LoKI-B, CSV con una sola
separación por espacios). No son archivos descargados: el grupo debe confirmar con exportaciones reales."""
import os, sys, json, traceback
import numpy as np, pandas as pd
ROOT = os.path.join(os.environ["CS_WORKDIR"], ".cache", "simav_a03"); sys.path.insert(0, ROOT); os.chdir(ROOT)
from shared.lxcat import parse_bolsig_swarm_table, GasProvenance, check_table_model_consistency, validate_gas_table
OUT = os.path.join(os.environ["CS_WORKDIR"], "results", "audit_A03"); os.makedirs(OUT, exist_ok=True)

EN = np.array([200., 250., 300., 361., 400., 500.])
ve = np.array([0.78, 0.93, 1.08, 1.25, 1.35, 1.72]) * 1e5           # m/s
mu_N = ve / (EN * 1e-21)                                            # 1/(m V s)
alphaN = np.array([0.035, 0.13, 0.34, 0.92, 1.4, 3.6]) * 1e-21       # m^2
etaN = np.array([1.85, 1.48, 1.18, 0.92, 0.80, 0.56]) * 1e-21
DLN = np.array([1.6, 2.0, 2.3, 2.55, 2.8, 3.4]) * 1e24                # 1/(m s)
DTN = np.array([2.3, 2.8, 3.2, 3.7, 4.0, 5.1]) * 1e24
nu_i = alphaN * ve; nu_a = etaN * ve                                 # m^3/s
truth = dict(alpha_over_N_e21=alphaN * 1e21, eta_over_N_e21=etaN * 1e21, ve_ms=ve, DL_N_e24=DLN / 1e24, DT_N_e24=DTN / 1e24)

cases = {}
cases["CSV simple (soportado)"] = "E/N (Td),alpha/N (m^2),eta/N (m^2),ve (m/s),N*DL (1/(m*s)),N*DT (1/(m*s))\n" + "\n".join(
    f"{EN[i]},{alphaN[i]:.6e},{etaN[i]:.6e},{ve[i]:.6e},{DLN[i]:.6e},{DTN[i]:.6e}" for i in range(6))
cases["Estilo BOLSIG+ (movilidad*N, frecuencias antes de alpha)"] = "\t".join(
    ["E/N (Td)", "Mean energy (eV)", "Mobility *N (1/m/V/s)", "Diffusion coefficient *N (1/m/s)",
     "Total ionization freq. /N (m3/s)", "Total attachment freq. /N (m3/s)",
     "Townsend ioniz. coef. alpha/N (m2)", "Townsend attach. coef. eta/N (m2)"]) + "\n" + "\n".join(
    "\t".join(f"{x:.6e}" for x in (EN[i], 5.0, mu_N[i], DTN[i], nu_i[i], nu_a[i], alphaN[i], etaN[i])) for i in range(6))
cases["Estilo BOLSIG+ con columna 'Drift velocity' añadida"] = "\t".join(
    ["E/N (Td)", "Total ionization freq. /N (m3/s)", "Drift velocity (m/s)", "Townsend ioniz. coef. alpha/N (m2)",
     "Townsend attach. coef. eta/N (m2)"]) + "\n" + "\n".join(
    "\t".join(f"{x:.6e}" for x in (EN[i], nu_i[i], ve[i], alphaN[i], etaN[i])) for i in range(6))
blk = lambda proc, col, vals: (f"SPECIES: e / SF6\nPROCESS: E + SF6, {proc}\nCOLUMNS: E/N (Td) | {col}\n-----------------------------\n"
                               + "\n".join(f" {EN[i]:.6e}\t{vals[i]:.6e}" for i in range(6)) + "\n-----------------------------\n")
cases["Bloques LXCat (dos columnas por bloque)"] = ("DATABASE: UNAM\n" + blk("Drift velocity", "W (m/s)", ve)
    + blk("Ionization coefficient", "alpha/N (m2)", alphaN) + blk("Attachment coefficient", "eta/N (m2)", etaN)
    + blk("Longitudinal diffusion", "N*DL (1/m/s)", DLN))
cases["Estilo LoKI-B (Red*)"] = "RedField(Td)  RedDiff((ms)^-1)  RedMob((msV)^-1)  RedTow(m2)  RedAtt(m2)\n" + "\n".join(
    f"{EN[i]:.6e}  {DTN[i]:.6e}  {mu_N[i]:.6e}  {alphaN[i]:.6e}  {etaN[i]:.6e}" for i in range(6))
cases["Encabezado separado por un solo espacio"] = "E/N(Td) alpha/N(m2) eta/N(m2) W(m/s) NDL(1/m/s)\n" + "\n".join(
    f"{EN[i]:.6e} {alphaN[i]:.6e} {etaN[i]:.6e} {ve[i]:.6e} {DLN[i]:.6e}" for i in range(6))
cases["Sin columnas de difusión"] = "E/N (Td),alpha/N (m^2),eta/N (m^2),ve (m/s)\n" + "\n".join(
    f"{EN[i]},{alphaN[i]:.6e},{etaN[i]:.6e},{ve[i]:.6e}" for i in range(6))
cases["Unidades cm (W en cm/s, alpha/N en cm2)"] = "E/N (Td),alpha/N (cm^2),eta/N (cm^2),W (cm/s),N*DL (1/(m*s))\n" + "\n".join(
    f"{EN[i]},{alphaN[i]*1e4:.6e},{etaN[i]*1e4:.6e},{ve[i]*100:.6e},{DLN[i]:.6e}" for i in range(6))

rows = []
for name, text in cases.items():
    rec = dict(caso=name)
    try:
        tbl, prov = parse_bolsig_swarm_table(text, gas_name="SF6_test", K0_p_cm2Vs=0.55, default_en_td=361.0,
                                             provenance=GasProvenance(verification_status="unverified"))
        for k, ref in truth.items():
            got = np.asarray(getattr(tbl, k), float)
            if got.size != ref.size:
                rec[k] = f"n={got.size}"; continue
            if np.allclose(got, 0) and not np.allclose(ref, 0):
                rec[k] = "CERO (falta)"
            else:
                err = np.max(np.abs(got / np.where(ref == 0, 1, ref) - 1))
                rec[k] = "ok" if err < 1e-6 else f"ERROR x{np.median(got / ref):.3g}"
        rec["resultado"] = "importado"
    except Exception as ex:
        rec["resultado"] = f"{type(ex).__name__}: {str(ex)[:110]}"
    rows.append(rec); print(rec, flush=True)
df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "tarea2_parser_lxcat_v1.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70); print(df.to_string())

# consistency advisory: does anything call it during a run?
import subprocess
print(subprocess.run(["grep", "-rn", "check_table_model_consistency", "--include=*.py", "."], capture_output=True, text=True).stdout)
