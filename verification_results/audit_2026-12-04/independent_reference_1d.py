"""Independent 1D drift-reaction reference solver used in the Simav 3D audit (2026-12-04).

Shares no code with Simav 3D. Drift-only (D = 0) 4-species TRT model, so the
flux-coupled and standard-drift formulations coincide:
  ne_t  + ve ne_z  = (alpha-eta) ve ne + delta vn nnu
  nnu_t + vn nnu_z = eta ve ne - (delta+sigma) vn nnu
  nns_t + vn nns_z = sigma vn nnu
  np_t  - vp np_z  = alpha ve ne
MUSCL (van Leer limiter) upwind finite volumes + SSPRK2 on a uniform grid.
Dirac release: one electron placed in the first cell at t = 0.
Currents I_k = (e v_k / d) * int n_k dz, per released electron (multiply by N0).

Usage:  python independent_reference_1d.py Fig9b 800   -> writes ref1d_Fig9b_N800.csv beside this file
"""
import sys
from pathlib import Path
import numpy as np
from numba import njit

E = 1.602176634e-19


@njit
def _vl(a, b):
    if a * b <= 0.0:
        return 0.0
    return 2.0 * a * b / (a + b)


@njit
def _adv_pos(n, v, dz, out, F):
    N = n.shape[0]
    F[0] = 0.0
    for j in range(N):
        lm = n[j - 1] if j > 0 else 0.0
        rp = n[j + 1] if j < N - 1 else n[j]
        F[j + 1] = v * (n[j] + 0.5 * _vl(n[j] - lm, rp - n[j]))
    for j in range(N):
        out[j] = -(F[j + 1] - F[j]) / dz


@njit
def _adv_neg(n, v, dz, out, F):
    N = n.shape[0]
    F[N] = 0.0
    for j in range(N):
        rp = n[j + 1] if j < N - 1 else 0.0
        lm = n[j - 1] if j > 0 else n[j]
        F[j] = v * (n[j] - 0.5 * _vl(rp - n[j], n[j] - lm))
    for j in range(N):
        out[j] = -(F[j] - F[j + 1]) / dz


@njit
def run1d(N, d, ve, vn, vp, al, et, de, sg, t_end, n_out, cfl):
    dz = d / N
    ne = np.zeros(N); nu = np.zeros(N); ns = np.zeros(N); npp = np.zeros(N)
    ne[0] = 1.0 / dz
    dt0 = cfl / max(ve / dz, (al + et) * ve, (de + sg) * vn)
    tout = np.linspace(0.0, t_end, n_out)
    I = np.zeros((n_out, 4))
    a1 = np.zeros(N); a2 = np.zeros(N); a3 = np.zeros(N); a4 = np.zeros(N); F = np.zeros(N + 1)
    ne1 = np.zeros(N); nu1 = np.zeros(N); ns1 = np.zeros(N); np1 = np.zeros(N)
    t = 0.0
    k = 0
    while k < n_out:
        if t >= tout[k] - 1e-18:
            I[k, 0] = E * ve / d * ne.sum() * dz
            I[k, 1] = E * vn / d * nu.sum() * dz
            I[k, 2] = E * vn / d * ns.sum() * dz
            I[k, 3] = E * vp / d * npp.sum() * dz
            k += 1
            continue
        dt = min(dt0, tout[k] - t)
        _adv_pos(ne, ve, dz, a1, F); _adv_pos(nu, vn, dz, a2, F); _adv_pos(ns, vn, dz, a3, F); _adv_neg(npp, vp, dz, a4, F)
        for j in range(N):
            ge = ve * ne[j]; gn = vn * nu[j]
            ne1[j] = ne[j] + dt * (a1[j] + (al - et) * ge + de * gn)
            nu1[j] = nu[j] + dt * (a2[j] + et * ge - (de + sg) * gn)
            ns1[j] = ns[j] + dt * (a3[j] + sg * gn)
            np1[j] = npp[j] + dt * (a4[j] + al * ge)
        _adv_pos(ne1, ve, dz, a1, F); _adv_pos(nu1, vn, dz, a2, F); _adv_pos(ns1, vn, dz, a3, F); _adv_neg(np1, vp, dz, a4, F)
        for j in range(N):
            ge = ve * ne1[j]; gn = vn * nu1[j]
            ne[j] = 0.5 * (ne[j] + ne1[j] + dt * (a1[j] + (al - et) * ge + de * gn))
            nu[j] = 0.5 * (nu[j] + nu1[j] + dt * (a2[j] + et * ge - (de + sg) * gn))
            ns[j] = 0.5 * (ns[j] + ns1[j] + dt * (a3[j] + sg * gn))
            npp[j] = 0.5 * (npp[j] + np1[j] + dt * (a4[j] + al * ge))
        t += dt
    return tout, I


# de Urquijo et al. (2007) caption parameters in SI units (m, m/s, 1/m)
CASES = {
    "Fig6": dict(d=0.02, ve=2.2e5, vn=6.3e2, vp=6.3e2, al=510.0, et=510.0, de=0.0, sg=0.0, t_end=35e-6),
    "Fig8": dict(d=0.02, ve=2.2e5, vn=6.3e2, vp=6.3e2, al=5100.0, et=5100.0, de=50.0, sg=0.0, t_end=55e-6),
    "Fig9b": dict(d=0.02, ve=1.25e5, vn=5.3e2, vp=5.3e2, al=480.0, et=396.0, de=4000.0, sg=0.0, t_end=55e-6),
}

if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "Fig9b"
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 800
    c = CASES[name]
    tt, I = run1d(N, c["d"], c["ve"], c["vn"], c["vp"], c["al"], c["et"], c["de"], c["sg"], c["t_end"], 1101, 0.5)
    out = Path(__file__).resolve().parent / f"ref1d_{name}_N{N}.csv"
    np.savetxt(out, np.c_[tt * 1e9, I], delimiter=",", header="t_ns,Ie_A,Inu_A,Ins_A,Ip_A (per released electron)", comments="")
    print(f"wrote {out}; peak I_tot = {I.sum(1).max():.4e} A per electron")
