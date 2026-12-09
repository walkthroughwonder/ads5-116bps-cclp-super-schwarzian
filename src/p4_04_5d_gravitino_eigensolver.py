"""
Gate 5D-04: 2D (r, theta) 20-Component Spin-3/2 Rarita-Schwinger Gravitino (D_RS)
& 4-Component Spin-1/2 Ghost (D_12) Near-BPS 1/16-BPS CCLP Eigensolver.

Horizon-regular gauge:
  Shifts A_tau -> A_tau - (A . V_E)|_{r_+}, preserving F_{ab} identically while
  ensuring smooth U(1) holonomy at the Euclidean horizon bolt so the BPS Killing
  spinor maps to n_tau = 0 (at T_H -> 0), placing thermal fermions cleanly on
  n_tau in Z + 1/2 and S^3 spinors on (m_phi, m_psi) in (Z + 1/2)^2.

Locks onto the exact (m_phi, m_psi) = (+1/2, +1/2) & (-1/2, -1/2) SU(1,1|1) sectors!
"""

from __future__ import annotations

import math
import json
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from cclp5d_core import CCLP5DGeometry
from p4_01_5d_emcs_operator import cheb_gauss_interior
from p4_02_5d_emcs_eigensolver import rp_for_near_bps_TH, cclp_horizon_thermodynamics
from p4_03_5d_gravitino_operator import build_gravitino_2d


def cheb_radau_right(N: int, a: float, b: float):
    j = np.arange(N)
    th = 2.0 * np.pi * j / (2 * N - 1)
    z = np.cos(th)
    logw = np.zeros(N)
    sgn = np.ones(N)
    for i in range(N):
        diffs = z[i] - np.delete(z, i)
        logw[i] = -np.sum(np.log(np.abs(diffs)))
        sgn[i] = np.prod(np.sign(diffs))
    w = sgn * np.exp(logw - np.min(logw))
    Z = z[:, None] - z[None, :]
    np.fill_diagonal(Z, 1.0)
    D = (w[None, :] / w[:, None]) / Z
    np.fill_diagonal(D, 0.0)
    D[np.arange(N), np.arange(N)] = -np.sum(D, axis=1)
    scale = 2.0 / (b - a)
    return 0.5 * (a + b) + 0.5 * (b - a) * z, D * scale


class HorizonRegCCLP5D(CCLP5DGeometry):
    """CCLP5DGeometry with horizon-regular gauge shift A_tau -> A_tau - (A.V_E)|_{rp}."""

    def __init__(self, a, b, q, m, rp, Om1, Om2, g=1.0, signature="euclidean"):
        super().__init__(a=a, b=b, q=q, m=m, g=g, signature=signature, rp=rp)
        # Evaluate raw (A . V_E) near horizon
        g_raw = super().geometry_at(rp + 1e-8, 0.5)
        A0 = g_raw["A_coord"]
        self.A_tau_shift = -(A0[0] - 1.0j * Om1 * A0[3] - 1.0j * Om2 * A0[4])

    def geometry_at(self, r_val: float, th_val: float):
        geom = super().geometry_at(r_val, th_val)
        geom["A_coord"][0] = geom["A_coord"][0] + self.A_tau_shift
        # Frame A_frame = E^T @ A_coord
        geom["A_frame"] = geom["E"].T @ geom["A_coord"]
        return geom


def solve_gravitino_sector(
    a: float,
    b: float,
    T_target: float,
    n_tau: float,
    m_phi: float = 0.5,
    m_psi: float = 0.5,
    Nr: int = 28,
    Nth: int = 8,
    c_scale: float = 0.02,
    r_max: float = 10.0,
    n_eigs: int = 12,
    sigma_shift: complex = 0.0,
):
    rp, q, thm = rp_for_near_bps_TH(a, b, T_target)
    TH = thm["TH"]
    kap = 2.0 * math.pi * TH
    Om1, Om2 = thm["Om1"], thm["Om2"]

    bh = HorizonRegCCLP5D(a, b, q, thm["m"], rp, Om1, Om2, g=1.0, signature="euclidean")
    zeta_max = math.sqrt((r_max - rp) / (r_max - rp + c_scale))
    zeta, Dzeta = cheb_radau_right(Nr, 0.0, zeta_max)
    r_grid = rp + c_scale * (zeta ** 2) / (1.0 - zeta ** 2)
    Dr = np.diag(((1.0 - zeta ** 2) ** 2) / (2.0 * c_scale * zeta)) @ Dzeta
    th_grid, Dth = cheb_gauss_interior(Nth, 0.0, 0.5 * math.pi)

    kt = 1.0j * n_tau * kap - Om1 * m_phi - Om2 * m_psi
    kp = 1.0j * m_phi
    ks = 1.0j * m_psi

    sys = build_gravitino_2d(bh, r_grid, Dr, th_grid, Dth, kt, kp, ks)
    R_1d = sp.csc_matrix(np.eye(Nr)[1:, :], dtype=np.complex128)
    R20 = sp.block_diag([sp.kron(R_1d, sp.eye(Nth, format="csc"))] * 20, format="csc")
    P20 = R20.T.tocsc()
    R4 = sp.block_diag([sp.kron(R_1d, sp.eye(Nth, format="csc"))] * 4, format="csc")
    P4 = R4.T.tocsc()

    D_RS_bc = (R20 @ sys["D_RS"] @ P20).tocsc()
    D_12_bc = (R4 @ sys["D_12"] @ P4).tocsc()

    ev_RS, vec_RS = spla.eigs(D_RS_bc, k=min(n_eigs, D_RS_bc.shape[0] - 4), sigma=sigma_shift, which="LM")
    ev_12, _ = spla.eigs(D_12_bc, k=min(n_eigs, D_12_bc.shape[0] - 4), sigma=sigma_shift, which="LM")

    idx = np.argsort(np.abs(ev_RS))
    ev_RS = ev_RS[idx]
    vec_RS = vec_RS[:, idx]
    ev_12 = ev_12[np.argsort(np.abs(ev_12))]

    M = Nr * Nth
    modes = []
    for i in range(min(8, len(ev_RS))):
        lam = ev_RS[i]
        v_full = (P20 @ vec_RS[:, i])
        # Compute Gamma-trace fraction ||Gamma . Psi||^2 / (5 ||Psi||^2)? Note in 5D (Gamma^a v_a)^2...
        # Specifically measure ||Gam_dot @ v|| / (sqrt(5) * ||v||)
        gdot = sys["Gam_dot"] @ v_full
        gtr_frac = float(np.linalg.norm(gdot) / (math.sqrt(5.0) * np.linalg.norm(v_full)))
        dist_12 = float(np.min(np.abs(ev_12 - lam)))
        modes.append({
            "lam_re": float(lam.real),
            "lam_im": float(lam.imag),
            "abs_lam": float(abs(lam)),
            "abs_over_TH": float(abs(lam) / TH),
            "gtr_frac": gtr_frac,
            "dist_12": dist_12,
        })

    return {
        "TH": TH,
        "A_tau_shift": complex(bh.A_tau_shift),
        "D_12_min": float(abs(ev_12[0])),
        "modes": modes,
    }


def run_gravitino_probe():
    print("=== Gate 5D-04: 5D Unequal-Spin 1/16-BPS Gravitino Zero-Mode Probe ===")
    for label, (a, b) in [("Equal (0.25,0.25)", (0.25, 0.25)), ("Unequal (0.20,0.35)", (0.20, 0.35))]:
        print(f"\n--- {label} ---")
        for T in (3e-3, 1e-3):
            for (mp, ms) in [(0.5, 0.5), (-0.5, -0.5), (0.5, -0.5)]:
                for nt in (0.5, -0.5, 1.5, -1.5):
                    res = solve_gravitino_sector(a, b, T, nt, m_phi=mp, m_psi=ms, Nr=26, Nth=6)
                    m0 = res["modes"][0]
                    m1 = res["modes"][1]
                    print(
                        f"  T={T:.0e} (mp={mp:+.1f},ms={ms:+.1f}, nt={nt:+.1f}) | "
                        f"D12_min={res['D_12_min']:.3f} | "
                        f"lam0={m0['lam_re']:+.4e}{m0['lam_im']:+.2e}j ({m0['abs_over_TH']:6.2f}T, gtr={m0['gtr_frac']:.2f}) | "
                        f"lam1={m1['lam_re']:+.4e}{m1['lam_im']:+.2e}j ({m1['abs_over_TH']:6.2f}T)"
                    )


if __name__ == "__main__":
    run_gravitino_probe()
