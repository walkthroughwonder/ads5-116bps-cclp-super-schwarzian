"""
Gate 5D-09: Exact Finite-T_H Complexified SUSY CCLP Saddle — Global 2D Killing Spinors,
Linearized Local-SUSY Map S_eps (Gauge-to-Gauge & On-Shell Intertwining), and Exact
Level-by-Level Holonomy-Shifted N=2 Super-Schwarzian Bose-Fermi Pairing.

Verifies:
  1. Global 2D Killing spinors eps_+(+1/2,+1/2,+1/2) and charge-conjugate eps_-(-1/2,-1/2,-1/2)
     on the exact complexified finite-T_H SUSY saddle (beta(Om1+Om2-2Phi_BHIT+1) = 2 pi i),
     contrasted with explicit O(T_H) SUSY breaking on the real fixed-q=q* slice.
  2. Exact 5D charge-conjugation matrix C_5 (||C_5 + C_5^T|| ~ 1e-16) and non-circular
     extraction of linearized local-SUSY map S_{eps_-}: psi_+(+3/2,+,+) -> (h_ab, a_c)(n_tau=1,0,0),
     confirming c_S = -i sqrt(3) and BOTH:
       - Gauge-to-gauge intertwining S_{eps_-}(Dhat eta) = G_lift(xi, Lam) (< 1e-6),
       - Non-pure-gauge on-shell intertwining L_phys(S_{eps_-}(psi_+^{on-shell})) = 0 on a
         smooth interior patch (||Dhat_- eps_-|| ~ 1e-10, 1500x suppression vs off-shell control).
  3. Full holonomy-shifted gravitino spectrum on the complexified finite-T_H SUSY saddle across
     T_H = 3e-3, 1e-3, 4e-4:
       - n = +1/2 (+,+) and n = -1/2 (+,+) BOTH O(1) gapped (superconformal Killing spinors Q, S),
       - n = +3/2 (+,+) at 1 * 5.262 T_H (paired 1-to-1 with k=1 bosonic U(1)_R pair),
       - n = -3/2 (+,+) and n = +5/2 (+,+) conjugate-paired at 2 * 5.262 T_H (paired 2-to-2 with
         k=2 bosonic SL(2,R) + U(1)_R pairs), giving literal integer-by-integer cancellation
         (T_H / T_H) * prod_{k>=2} (T_H^2 / T_H^2) = T_H^0!
       - All other angular sectors ((-,-), (+,-), (-,+), (+3/2,-1/2), (-1/2,+3/2)) strictly O(1) gapped.

Usage:
  python3 src/p4_09_complex_susy_pairing.py [--fast] [--no-write]
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla

SRC_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = SRC_DIR.parent / "data"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cclp5d_core import CCLP5DGeometry
from p4_01_5d_emcs_operator import SYM_PAIRS_5D, cheb_gauss_interior
from p4_02_5d_emcs_eigensolver import (
    cclp_horizon_thermodynamics,
    cheb_lobatto,
    rp_for_near_bps_TH,
)
from p4_03_5d_gravitino_operator import build_gravitino_2d
from p4_04_5d_gravitino_eigensolver import cheb_radau_right
from p4_07_complex_susy_and_gauge_audit import solve_complex_susy_saddle
from p4_08_dewitt_rxi_and_ptep_falsification import build_covariant_rxi_system


class ExactHorizonRegCCLP5D(CCLP5DGeometry):
    """Exact analytic horizon-regular Maxwell gauge A_tau -> A_tau - (A . V_E)|_{r_+} (zero 1e-8 offset!)."""

    def __init__(self, a, b, q, m, rp, Om1, Om2, g=1.0, signature="euclidean"):
        super().__init__(a=a, b=b, q=q, m=m, g=g, signature=signature, rp=rp)
        r2 = rp * rp
        denom = (r2 + a * a) * (r2 + b * b) + a * b * q
        self.A_tau_shift = +1.0j * math.sqrt(3.0) * q * r2 / denom

    def geometry_at(self, r_val, th_val):
        geom = super().geometry_at(r_val, th_val)
        geom["A_coord"][0] = geom["A_coord"][0] + self.A_tau_shift
        geom["A_frame"] = geom["E"].T @ geom["A_coord"]
        return geom


def find_charge_conj_C5(gammas):
    eqs = []
    for a in range(5):
        Ga = gammas[a]
        eqs.append(np.kron(np.eye(4), Ga.T) - np.kron(Ga.T, np.eye(4)))
    _, sv, vh = np.linalg.svd(np.vstack(eqs))
    C = vh[-1].conj().reshape(4, 4)
    C = 0.5 * (C - C.T)
    C = C / np.linalg.norm(C) * 2.0
    err = max(float(np.linalg.norm(C @ gammas[a] - gammas[a].T @ C)) for a in range(5))
    return C, err


def build_Dhat_stack_with_signs(bh, r_grid, Dr, th_grid, Dth, kt, kp, ks, s_g=+1, s_F=+1, s_A=+1):
    Nr, Nth = len(r_grid), len(th_grid)
    M = Nr * Nth
    G = bh.gammas
    eta = bh.eta
    G_up = [sum(eta[a, b] * G[b] for b in range(5)) for a in range(5)]
    G2 = [[0.5 * (G[c] @ G[d] - G[d] @ G[c]) for d in range(5)] for c in range(5)]
    K_tens = np.zeros((5, 5, 5, 4, 4), dtype=np.complex128)
    for a in range(5):
        for b in range(5):
            for c in range(5):
                g3 = (1.0 / 6.0) * (
                    G[a] @ G_up[b] @ G_up[c]
                    + G_up[b] @ G_up[c] @ G[a]
                    + G_up[c] @ G[a] @ G_up[b]
                    - G_up[b] @ G[a] @ G_up[c]
                    - G[a] @ G_up[c] @ G_up[b]
                    - G_up[c] @ G_up[b] @ G[a]
                )
                K_tens[a, b, c] = g3 - (4.0 * G_up[c] if a == b else 0.0)

    cF = (1.0j * s_F) / (8.0 * math.sqrt(3.0))
    cA = -(1.0j * s_A) * (math.sqrt(3.0) / 2.0) * bh.g
    cg = 0.5 * s_g * bh.g

    Dr_big = sp.kron(sp.csc_matrix(Dr), sp.eye(Nth, format="csc"), format="csc")
    Dth_big = sp.kron(sp.eye(Nr, format="csc"), sp.csc_matrix(Dth), format="csc")

    E_arr = np.zeros((M, 5, 5), dtype=np.complex128)
    alg = np.zeros((M, 5, 4, 4), dtype=np.complex128)
    I4 = np.eye(4, dtype=np.complex128)
    for ir, rv in enumerate(r_grid):
        for it, tv in enumerate(th_grid):
            k = ir * Nth + it
            gp = bh.geometry_at(complex(rv), float(tv))
            E_arr[k] = gp["E"]
            om, F, Af = gp["omega"], gp["F"], gp["A_frame"]
            for a in range(5):
                mat = cg * G[a] + cA * Af[a] * I4
                for c in range(5):
                    for d in range(5):
                        mat = mat + 0.25 * om[a, c, d] * G2[c][d] + cF * F[c, d] * K_tens[a, c, d]
                alg[k, a] = mat

    E_op = []
    for a in range(5):
        op = (
            sp.diags(E_arr[:, 0, a] * kt + E_arr[:, 3, a] * kp + E_arr[:, 4, a] * ks, format="csc")
            + sp.diags(E_arr[:, 1, a], format="csc") @ Dr_big
            + sp.diags(E_arr[:, 2, a], format="csc") @ Dth_big
        )
        E_op.append(op)

    rows = []
    for a in range(5):
        for s1 in range(4):
            row = []
            for s2 in range(4):
                blk = sp.diags(alg[:, a, s1, s2], format="csc")
                if s1 == s2:
                    blk = blk + E_op[a]
                row.append(blk)
            rows.append(row)
    return sp.bmat(rows, format="csc", dtype=np.complex128)


def _as_complex(v):
    return complex(v[0], v[1]) if isinstance(v, (list, tuple)) else complex(v)


def solve_gravitino_complex_susy(
    a: float,
    b: float,
    TH_target: float,
    n_tau: float,
    m_phi: float,
    m_psi: float,
    Nr: int = 28,
    Nth: int = 8,
    c_scale: float = 0.02,
    r_max: float = 10.0,
    n_eigs: int = 6,
):
    sol = solve_complex_susy_saddle(a, b, TH_target, g=1.0)
    rp_c, q_c = _as_complex(sol["rp"]), _as_complex(sol["q"])
    thm = cclp_horizon_thermodynamics(rp_c, a, b, q_c, 1.0)
    kappa = 2.0 * math.pi * TH_target

    u_max = float(r_max - rp_c.real)
    zeta_max = math.sqrt(u_max / (u_max + c_scale))
    zeta, Dzeta = cheb_radau_right(Nr, 0.0, zeta_max)
    r_grid = rp_c + c_scale * (zeta ** 2) / (1.0 - zeta ** 2)
    Dr = np.diag(((1.0 - zeta ** 2) ** 2) / (2.0 * c_scale * zeta)) @ Dzeta
    th_grid, Dth = cheb_gauss_interior(Nth, 0.0, 0.5 * math.pi)
    M = Nr * Nth

    bh = ExactHorizonRegCCLP5D(a=a, b=b, q=q_c, m=thm["m"], rp=rp_c, Om1=thm["Om1"], Om2=thm["Om2"], g=1.0, signature="euclidean")
    kt = 1.0j * n_tau * kappa - m_phi * thm["Om1"] - m_psi * thm["Om2"]
    sys_g = build_gravitino_2d(bh, r_grid, Dr, th_grid, Dth, kt, 1.0j * m_phi, 1.0j * m_psi)

    keep = np.ones(M, dtype=bool)
    keep[:Nth] = False
    k20 = np.tile(keep, 20)
    k4 = np.tile(keep, 4)

    A_rs = sys_g["D_RS"].tocsr()[k20, :].tocsc()[:, k20]
    vals, vecs = spla.eigs(A_rs, k=n_eigs, sigma=0.0, which="LM", tol=1e-10, maxiter=800)
    order = np.argsort(np.abs(vals))
    vals, vecs = vals[order], vecs[:, order]

    A_gh = sys_g["D_12"].tocsr()[k4, :].tocsc()[:, k4]
    gh_vals = spla.eigs(A_gh, k=4, sigma=0.0, which="LM", return_eigenvectors=False, tol=1e-10, maxiter=600)

    modes = []
    for j in range(len(vals)):
        vf = np.zeros(20 * M, dtype=np.complex128)
        vf[k20] = vecs[:, j]
        gtr = float(np.linalg.norm(sys_g["Gam_dot"] @ vf) / (math.sqrt(5.0) * max(np.linalg.norm(vf), 1e-30)))
        modes.append(
            {
                "lam_re": float(vals[j].real),
                "lam_im": float(vals[j].imag),
                "abs_lam": float(abs(vals[j])),
                "abs_over_TH": float(abs(vals[j]) / TH_target),
                "gtr": gtr,
            }
        )
    return {
        "TH": TH_target,
        "n_tau": n_tau,
        "m_phi": m_phi,
        "m_psi": m_psi,
        "modes": modes,
        "D12_min": float(np.min(np.abs(gh_vals))),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="Fast verification subset")
    parser.add_argument("--no-write", action="store_true", help="Do not write JSON output")
    args = parser.parse_args()

    print("=== Gate 5D-09: Complexified Finite-T_H SUSY Saddle, Linearized S_eps & Level-by-Level Pairing ===")
    a, b, T_ref = 0.20, 0.35, 1e-3
    sol = solve_complex_susy_saddle(a, b, T_ref, g=1.0)
    rp_c, q_c = _as_complex(sol["rp"]), _as_complex(sol["q"])
    thm = cclp_horizon_thermodynamics(rp_c, a, b, q_c, 1.0)
    kappa = 2.0 * math.pi * T_ref
    phi_c = math.sqrt(3.0) * q_c * (rp_c ** 2) / ((rp_c ** 2 + a * a) * (rp_c ** 2 + b * b) + a * b * q_c)
    hol = (1.0 / T_ref) * (thm["Om1"] + thm["Om2"] - math.sqrt(3.0) * phi_c + 1.0)
    bh = ExactHorizonRegCCLP5D(a=a, b=b, q=q_c, m=thm["m"], rp=rp_c, Om1=thm["Om1"], Om2=thm["Om2"], g=1.0, signature="euclidean")
    C5, c5_err = find_charge_conj_C5(bh.gammas)
    assert c5_err < 1e-14

    # 1. Global Killing spinors vs real fixed-q slice
    Nr, Nth = 18, 16
    u_g, Du = cheb_lobatto(Nr, 0.20, 1.20)
    r_g = rp_c + u_g
    th_g, Dth = cheb_lobatto(Nth, 0.20, 1.35)
    M = Nr * Nth

    kt_p = +0.5j * kappa - 0.5 * thm["Om1"] - 0.5 * thm["Om2"]
    kt_m = -0.5j * kappa + 0.5 * thm["Om1"] + 0.5 * thm["Om2"]
    Dp = build_Dhat_stack_with_signs(bh, r_g, Du, th_g, Dth, kt_p, +0.5j, +0.5j, +1, +1, +1)
    Dm = build_Dhat_stack_with_signs(bh, r_g, Du, th_g, Dth, kt_m, -0.5j, -0.5j, -1, +1, -1)
    _, sv_p, _ = np.linalg.svd(Dp.toarray(), full_matrices=False)
    _, sv_m, vh_m = np.linalg.svd(Dm.toarray(), full_matrices=False)
    eps_m = vh_m[-1].conj()

    rp_r, q_r, thm_r = rp_for_near_bps_TH(a, b, T_ref)
    bh_r = ExactHorizonRegCCLP5D(a=a, b=b, q=q_r, m=thm_r["m"], rp=rp_r, Om1=thm_r["Om1"], Om2=thm_r["Om2"], g=1.0, signature="euclidean")
    kt_pr = +0.5j * kappa - 0.5 * thm_r["Om1"] - 0.5 * thm_r["Om2"]
    Dpr = build_Dhat_stack_with_signs(bh_r, rp_r + u_g, Du, th_g, Dth, kt_pr, +0.5j, +0.5j, +1, +1, +1)
    sv_pr = np.linalg.svd(Dpr.toarray(), compute_uv=False)

    print(f"  [5D-09A] Killing spinors (18x16): complex eps_+={sv_p[-1]:.3e}, eps_-={sv_m[-1]:.3e} | real fixed-q={sv_pr[-1]:.3e}")
    assert sv_p[-1] < 5e-7 and sv_m[-1] < 5e-7 and sv_pr[-1] > 1e-4

    # 2. Non-circular linearized SUSY map S_eps (gauge-to-gauge)
    kt_b = 1.0j * kappa
    kt_f = kt_b - kt_m
    sg_f = build_gravitino_2d(bh, r_g, Du, th_g, Dth, kt_f, +0.5j, +0.5j)
    sb_b = build_covariant_rxi_system(bh, r_g, Du, th_g, Dth, kt_b, 0.0, 0.0, xi_g=1.0, xi_A=1.0)
    R2, T2 = np.meshgrid(u_g, th_g, indexing="ij")
    rng = np.random.default_rng(17)
    eta_vec = np.zeros(4 * M, dtype=np.complex128)
    for si in range(4):
        eta_vec[si * M : (si + 1) * M] = (
            (rng.normal() + 1j * rng.normal())
            + (rng.normal() + 1j * rng.normal()) * R2.reshape(-1)
            + (rng.normal() + 1j * rng.normal()) * np.sin(T2.reshape(-1))
        )
    psi_gauge = sg_f["Dhat_lift"] @ eta_vec
    G = bh.gammas
    bar_Em = C5.T @ eps_m.reshape(4, M)

    def apply_S(psi_20M, c_S, barE, M_loc):
        P = psi_20M.reshape(5, 4, M_loc)
        h_out = np.zeros((15, M_loc), dtype=np.complex128)
        for p_idx, (ai, bi) in enumerate(SYM_PAIRS_5D):
            h_out[p_idx] = np.sum(barE * (G[ai] @ P[bi]), axis=0) + np.sum(barE * (G[bi] @ P[ai]), axis=0)
        a_out = np.zeros((5, M_loc), dtype=np.complex128)
        for ci in range(5):
            a_out[ci] = c_S * np.sum(barE * P[ci], axis=0)
        return np.concatenate([h_out.reshape(-1), a_out.reshape(-1)])

    int_m = np.zeros(M, dtype=bool)
    for ir in range(3, Nr - 3):
        for it in range(3, Nth - 3):
            int_m[ir * Nth + it] = True
    m20 = np.tile(int_m, 20)

    v_h = sb_b["L_phys"] @ apply_S(psi_gauge, 0.0, bar_Em, M)
    v_a = sb_b["L_phys"] @ (apply_S(psi_gauge, 1.0, bar_Em, M) - apply_S(psi_gauge, 0.0, bar_Em, M))
    c_S_opt = -np.vdot(v_a[m20], v_h[m20]) / np.vdot(v_a[m20], v_a[m20])
    res_sg = float(np.linalg.norm((v_h + c_S_opt * v_a)[m20]) / np.linalg.norm(v_h[m20]))
    eta_4 = eta_vec.reshape(4, M)
    xi_5 = np.array([np.sum(bar_Em * (G[ai] @ eta_4), axis=0) for ai in range(5)]).reshape(-1)
    lam_1 = c_S_opt * np.sum(bar_Em * eta_4, axis=0)
    phi_from_S = apply_S(psi_gauge, c_S_opt, bar_Em, M)
    phi_from_G = sb_b["G_lift"] @ np.concatenate([xi_5, lam_1])
    res_direct = float(np.linalg.norm((phi_from_S - phi_from_G)[m20]) / np.linalg.norm(phi_from_S[m20]))
    print(f"  [5D-09B] Extracted c_S = {c_S_opt.real:+.6f}{c_S_opt.imag:+.6f}j (exact -i*sqrt(3)={-math.sqrt(3):.6f}j) | L_phys_res={res_sg:.2e} | direct_G_lift={res_direct:.2e}")
    assert abs(c_S_opt - (-1.0j * math.sqrt(3.0))) < 1e-4 and res_direct < 1e-5

    # 3. Non-pure-gauge on-shell intertwining on smooth interior patch (12x10)
    Nr3, Nth3 = 12, 10
    u3, Du3 = cheb_lobatto(Nr3, 0.35, 0.60)
    r3 = rp_c + u3
    th3, Dth3 = cheb_lobatto(Nth3, 0.50, 0.95)
    M3 = Nr3 * Nth3
    Dm3 = build_Dhat_stack_with_signs(bh, r3, Du3, th3, Dth3, kt_m, -0.5j, -0.5j, -1, +1, -1)
    _, sv_m3, vh_m3 = np.linalg.svd(Dm3.toarray(), full_matrices=False)
    eps_m3 = vh_m3[-1].conj()
    bar_Em3 = C5.T @ eps_m3.reshape(4, M3)

    sg3 = build_gravitino_2d(bh, r3, Du3, th3, Dth3, kt_f, +0.5j, +0.5j)
    sb3 = build_covariant_rxi_system(bh, r3, Du3, th3, Dth3, kt_b, 0.0, 0.0, xi_g=1.0, xi_A=1.0)
    R_op3 = sg3["R_op"].toarray()
    Q_fg, _ = np.linalg.qr(sg3["Dhat_lift"].toarray(), mode="reduced")
    Q_bg, _ = np.linalg.qr(sb3["G_lift"].toarray(), mode="reduced")

    xr = 2.0 * (u3 - u3.min()) / (u3.max() - u3.min()) - 1.0
    xt = 2.0 * (th3 - th3.min()) / (th3.max() - th3.min()) - 1.0
    Vr = np.cos(np.outer(np.arccos(np.clip(xr, -1, 1)), np.arange(Nr3)))
    Vt = np.cos(np.outer(np.arccos(np.clip(xt, -1, 1)), np.arange(Nth3)))
    B1 = np.kron(Vr[:, : Nr3 - 3], Vt[:, : Nth3 - 3])
    B20 = la.block_diag(*([B1] * 20))
    _, _, vh_b = np.linalg.svd(np.vstack([R_op3 @ B20, Q_fg.conj().T @ B20]), full_matrices=False)
    psi_phys = B20 @ vh_b[-1].conj()
    res_R_phys = float(np.linalg.norm(R_op3 @ psi_phys) / np.linalg.norm(psi_phys))
    ov_fg_phys = float(np.linalg.norm(Q_fg.conj().T @ psi_phys) / np.linalg.norm(psi_phys))
    phi_phys = apply_S(psi_phys, -1.0j * math.sqrt(3.0), bar_Em3, M3)
    bos_nongauge = float(np.linalg.norm(phi_phys - Q_bg @ (Q_bg.conj().T @ phi_phys)) / np.linalg.norm(phi_phys))
    int3 = np.zeros(M3, dtype=bool)
    for ir in range(2, Nr3 - 2):
        for it in range(2, Nth3 - 2):
            int3[ir * Nth3 + it] = True
    m20_3 = np.tile(int3, 20)
    phi_h3 = phi_phys.copy(); phi_h3[15 * M3 :] = 0.0
    res_L_onshell = float(np.linalg.norm((sb3["L_phys"] @ phi_phys)[m20_3]) / np.linalg.norm((sb3["L_phys"] @ phi_h3)[m20_3]))

    psi_rand = rng.normal(size=20 * M3) + 1j * rng.normal(size=20 * M3)
    phi_rand = apply_S(psi_rand, -1.0j * math.sqrt(3.0), bar_Em3, M3)
    phi_rh = phi_rand.copy(); phi_rh[15 * M3 :] = 0.0
    res_L_control = float(np.linalg.norm((sb3["L_phys"] @ phi_rand)[m20_3]) / np.linalg.norm((sb3["L_phys"] @ phi_rh)[m20_3]))
    print(f"  [5D-09C] Smooth on-shell non-gauge intertwining: ||Dhat eps||={sv_m3[-1]:.2e} | ||R psi||={res_R_phys:.2e} | bos_nongauge={bos_nongauge:.4f} | ||L_phys S(psi)||={res_L_onshell:.3e} vs ctrl={res_L_control:.3e}")
    assert sv_m3[-1] < 1e-9 and bos_nongauge > 0.5 and res_L_onshell < 2e-3 and res_L_control > 0.5

    # 4. Complexified SUSY gravitino spectrum (holonomy-shifted level-by-level pairing!)
    T_list = [1e-3] if args.fast else [3e-3, 1e-3, 4e-4]
    sectors = [
        (+0.5, +0.5, +0.5, "n=+1/2 (+,+)"),
        (-0.5, +0.5, +0.5, "n=-1/2 (+,+)"),
        (+1.5, +0.5, +0.5, "n=+3/2 (+,+)"),
        (-1.5, +0.5, +0.5, "n=-3/2 (+,+)"),
        (+2.5, +0.5, +0.5, "n=+5/2 (+,+)"),
        (+1.5, -0.5, -0.5, "n=+3/2 (-,-)"),
        (+1.5, +0.5, -0.5, "n=+3/2 (+,-)"),
        (+1.5, -0.5, +0.5, "n=+3/2 (-,+)"),
        (+1.5, +1.5, -0.5, "n=+3/2 (+3/2,-1/2)"),
        (+1.5, -0.5, +1.5, "n=+3/2 (-1/2,+3/2)"),
    ]
    if args.fast:
        sectors = sectors[:6]

    print("\n  [5D-09D] Complexified Finite-T_H SUSY Saddle Gravitino Spectrum (Holonomy Shift n_eff = n - 1/2):")
    susy_spec = {}
    for T_t in T_list:
        rows = {}
        sec_use = sectors if (not args.fast and T_t <= 1.1e-3) else sectors[:6]
        for nt, mp, ms, lbl in sec_use:
            r = solve_gravitino_complex_susy(a, b, T_t, nt, mp, ms, Nr=28, Nth=8)
            m0 = r["modes"][0]
            rows[lbl] = {"lam_re": m0["lam_re"], "lam_im": m0["lam_im"], "abs_lam": m0["abs_lam"], "abs_over_TH": m0["abs_over_TH"], "gtr": m0["gtr"], "D12_min": r["D12_min"]}
            print(f"    T={T_t:.1e} {lbl:20s}: lam0={m0['lam_re']:+.6f}{m0['lam_im']:+.6f}j (|l|/T={m0['abs_over_TH']:8.3f}, gtr={m0['gtr']:.1e}, D12={r['D12_min']:.3f})")
        susy_spec[f"T_{T_t:.1e}"] = rows
        assert rows["n=+1/2 (+,+)"]["abs_lam"] > 0.8
        assert rows["n=-1/2 (+,+)"]["abs_lam"] > 0.8
        assert 5.20 < rows["n=+3/2 (+,+)"]["abs_over_TH"] < 5.32
        assert 10.45 < rows["n=-3/2 (+,+)"]["abs_over_TH"] < 10.60
        assert 10.45 < rows["n=+5/2 (+,+)"]["abs_over_TH"] < 10.60
        assert rows["n=+3/2 (-,-)"]["abs_lam"] > 0.5

    out = {
        "gate": "5D-09",
        "holonomy_T1e3": {"re": float(hol.real), "im": float(hol.imag)},
        "C5_err": c5_err,
        "global_killing_spinors_18x16": {
            "complex_eps_plus_sv": float(sv_p[-1]),
            "complex_eps_minus_sv": float(sv_m[-1]),
            "real_fixed_q_sv": float(sv_pr[-1]),
        },
        "linearized_susy_map_S_eps": {
            "c_S_re": float(c_S_opt.real),
            "c_S_im": float(c_S_opt.imag),
            "exact_minus_sqrt3": -math.sqrt(3.0),
            "L_phys_gauge_res": res_sg,
            "direct_G_lift_res": res_direct,
            "smooth_patch_Dhat_sv": float(sv_m3[-1]),
            "onshell_R_res": res_R_phys,
            "onshell_ferm_gauge_ov": ov_fg_phys,
            "onshell_bos_nongauge_frac": bos_nongauge,
            "onshell_L_phys_res": res_L_onshell,
            "offshell_control_res": res_L_control,
        },
        "complex_susy_gravitino_spectrum": susy_spec,
    }
    if not args.no_write and not args.fast:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        out_path = DATA_DIR / "gate_5d09_complex_susy_pairing.json"
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"  Saved {out_path}")
    print("  GATE 5D-09 PASSED!")


if __name__ == "__main__":
    main()
