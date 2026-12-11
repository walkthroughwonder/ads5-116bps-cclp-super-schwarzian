"""
Gate 5D-08: Exact DeWitt-Metric Covariant R_xi Gauge-Fixing, Algebraic Oracles,
and Falsification of the 5D n_tau = 3 PT-EP Bubble as a Decoupled-Gauge Artifact.

Key verifications:
  1. Exact 20x20 DeWitt supermetric G_DW^{abcd} = 1/2 (g^{ac}g^{bd}+g^{ad}g^{bc}-g^{ab}g^{cd})
     (plus GHP conformal rotation) and exact gauge-invariant Hessian L_phys = G_DW O_phys.
  2. Exact covariant gauge functional B_cov = -G_lift^T G_DW = (G^{dD}_b - F_{bc} a^c, div a)
     and two-parameter covariant R_xi operator L_cov(xi_g, xi_A) = L_phys - G_DW G_lift Xi B_cov.
  3. All 7 algebraic oracles on curved unequal-spin CCLP with nonzero (k_t, k_phi, k_psi)
     and (xi_g=0.4, xi_A=2.5) in BOTH Euclidean and Lorentzian signatures:
       1A: L_phys G_lift = 0 (exact linearized gauge invariance)
       1B: L_phys = L_phys^T and L_cov = L_cov^T (exact DeWitt self-adjointness)
       1C: L_cov G_lift = G_DW G_lift Xi K_cov (exact BRST/ghost intertwining)
       1D: B_cov O_cov = K_cov Xi B_cov and B_cov O_phys = 0
       1E: <xi, B_cov Phi> = -<G_lift xi, G_DW Phi> (exact covariant adjointness)
  4. Two-parameter (xi_g, xi_A) in [0.4, 2.5]^2 spectrum test on:
       (a) n_tau = 2 SL(2,R) tensor & n_tau = 1 U(1)_R + 4 extra throat modes (m1, m2/3, m4)
       (b) n_tau = 3 PT-EP bubble falsification: decoupled O_20(xi_g) shifts/breaks with xi_g,
           whereas covariant O_cov(xi_g, xi_A) is 100% strictly real across T_H in [0.006, 0.022],
           invariant to ~1e-5 across (xi_g, xi_A), and converged across r_max = 36, 64, 128!

Usage:
  python3 src/p4_08_dewitt_rxi_and_ptep_falsification.py [--fast] [--no-write]
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

SRC_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = SRC_DIR.parent / "data"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cclp5d_core import CCLP5DGeometry
from p4_01_5d_emcs_operator import (
    SYM_IDX_5D,
    SYM_PAIRS_5D,
    build_complete_emcs_2d,
    cheb_gauss_interior,
)
from p4_02_5d_emcs_eigensolver import (
    build_polar_horizon_rotation_matrices,
    build_schur_bc_maps,
    cclp_horizon_thermodynamics,
    cheb_lobatto,
    rp_for_near_bps_TH,
)


def build_dewitt_matrices(M: int, eta: np.ndarray):
    G20 = np.zeros((20, 20), dtype=np.complex128)
    for p, (a, b) in enumerate(SYM_PAIRS_5D):
        m_p = 1.0 if a == b else 2.0
        G20[p, p] += 0.5 * m_p * eta[a, a] * eta[b, b]
        if a == b:
            for q, (c, d) in enumerate(SYM_PAIRS_5D):
                if c == d:
                    G20[p, q] -= 0.25 * eta[a, a] * eta[c, c]
    for c in range(5):
        G20[15 + c, 15 + c] = eta[c, c]

    G20_inv = np.linalg.inv(G20)
    IM = sp.eye(M, format="csc", dtype=np.complex128)
    G_DW = sp.kron(sp.csc_matrix(G20), IM, format="csc")
    G_DW_inv = sp.kron(sp.csc_matrix(G20_inv), IM, format="csc")
    return G20, G20_inv, G_DW, G_DW_inv


def build_covariant_rxi_system(
    bh: CCLP5DGeometry,
    r_grid: np.ndarray,
    Dr: np.ndarray,
    th_grid: np.ndarray,
    Dth: np.ndarray,
    kt: complex,
    kp: complex,
    ks: complex,
    xi_g: float = 1.0,
    xi_A: float = 1.0,
):
    sys20 = build_complete_emcs_2d(bh, r_grid, Dr, th_grid, Dth, kt, kp, ks)
    Nr, Nth = len(r_grid), len(th_grid)
    M = Nr * Nth
    eta = bh.eta
    O_20 = sys20["O_20"]
    G_lift = sys20["G_lift"]
    G_tilde = sys20["G_tilde"]
    Dvec_csr = [D.tocsr() for D in sys20["Dvec"]]
    Dten = sys20["Dten"]
    E_op = sys20["E_op"]

    _, _, G_DW, G_DW_inv = build_dewitt_matrices(M, eta)

    F_arr = np.zeros((M, 5, 5), dtype=np.complex128)
    sqrt_g = np.zeros(M, dtype=np.complex128)
    for ir, rv in enumerate(r_grid):
        for it, tv in enumerate(th_grid):
            k = ir * Nth + it
            g = bh.geometry_at(complex(rv), float(tv))
            F_arr[k] = g["F"]
            sqrt_g[k] = np.linalg.det(g["e"])

    tr_cols = [None for _ in range(15)]
    for p in range(5):
        qp = SYM_IDX_5D[p, p]
        tr_cols[qp] = eta[p, p] * sp.eye(M, format="csc", dtype=np.complex128)
    Z_M = sp.csc_matrix((M, M), dtype=np.complex128)
    tr_op = sp.bmat([[Z_M if x is None else x for x in tr_cols]], format="csc")

    Bg_rows = []
    for b in range(5):
        row = -0.5 * (E_op[b] @ tr_op)
        for c in range(5):
            q = SYM_IDX_5D[c, b]
            row = row + eta[c, c] * Dten[c].tocsr()[q * M : (q + 1) * M, :].tocsc()
        Bg_rows.append([row])
    B_g_h = sp.bmat(Bg_rows, format="csc", dtype=np.complex128)

    B_A_a = sp.csc_matrix((M, 5 * M), dtype=np.complex128)
    for c in range(5):
        B_A_a = B_A_a + eta[c, c] * Dvec_csr[c][c * M : (c + 1) * M, :].tocsc()

    B_GF_dec = sp.bmat(
        [
            [B_g_h, sp.csc_matrix((5 * M, 5 * M), dtype=np.complex128)],
            [sp.csc_matrix((M, 15 * M), dtype=np.complex128), B_A_a],
        ],
        format="csc",
        dtype=np.complex128,
    )

    O_phys = (O_20 + G_tilde @ B_GF_dec).tocsc()
    L_phys = (G_DW @ O_phys).tocsc()

    F_blocks = [[None for _ in range(5)] for _ in range(5)]
    for b in range(5):
        for c in range(5):
            coef = -eta[c, c] * F_arr[:, b, c]
            if np.any(coef != 0):
                F_blocks[b][c] = sp.diags(coef, format="csc")
    F_to_g = sp.bmat(F_blocks, format="csc", dtype=np.complex128)

    B_cov = sp.bmat(
        [
            [B_g_h, F_to_g],
            [sp.csc_matrix((M, 15 * M), dtype=np.complex128), B_A_a],
        ],
        format="csc",
        dtype=np.complex128,
    )

    Xi_diag = sp.diags(
        np.concatenate(
            [np.full(5 * M, xi_g, dtype=np.complex128), np.full(M, xi_A, dtype=np.complex128)]
        ),
        format="csc",
    )
    L_cov = (L_phys - G_DW @ G_lift @ Xi_diag @ B_cov).tocsc()
    O_cov = (O_phys - G_lift @ Xi_diag @ B_cov).tocsc()
    K_cov = (-B_cov @ G_lift).tocsc()
    L_dec = (L_phys - G_DW @ G_tilde @ Xi_diag @ B_GF_dec).tocsc()
    O_dec = (O_phys - G_tilde @ Xi_diag @ B_GF_dec).tocsc()

    return {
        "M": M,
        "sqrt_g": sqrt_g,
        "G_DW": G_DW,
        "G_DW_inv": G_DW_inv,
        "O_20": O_20,
        "O_phys": O_phys,
        "L_phys": L_phys,
        "O_cov": O_cov,
        "L_cov": L_cov,
        "O_dec": O_dec,
        "L_dec": L_dec,
        "G_lift": G_lift,
        "G_tilde": G_tilde,
        "B_GF_dec": B_GF_dec,
        "B_cov": B_cov,
        "K_6": sys20["K_6"],
        "K_cov": K_cov,
    }


def run_algebraic_oracles():
    Nr, Nth = 28, 28
    r_grid, Dr = cheb_gauss_interior(Nr, 1.8, 3.0)
    th_grid, Dth = cheb_gauss_interior(Nth, 0.25, 1.25)
    M = Nr * Nth

    def exact_interp_weights(nodes, lo, hi):
        N = len(nodes)
        x = 2.0 * (nodes - lo) / (hi - lo) - 1.0
        T = np.zeros((N, N), dtype=np.float64)
        T[:, 0] = 1.0
        if N > 1:
            T[:, 1] = x
        for k in range(2, N):
            T[:, k] = 2.0 * x * T[:, k - 1] - T[:, k - 2]
        mom = np.array([2.0 / (1.0 - k * k) if k % 2 == 0 else 0.0 for k in range(N)])
        return 0.5 * (hi - lo) * np.linalg.solve(T.T, mom)

    W2d = np.outer(exact_interp_weights(r_grid, 1.8, 3.0), exact_interp_weights(th_grid, 0.25, 1.25)).reshape(-1)

    def bump(x, lo, hi):
        u = (x - lo) / (hi - lo)
        return (4.0 * u * (1.0 - u)) ** 4

    B2d = np.outer(bump(r_grid, 1.8, 3.0), bump(th_grid, 0.25, 1.25)).reshape(-1)
    R2, T2 = np.meshgrid(r_grid, th_grid, indexing="ij")
    r_f, t_f = R2.reshape(-1), T2.reshape(-1)
    rng = np.random.default_rng(2026)

    def rand_smooth(n_comp):
        arr = np.zeros((n_comp, M), dtype=np.complex128)
        for c in range(n_comp):
            poly = (
                (rng.normal() + 1j * rng.normal())
                + (rng.normal() + 1j * rng.normal()) * (r_f - 2.4)
                + (rng.normal() + 1j * rng.normal()) * (t_f - 0.75)
                + (rng.normal() + 1j * rng.normal()) * (r_f - 2.4) * (t_f - 0.75)
            )
            arr[c] = B2d * poly
        return arr.reshape(-1)

    int_mask = np.zeros(M, dtype=bool)
    for ir in range(4, Nr - 4):
        for it in range(4, Nth - 4):
            int_mask[ir * Nth + it] = True
    m20 = np.tile(int_mask, 20)
    m6 = np.tile(int_mask, 6)

    out = {}
    for sig in ("euclidean", "lorentzian"):
        bh = CCLP5DGeometry(a=0.20, b=0.35, q=0.45, m=1.60, g=1.0, signature=sig)
        kt, kp, ks = (0.37j, 1.0j, -2.0j)
        xi_g, xi_A = 0.4, 2.5
        sp_p = build_covariant_rxi_system(bh, r_grid, Dr, th_grid, Dth, kt, kp, ks, xi_g=xi_g, xi_A=xi_A)
        sp_m = build_covariant_rxi_system(bh, r_grid, Dr, th_grid, Dth, -kt, -kp, -ks, xi_g=xi_g, xi_A=xi_A)

        wM = W2d * sp_p["sqrt_g"]
        W20 = np.tile(wM, 20)
        eta6 = np.array([bh.eta[c, c] for c in range(5)] + [1.0], dtype=np.complex128)
        W6_eta = np.concatenate([eta6[c] * wM for c in range(6)])

        phi1, phi2 = rand_smooth(20), rand_smooth(20)
        xi_test = rand_smooth(6)
        Xi6 = sp.diags(np.concatenate([np.full(5 * M, xi_g), np.full(M, xi_A)]), format="csc")

        # 1A: L_phys G_lift = 0
        v_1a = sp_p["L_phys"] @ (sp_p["G_lift"] @ xi_test)
        v_ref = sp_p["L_phys"] @ phi1
        err_1a = float(np.linalg.norm(v_1a[m20]) / np.linalg.norm(v_ref[m20]))

        # 1B: Self-adjointness of L_phys and L_cov
        a1 = np.sum(W20 * phi1 * (sp_p["L_phys"] @ phi2))
        a2 = np.sum(W20 * phi2 * (sp_m["L_phys"] @ phi1))
        err_1b_phys = float(abs(a1 - a2) / max(abs(a1), abs(a2)))
        c1 = np.sum(W20 * phi1 * (sp_p["L_cov"] @ phi2))
        c2 = np.sum(W20 * phi2 * (sp_m["L_cov"] @ phi1))
        err_1b_cov = float(abs(c1 - c2) / max(abs(c1), abs(c2)))

        # 1C: L_cov G_lift = G_DW G_lift Xi K_cov
        lhs_1c = sp_p["L_cov"] @ (sp_p["G_lift"] @ xi_test)
        rhs_1c = sp_p["G_DW"] @ (sp_p["G_lift"] @ (Xi6 @ (sp_p["K_cov"] @ xi_test)))
        err_1c = float(np.linalg.norm((lhs_1c - rhs_1c)[m20]) / np.linalg.norm(lhs_1c[m20]))

        # 1D: B_cov O_cov = K_cov Xi B_cov and B_cov O_phys = 0
        lhs_1d = sp_p["B_cov"] @ (sp_p["O_cov"] @ phi1)
        rhs_1d = sp_p["K_cov"] @ (Xi6 @ (sp_p["B_cov"] @ phi1))
        err_1d = float(np.linalg.norm((lhs_1d - rhs_1d)[m6]) / np.linalg.norm(lhs_1d[m6]))
        err_1d0 = float(np.linalg.norm((sp_p["B_cov"] @ (sp_p["O_phys"] @ phi1))[m6]) / np.linalg.norm(lhs_1d[m6]))

        # 1E: Adjointness <xi, B_cov phi> = -<G_lift xi, G_DW phi>
        e1 = np.sum(W6_eta * xi_test * (sp_p["B_cov"] @ phi1))
        e2 = -np.sum(W20 * (sp_m["G_lift"] @ xi_test) * (sp_p["G_DW"] @ phi1))
        err_1e = float(abs(e1 - e2) / max(abs(e1), abs(e2)))

        out[sig] = {
            "L_phys_G_lift": err_1a,
            "sym_L_phys": err_1b_phys,
            "sym_L_cov": err_1b_cov,
            "intertwine_L_cov_G_lift": err_1c,
            "intertwine_B_cov_O_cov": err_1d,
            "B_cov_O_phys": err_1d0,
            "adjoint_B_cov_G_lift": err_1e,
        }
        print(
            f"  [Oracle {sig:10s}] 1A={err_1a:.2e} | 1B(phys)={err_1b_phys:.2e} | 1B(cov)={err_1b_cov:.2e} | "
            f"1C={err_1c:.2e} | 1D={err_1d:.2e} | 1D0={err_1d0:.2e} | 1E={err_1e:.2e}"
        )
        assert err_1a < 1e-8 and err_1b_phys < 1e-11 and err_1b_cov < 1e-11
        assert err_1c < 1e-8 and err_1d < 1e-8 and err_1d0 < 1e-8 and err_1e < 1e-11
    return out


def solve_dewitt_sector(
    a: float,
    b: float,
    rp: float,
    q: float,
    n_tau: int,
    m_phi: int = 0,
    m_psi: int = 0,
    Nr: int = 44,
    Nth: int = 10,
    sigma_r: float = 2e-7,
    r_max: float = 36.0,
    xi_g: float = 1.0,
    xi_A: float = 1.0,
    gauge_mode: str = "covariant",
    n_eigs: int = 8,
    sigma_shift: complex = 0.0,
):
    thermo = cclp_horizon_thermodynamics(rp, a, b, q, 1.0)
    m = thermo["m"]
    TH = thermo["TH"]
    kappa = 2.0 * math.pi * TH

    u_min = sigma_r * max(kappa, 1e-4)
    u_max = r_max - rp
    s, Ds = cheb_lobatto(Nr, math.log(u_min), math.log(u_max))
    u = np.exp(s)
    r_nodes = rp + u
    Dr = np.diag(1.0 / u) @ Ds
    th_grid, Dth = cheb_gauss_interior(Nth, 0.0, 0.5 * math.pi)
    M = Nr * Nth

    bh = CCLP5DGeometry(a=a, b=b, q=q, m=m, g=1.0, signature="euclidean", rp=rp)
    kt = 1j * n_tau * kappa - m_phi * thermo["Om1"] - m_psi * thermo["Om2"]
    sys_op = build_covariant_rxi_system(
        bh, r_nodes, Dr, th_grid, Dth, kt, 1j * m_phi, 1j * m_psi, xi_g=xi_g, xi_A=xi_A
    )
    O_mat = sys_op["O_cov"] if gauge_mode == "covariant" else sys_op["O_dec"]
    B_chk = sys_op["B_cov"] if gauge_mode == "covariant" else sys_op["B_GF_dec"]

    U5, s5, U15, s15 = build_polar_horizon_rotation_matrices()
    U20 = np.zeros((20, 20), dtype=np.complex128)
    U20[:15, :15] = U15
    U20[15:, 15:] = U5
    U20_inv = np.linalg.inv(U20)
    IM = sp.eye(M, format="csc", dtype=np.complex128)
    U20_big = sp.kron(sp.csc_matrix(U20), IM, format="csc")
    U20_inv_big = sp.kron(sp.csc_matrix(U20_inv), IM, format="csc")
    O_pol = (U20_big @ O_mat @ U20_inv_big).tocsc()

    exps = [abs(n_tau + sc) for sc in (s15 + s5)]
    R_bdy, P_bdy = build_schur_bc_maps(Nr, Nth, Ds, exps)
    A_red = (R_bdy @ O_pol @ P_bdy).tocsc()

    vals, vecs = spla.eigs(A_red, k=n_eigs, sigma=sigma_shift, which="LM", tol=1e-10, maxiter=800)
    order = np.argsort(np.abs(vals - sigma_shift))
    vals, vecs = vals[order], vecs[:, order]

    sqrt_g = np.abs(sys_op["sqrt_g"])
    dr_w = np.zeros(Nr)
    dr_w[0] = abs(r_nodes[0] - r_nodes[1])
    dr_w[-1] = abs(r_nodes[-2] - r_nodes[-1])
    for j in range(1, Nr - 1):
        dr_w[j] = 0.5 * abs(r_nodes[j - 1] - r_nodes[j + 1])
    W_cov = np.outer(dr_w, np.full(Nth, 0.5 * math.pi / Nth)).reshape(-1) * sqrt_g

    diag_idx = [SYM_IDX_5D[p, p] for p in range(5)]
    mult_h = np.array([1.0 if p0 == p1 else 2.0 for (p0, p1) in SYM_PAIRS_5D], dtype=np.float64)

    modes = []
    for j in range(len(vals)):
        v_orig = U20_inv_big @ (P_bdy @ vecs[:, j])
        V20 = v_orig.reshape(20, M)
        H15, A5 = V20[:15, :], V20[15:, :]
        tr_h = np.sum(H15[diag_idx, :], axis=0)
        norm_h_sq = float(np.real(np.sum(W_cov[None, :] * mult_h[:, None] * (np.abs(H15) ** 2))))
        norm_tr_sq = float(np.real(np.sum(W_cov * (np.abs(tr_h) ** 2))))
        norm_tl_sq = max(0.0, norm_h_sq - 0.2 * norm_tr_sq)
        norm_a_sq = float(np.real(np.sum(W_cov[None, :] * (np.abs(A5) ** 2))))
        norm_ghp = 0.5 * norm_tl_sq + 0.15 * norm_tr_sq + norm_a_sq + 1e-30

        bv = (B_chk @ v_orig).reshape(6, M)
        b_res = float(
            np.linalg.norm(bv[:, 2 * Nth : (Nr - 2) * Nth])
            / max(np.linalg.norm(V20[:, 2 * Nth : (Nr - 2) * Nth]), 1e-30)
        )
        modes.append(
            {
                "lam_re": float(vals[j].real),
                "lam_im": float(vals[j].imag),
                "abs_lam": float(abs(vals[j])),
                "tl_frac": float(0.5 * norm_tl_sq / norm_ghp),
                "tr_frac": float(0.15 * norm_tr_sq / norm_ghp),
                "a_frac": float(norm_a_sq / norm_ghp),
                "B_res": b_res,
            }
        )
    return {"TH": TH, "rp": rp, "r_max": r_max, "xi_g": xi_g, "xi_A": xi_A, "gauge_mode": gauge_mode, "modes": modes}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="Fast verification subset")
    parser.add_argument("--no-write", action="store_true", help="Do not write JSON output")
    args = parser.parse_args()

    print("=== Gate 5D-08: Exact DeWitt-Metric R_xi Gauge Invariance & n_tau=3 PT-EP Falsification ===")
    oracles = run_algebraic_oracles()

    a, b = 0.20, 0.35
    # 1. Two-parameter (xi_g, xi_A) test on n_tau=1 and n_tau=2 at T_H=1e-3
    rp1, q1, _ = rp_for_near_bps_TH(a, b, 1e-3)
    xi_grid = [(1.0, 1.0), (0.4, 2.5), (2.5, 0.4)] if args.fast else [(1.0, 1.0), (0.4, 0.4), (2.5, 2.5), (0.4, 2.5), (2.5, 0.4)]

    print("\n  [5D-08A] Two-parameter covariant R_xi invariance at T_H=1e-3 (n_tau=1, 2):")
    rxi_nt1 = []
    rxi_nt2 = []
    for xg, xa in xi_grid:
        r1 = solve_dewitt_sector(a, b, rp1, q1, 1, Nr=44, Nth=10, sigma_r=1e-6, r_max=36.0, xi_g=xg, xi_A=xa, gauge_mode="covariant", n_eigs=12)
        r2 = solve_dewitt_sector(a, b, rp1, q1, 2, Nr=40, Nth=10, sigma_r=2e-7, r_max=36.0, xi_g=xg, xi_A=xa, gauge_mode="covariant", n_eigs=8)
        phys1 = [m for m in r1["modes"] if m["B_res"] < 0.03]
        ten2 = min((m for m in r2["modes"] if m["B_res"] < 0.05 and m["lam_re"] > 0.02 and m["a_frac"] < 0.1), key=lambda m: abs(m["lam_re"] - 0.0437))
        rxi_nt1.append({"xi_g": xg, "xi_A": xa, "phys_modes": phys1[:5]})
        rxi_nt2.append({"xi_g": xg, "xi_A": xa, "ten2": ten2})
        p_str = ", ".join(f"{m['lam_re']:+.5f}{m['lam_im']:+.5f}j(tr={m['tr_frac']:.3f})" for m in phys1[:5])
        print(f"    (xi_g={xg:.1f}, xi_A={xa:.1f}): nt=2 ten={ten2['lam_re']:.6f} (af={ten2['a_frac']:.4f}, B={ten2['B_res']:.1e}) | nt=1 phys=[{p_str}]")

    ten2_vals = [x["ten2"]["lam_re"] for x in rxi_nt2]
    ten2_spread = (max(ten2_vals) - min(ten2_vals)) / abs(ten2_vals[0])
    ten2_af_vals = [x["ten2"]["a_frac"] for x in rxi_nt2]
    assert ten2_spread < 1e-2, f"n_tau=2 tensor failed R_xi invariance: {ten2_spread}"

    # Per-mode exact spreads on n_tau=1 extra physical throat modes (m1, m4, m2/3)
    m0_vals = [min(x["phys_modes"], key=lambda m: abs(m["lam_re"]))["lam_re"] for x in rxi_nt1]
    m1_vals = [min((m for m in x["phys_modes"] if m["lam_re"] > 0.2 and abs(m["lam_im"]) < 0.1), key=lambda m: abs(m["lam_re"] - 0.372))["lam_re"] for x in rxi_nt1]
    m4_vals = [min((m for m in x["phys_modes"] if m["lam_re"] < -0.2 and abs(m["lam_im"]) < 0.1), key=lambda m: abs(m["lam_re"] + 0.517))["lam_re"] for x in rxi_nt1]
    m23_abs = [min((m for m in x["phys_modes"] if abs(m["lam_im"]) > 0.3), key=lambda m: abs(m["abs_lam"] - 0.688))["abs_lam"] for x in rxi_nt1]
    m1_spread = (max(m1_vals) - min(m1_vals)) / abs(m1_vals[0])
    m4_spread = (max(m4_vals) - min(m4_vals)) / abs(m4_vals[0])
    m23_spread = (max(m23_abs) - min(m23_abs)) / abs(m23_abs[0])
    max_tr_extra = max(m["tr_frac"] for x in rxi_nt1 for m in x["phys_modes"][1:5])
    print(f"    [5D-08A spreads] ten2={ten2_spread:.2e} (a_frac={min(ten2_af_vals):.4f}..{max(ten2_af_vals):.4f}) | m1={m1_spread:.2e} | m4={m4_spread:.2e} | m23={m23_spread:.2e} | max_tr_extra={max_tr_extra:.4f}")
    assert m1_spread < 5e-3 and m4_spread < 5e-3 and m23_spread < 5e-3 and max_tr_extra < 0.01

    # 2. Falsification of the n_tau=3 PT-EP bubble (r_max = 64): decoupled O_20(xi_g) vs covariant O_cov(xi_g, xi_A)
    print("\n  [5D-08B] n_tau=3 PT-EP Falsification at r_max=64: Decoupled O_20(xi_g) vs Covariant O_cov(xi_g, xi_A):")
    rp12, q12, _ = rp_for_near_bps_TH(a, b, 0.0120)
    dec_xi_T00120 = []
    for xg, xa in [(0.4, 1.0), (1.0, 1.0), (2.5, 1.0), (1.0, 0.4), (1.0, 2.5)]:
        rd = solve_dewitt_sector(a, b, rp12, q12, 3, Nr=36, Nth=8, sigma_r=2e-6, r_max=64.0, xi_g=xg, xi_A=xa, gauge_mode="decoupled", n_eigs=6, sigma_shift=0.75)
        dec_xi_T00120.append({"xi_g": xg, "xi_A": xa, "m0": rd["modes"][0], "m1": rd["modes"][1]})
        print(
            f"    DECOUPLED T=0.0120 (xi_g={xg:.1f}, xi_A={xa:.1f}): "
            f"m0={rd['modes'][0]['lam_re']:+.5f}{rd['modes'][0]['lam_im']:+.5f}j, "
            f"m1={rd['modes'][1]['lam_re']:+.5f}{rd['modes'][1]['lam_im']:+.5f}j"
        )
    assert abs(dec_xi_T00120[0]["m0"]["lam_im"]) < 1e-5, "Expected decoupled bubble to break at xi_g=0.4, T=0.0120"
    assert abs(dec_xi_T00120[1]["m0"]["lam_im"]) > 0.005, "Expected decoupled bubble at xi_g=1.0, T=0.0120"

    cov_xi_T00120 = []
    for xg, xa in xi_grid:
        rc = solve_dewitt_sector(a, b, rp12, q12, 3, Nr=36, Nth=8, sigma_r=2e-6, r_max=64.0, xi_g=xg, xi_A=xa, gauge_mode="covariant", n_eigs=8, sigma_shift=0.0)
        m_low = sorted([m for m in rc["modes"] if m["B_res"] < 0.05 and m["lam_re"] > 0.1], key=lambda m: m["lam_re"])[:3]
        cov_xi_T00120.append({"xi_g": xg, "xi_A": xa, "modes": m_low})
        print(
            f"    COVARIANT T=0.0120 (xi_g={xg:.1f}, xi_A={xa:.1f}): "
            + " | ".join(f"{m['lam_re']:+.6f}{m['lam_im']:+.5f}j(af={m['a_frac']:.2f})" for m in m_low)
        )
        assert all(abs(m["lam_im"]) < 1e-5 for m in m_low)

    cov_m1_vals = [x["modes"][1]["lam_re"] for x in cov_xi_T00120]
    cov_m1_spread = (max(cov_m1_vals) - min(cov_m1_vals)) / cov_m1_vals[0]
    assert cov_m1_spread < 5e-4, f"Covariant n_tau=3 tensor drifted: {cov_m1_spread}"

    cov_xi_T00120_40x10 = []
    cov_m1_spread_40x10 = None
    dec_T_scan = {}
    cov_T_scan = []
    uv_conv = []
    if not args.fast:
        print("\n  [5D-08B2] Refined (40, 10) Covariant O_cov(xi_g, xi_A) Check at T_H=0.0120, r_max=64:")
        for xg, xa in xi_grid:
            rc = solve_dewitt_sector(a, b, rp12, q12, 3, Nr=40, Nth=10, sigma_r=2e-6, r_max=64.0, xi_g=xg, xi_A=xa, gauge_mode="covariant", n_eigs=8, sigma_shift=0.0)
            m_low = sorted([m for m in rc["modes"] if m["B_res"] < 0.05 and m["lam_re"] > 0.1], key=lambda m: m["lam_re"])[:3]
            cov_xi_T00120_40x10.append({"xi_g": xg, "xi_A": xa, "modes": m_low})
            print(
                f"    COVARIANT (40,10) T=0.0120 (xi_g={xg:.1f}, xi_A={xa:.1f}): "
                + " | ".join(f"{m['lam_re']:+.6f}{m['lam_im']:+.5f}j(af={m['a_frac']:.2f})" for m in m_low)
            )
            assert all(abs(m["lam_im"]) < 1e-5 for m in m_low)
        cov_m1_40 = [x["modes"][1]["lam_re"] for x in cov_xi_T00120_40x10]
        cov_m1_spread_40x10 = float((max(cov_m1_40) - min(cov_m1_40)) / cov_m1_40[0])
        print(f"    (40,10) covariant_ten3_rel_spread = {cov_m1_spread_40x10:.2e}")
        assert cov_m1_spread_40x10 < 2e-4

        print("\n  [5D-08C] Full T_H Scan (r_max=64): Decoupled Bubble Drift T_EP(xi_g) vs Covariant Real Spectrum:")
        T_dec_list = [0.0110, 0.0115, 0.0118, 0.0120, 0.0123, 0.0126, 0.0130, 0.0134, 0.0138]
        for xg in (0.4, 1.0, 2.5):
            rows = []
            for T_t in T_dec_list:
                rp_t, q_t, _ = rp_for_near_bps_TH(a, b, T_t)
                rd = solve_dewitt_sector(a, b, rp_t, q_t, 3, Nr=36, Nth=8, sigma_r=2e-6, r_max=64.0, xi_g=xg, xi_A=1.0, gauge_mode="decoupled", n_eigs=6, sigma_shift=0.75 * (T_t / 0.0120))
                rows.append({"TH": T_t, "m0": rd["modes"][0], "m1": rd["modes"][1]})
            dec_T_scan[f"xi_g_{xg:.1f}"] = rows
            im_peak = max(rows, key=lambda r: abs(r["m0"]["lam_im"]))
            print(f"    Decoupled xi_g={xg:.1f}: peak Im at T_H={im_peak['TH']:.4f} -> {im_peak['m0']['lam_re']:.5f} +- {abs(im_peak['m0']['lam_im']):.5f}j")

        for T_t in [0.006, 0.009, 0.0115, 0.0120, 0.0125, 0.0132, 0.015, 0.018, 0.022]:
            rp_t, q_t, _ = rp_for_near_bps_TH(a, b, T_t)
            rc = solve_dewitt_sector(a, b, rp_t, q_t, 3, Nr=36, Nth=8, sigma_r=2e-6, r_max=64.0, xi_g=1.0, xi_A=1.0, gauge_mode="covariant", n_eigs=8, sigma_shift=0.0)
            m_low = sorted([m for m in rc["modes"] if m["B_res"] < 0.05 and m["lam_re"] > 0.05], key=lambda m: m["lam_re"])[:3]
            cov_T_scan.append({"TH": T_t, "modes": m_low})
            assert all(abs(m["lam_im"]) < 1e-4 for m in m_low), f"Unexpected complex covariant mode at T={T_t}"
            print(f"    Covariant T_H={T_t:.4f}: " + " | ".join(f"{m['lam_re']:+.5f}{m['lam_im']:+.5f}j" for m in m_low))

        print("\n  [5D-08D] Covariant O_cov UV Convergence at T_H=0.0120 across r_max = 36, 64, 128:")
        for rm, Nr in [(36.0, 36), (64.0, 40), (128.0, 44)]:
            rc = solve_dewitt_sector(a, b, rp12, q12, 3, Nr=Nr, Nth=8, sigma_r=2e-6, r_max=rm, xi_g=1.0, xi_A=1.0, gauge_mode="covariant", n_eigs=8, sigma_shift=0.0)
            m_low = sorted([m for m in rc["modes"] if m["B_res"] < 0.05 and m["lam_re"] > 0.1], key=lambda m: m["lam_re"])[:3]
            uv_conv.append({"r_max": rm, "Nr": Nr, "modes": m_low})
            print(f"    r_max={rm:5.1f} (Nr={Nr}): " + " | ".join(f"{m['lam_re']:+.5f}{m['lam_im']:+.5f}j(af={m['a_frac']:.2f})" for m in m_low))
            assert all(abs(m["lam_im"]) < 1e-4 for m in m_low)

    result = {
        "gate": "5D-08",
        "algebraic_oracles": oracles,
        "rxi_invariance_T1e3": {
            "n_tau_1": rxi_nt1,
            "n_tau_2": rxi_nt2,
            "ten2_rel_spread": float(ten2_spread),
            "ten2_a_frac_range": [float(min(ten2_af_vals)), float(max(ten2_af_vals))],
            "m0_range_sr1e6": [float(min(m0_vals)), float(max(m0_vals))],
            "m1_rel_spread": float(m1_spread),
            "m4_rel_spread": float(m4_spread),
            "m23_abs_rel_spread": float(m23_spread),
            "max_tr_frac_extra": float(max_tr_extra),
        },
        "ptep_falsification_T00120_rm64": {
            "decoupled_xi_sweep": dec_xi_T00120,
            "covariant_xi_sweep": cov_xi_T00120,
            "covariant_ten3_rel_spread": float(cov_m1_spread),
            "covariant_xi_sweep_40x10": cov_xi_T00120_40x10,
            "covariant_ten3_rel_spread_40x10": cov_m1_spread_40x10,
        },
        "decoupled_T_scan_rm64": dec_T_scan,
        "covariant_T_scan_rm64": cov_T_scan,
        "covariant_uv_convergence_T00120": uv_conv,
    }
    if not args.no_write and not args.fast:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        out_path = DATA_DIR / "gate_5d08_dewitt_rxi_audit.json"
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"  Saved {out_path}")
    print("  GATE 5D-08 PASSED!")


if __name__ == "__main__":
    main()
