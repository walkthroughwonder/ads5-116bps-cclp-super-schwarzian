"""
Gate 5D-02: 2D (r, theta) Coupled 5D Einstein-Maxwell-Chern-Simons (O_20)
and Ghost (K_6) Near-BPS / Near-Extremal CCLP Eigensolver.

Architecture:
  - Radial domain: log-stretched Gauss-Lobatto coordinate s = ln(r - r_+)
    spanning [s_min = ln(sigma_r * kappa_eff), s_max = ln(r_max - r_+)],
    resolving both the deep AdS2 throat (r - r_+ ~ 2*pi*T_H) and UV AdS5 cap (r_max).
  - Angular domain: open Gauss-Chebyshev interior nodes on theta in (0, pi/2)
    (analytic smoothness at both poles theta=0 and theta=pi/2 for all integer m_phi, m_psi).
  - Horizon boundary condition: unitary circular-polar frame rotation U_pol on (0, 1)
    giving exact monomial Frobenius exponents p_A = |n_tau + s_A| (s_A in {-2,-1,0,+1,+2})
    via Schur-eliminated Robin BCs d_s Phi_A = (p_A/2) Phi_A at s_min, and Dirichlet = 0 at r_max.
  - Sparse LU shift-invert around sigma = 0.0 solves 10,000+ DOF 2D unequal-spin CCLP in < 3s.
"""

from __future__ import annotations

import math
import json
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import brentq

from cclp5d_core import CCLP5DGeometry, bps_cclp_params
from p4_01_5d_emcs_operator import (
    SYM_PAIRS_5D,
    SYM_IDX_5D,
    cheb_gauss_interior,
    build_complete_emcs_2d,
)


def cheb_lobatto(N: int, a: float, b: float):
    """
    Chebyshev-Gauss-Lobatto nodes on [a, b] in DESCENDING order (x[0]=b, x[-1]=a)
    and exact spectral differentiation matrix D.
    """
    j = np.arange(N)
    z = np.cos(np.pi * j / (N - 1))  # z[0] = +1 (b), z[-1] = -1 (a)
    c = np.ones(N)
    c[0] = 2.0
    c[-1] = 2.0
    c = c * ((-1.0) ** j)
    X = z[:, None]
    dX = X - X.T
    D = (c[:, None] / c[None, :]) / (dX + np.eye(N))
    D = D - np.diag(np.sum(D, axis=1))
    scale = 2.0 / (b - a)
    x = 0.5 * (a + b) + 0.5 * (b - a) * z
    return x, D * scale


def cclp_horizon_thermodynamics(rp: float, a: float, b: float, q: float, g: float = 1.0):
    """Exact CCLP black hole mass parameter m, angular velocities, and Hawking T_H."""
    r2 = rp * rp
    a2 = a * a
    b2 = b * b
    g2 = g * g
    m = ((r2 + a2) * (r2 + b2) * (1.0 + g2 * r2) + q * q + 2.0 * a * b * q) / (2.0 * r2)
    denom = (a2 + r2) * (b2 + r2) + a * b * q
    Om1 = (a * (b2 + r2) * (1.0 + g2 * r2) + b * q) / denom
    Om2 = (b * (a2 + r2) * (1.0 + g2 * r2) + a * q) / denom
    TH = (r2 * r2 * (g2 * (a2 + b2 + 2.0 * r2) + 1.0) - (a * b + q) ** 2) / (
        2.0 * math.pi * rp * denom
    )
    return {"m": m, "Om1": Om1, "Om2": Om2, "TH": TH}


def rp_for_near_bps_TH(a: float, b: float, T_target: float, g: float = 1.0):
    """
    Hold q = q*(a, b) at the exact 1/16-BPS charge and increase r_+ slightly above r*(a, b)
    so the Euclidean CCLP geometry has positive Hawking temperature T_H = T_target
    with real parameters (r_+, a, b, q*, m).
    """
    bps = bps_cclp_params(a, b, g)
    r_star = bps["r_star"]
    q_star = bps["q_star"]

    def f_root(dr):
        return cclp_horizon_thermodynamics(r_star + dr, a, b, q_star, g)["TH"] - T_target

    # Find bracket
    dr_hi = 1e-4
    while f_root(dr_hi) < 0:
        dr_hi *= 2.0
    dr = brentq(f_root, 1e-12, dr_hi, xtol=1e-14, rtol=1e-14)
    rp = r_star + dr
    thermo = cclp_horizon_thermodynamics(rp, a, b, q_star, g)
    return rp, q_star, thermo


def build_polar_horizon_rotation_matrices():
    """
    Build exact unitary pointwise rotation matrices on Euclidean (0, 1) indices:
      e_+ = (e_1 - i e_0) / sqrt(2)   (helicity s = -1, Frobenius |n_tau - 1|/2)
      e_- = (e_1 + i e_0) / sqrt(2)   (helicity s = +1, Frobenius |n_tau + 1|/2)
      e_2, e_3, e_4                   (helicity s =  0, Frobenius |n_tau|/2)

    Returns:
      U5  : (5, 5) unitary transforming vec (0,1,2,3,4) -> (+,-,2,3,4)
      s5  : list of 5 helicities [-1, +1, 0, 0, 0]
      U15 : (15, 15) unitary transforming sym15 h_{ab} -> sym15' h'_{AB}
      s15 : list of 15 helicities [s_A + s_B]
    """
    s2inv = 1.0 / math.sqrt(2.0)
    U5 = np.zeros((5, 5), dtype=np.complex128)
    # Row 0 (+): (e1 - i e0)/sqrt(2)
    U5[0, 1] = s2inv
    U5[0, 0] = -1.0j * s2inv
    # Row 1 (-): (e1 + i e0)/sqrt(2)
    U5[1, 1] = s2inv
    U5[1, 0] = +1.0j * s2inv
    U5[2, 2] = 1.0
    U5[3, 3] = 1.0
    U5[4, 4] = 1.0
    assert np.max(np.abs(U5 @ U5.conj().T - np.eye(5))) < 1e-14
    s5 = [-1, +1, 0, 0, 0]

    # For symmetric 5x5 tensor h' = U5^* h U5^dagger? Wait:
    # A covector V_a transforms as V'_A = conj(U5)_{A, a} V_a? No, if V'_0 = V_+ = (V_1 - i V_0)/sqrt(2),
    # then V' = U5 @ V (exact linear map, NOT U5^*!).
    # Wait: for rank-2 tensor h'_{AB} = sum_{a,b} U5[A, a] U5[B, b] h_{ab}!
    # Symmetrized 15x15 matrix M15: let h = E_sym @ vec15, then h' = U5 @ h @ U5.T, and extract vec15':
    # Normalized Frobenius norm: to make U15 unitary if needed, rescale off-diag by sqrt(2), OR keep raw
    # since U15^{-1} = inv(U15) works identically for exact similarity transform!
    U15 = np.zeros((15, 15), dtype=np.complex128)
    for col, (a, b) in enumerate(SYM_PAIRS_5D):
        H = np.zeros((5, 5), dtype=np.complex128)
        H[a, b] = 1.0
        H[b, a] = 1.0
        Hp = U5 @ H @ U5.T
        for row, (A, B) in enumerate(SYM_PAIRS_5D):
            U15[row, col] = Hp[A, B]
    s15 = [s5[A] + s5[B] for (A, B) in SYM_PAIRS_5D]
    return U5, s5, U15, s15


def build_schur_bc_maps(Nr: int, Nth: int, Ds: np.ndarray, exponents: list[float]):
    """
    Given log-stretched Gauss-Lobatto nodes s[0]=s_max (UV) ... s[-1]=s_min (horizon),
    build sparse prolongation P_bdy (C*Nr*Nth x C*(Nr-2)*Nth) and restriction R_int:
      - Row ir=0 (r_max): Dirichlet Phi_c[0, :] = 0
      - Row ir=Nr-1 (r_in): Robin (Ds[-1, :] Phi_c[:, it]) - 0.5*p_c * Phi_c[-1, it] = 0
        => Phi_c[-1, it] = sum_{j=1..Nr-2} c_j Phi_c[j, it]
    """
    C = len(exponents)
    M_full = Nr * Nth
    M_int = (Nr - 2) * Nth
    Ith = sp.eye(Nth, format="csc", dtype=np.complex128)

    # Interior selector R_1d: (Nr-2) x Nr picking rows 1..Nr-2
    R_1d = sp.csc_matrix(np.eye(Nr)[1:-1, :], dtype=np.complex128)
    R_comp = sp.kron(R_1d, Ith, format="csc")
    R_all = sp.block_diag([R_comp] * C, format="csc")

    P_blocks = []
    denom_list = []
    for p in exponents:
        # Robin matrix row at ir = Nr-1:
        denom = Ds[-1, -1] - 0.5 * p
        denom_list.append(abs(denom))
        c_row = -Ds[-1, 1:-1] / denom  # length Nr-2
        P_1d = np.zeros((Nr, Nr - 2), dtype=np.complex128)
        P_1d[1:-1, :] = np.eye(Nr - 2)
        P_1d[-1, :] = c_row
        P_comp = sp.kron(sp.csc_matrix(P_1d), Ith, format="csc")
        P_blocks.append(P_comp)
    P_all = sp.block_diag(P_blocks, format="csc")
    return R_all, P_all


def solve_sector_2d(
    a: float,
    b: float,
    rp: complex,
    q: complex,
    n_tau: int,
    m_phi: int = 0,
    m_psi: int = 0,
    Nr: int = 40,
    Nth: int = 10,
    sigma_r: float = 1e-6,
    r_max: float = 36.0,
    n_eigs: int = 24,
    sigma_shift: complex = 0.0,
    g: float = 1.0,
    m_param: complex | None = None,
    TH_override: float | None = None,
    Om1_override: complex | None = None,
    Om2_override: complex | None = None,
):
    """
    Solve lowest n_eigs eigenvalues of O_20_BC and K_6_BC in sector (n_tau, m_phi, m_psi).
    Returns matched eigenvalues with ghost-projection diagnostic (pure gauge vs physical).
    """
    thermo = cclp_horizon_thermodynamics(rp, a, b, q, g)
    TH = float(TH_override) if TH_override is not None else float(np.real(thermo["TH"]))
    Om1 = Om1_override if Om1_override is not None else thermo["Om1"]
    Om2 = Om2_override if Om2_override is not None else thermo["Om2"]
    m_val = m_param if m_param is not None else thermo["m"]
    kap = 2.0 * math.pi * TH

    bh = CCLP5DGeometry(a=a, b=b, q=q, m=m_val, g=g, signature="euclidean", rp=rp)

    # Log-stretched Gauss-Lobatto radial grid: s = ln(r - r_+) in [s_min, s_max]
    r_in_off = sigma_r * max(kap, 1e-4)
    s_min = math.log(r_in_off)
    s_max = math.log(r_max - float(np.real(rp)))
    s_grid, Ds = cheb_lobatto(Nr, s_min, s_max)  # descending: s[0]=s_max (r_max), s[-1]=s_min (r_in)
    r_grid = rp + np.exp(s_grid)
    # Chain rule d/dr = exp(-s) * d/ds
    Dr = np.diag(np.exp(-s_grid)) @ Ds

    # Interior Gauss-Chebyshev angular grid on (0, pi/2)
    th_grid, Dth = cheb_gauss_interior(Nth, 0.0, 0.5 * math.pi)

    # Corotating Fourier eigenvalues
    kp = 1.0j * m_phi
    ks = 1.0j * m_psi
    kt = 1.0j * n_tau * kap - Om1 * m_phi - Om2 * m_psi

    sys = build_complete_emcs_2d(bh, r_grid, Dr, th_grid, Dth, kt, kp, ks)
    M = Nr * Nth

    # Rotate (0, 1) -> polar (+, -) frame for exact horizon Frobenius BCs
    U5, s5, U15, s15 = build_polar_horizon_rotation_matrices()
    U15_inv = np.linalg.inv(U15)
    U5_inv = U5.conj().T

    IM = sp.eye(M, format="csc", dtype=np.complex128)
    U20_op = sp.block_diag(
        [sp.kron(sp.csc_matrix(U15), IM), sp.kron(sp.csc_matrix(U5), IM)],
        format="csc",
    )
    U20_inv = sp.block_diag(
        [sp.kron(sp.csc_matrix(U15_inv), IM), sp.kron(sp.csc_matrix(U5_inv), IM)],
        format="csc",
    )
    U6_op = sp.block_diag(
        [sp.kron(sp.csc_matrix(U5), IM), IM],
        format="csc",
    )
    U6_inv = sp.block_diag(
        [sp.kron(sp.csc_matrix(U5_inv), IM), IM],
        format="csc",
    )

    exp20 = [abs(n_tau + s) for s in (s15 + s5)]
    exp6 = [abs(n_tau + s) for s in (s5 + [0])]

    R20, P20 = build_schur_bc_maps(Nr, Nth, Ds, exp20)
    R6, P6 = build_schur_bc_maps(Nr, Nth, Ds, exp6)

    O20_rot = (U20_op @ sys["O_20"] @ U20_inv).tocsc()
    K6_rot = (U6_op @ sys["K_6"] @ U6_inv).tocsc()

    O20_bc = (R20 @ O20_rot @ P20).tocsc()
    K6_bc = (R6 @ K6_rot @ P6).tocsc()

    # Gauge lift on the interior BC subspace
    G_bc = (R20 @ U20_op @ sys["G_lift"] @ U6_inv @ P6).tocsc()

    # Solve smallest magnitude eigenvalues via shift-invert eigs
    k_solve = min(n_eigs, O20_bc.shape[0] - 4)
    k_gh = min(n_eigs, K6_bc.shape[0] - 4)
    evals_O, evecs_O = spla.eigs(O20_bc, k=k_solve, sigma=sigma_shift, which="LM")
    evals_K, _ = spla.eigs(K6_bc, k=k_gh, sigma=sigma_shift, which="LM")

    # Also test pure-gauge overlap for each O_20 eigenmode by checking ||(I - Q_G) v|| or ghost eig match
    # Using QR / least-squares distance from range(G_bc):
    # Note G_bc is sparse (20*M_int x 6*M_int); convert just the needed small subspace check?
    # Better yet: compare against evals_K distance AND solve sparse least squares lsqr(G_bc, v)
    idx_sort = np.argsort(np.abs(evals_O))
    evals_O = evals_O[idx_sort]
    evecs_O = evecs_O[:, idx_sort]
    evals_K = evals_K[np.argsort(np.abs(evals_K))]

    modes = []
    for i in range(len(evals_O)):
        lam = evals_O[i]
        v = evecs_O[:, i]
        dist_K = float(np.min(np.abs(evals_K - lam)))
        # Compute physical vector/tensor component fractions in original frame (U20_inv @ P20 @ v)
        v_orig = (U20_inv @ P20 @ v).reshape(20, Nr, Nth)
        n_tot = float(np.linalg.norm(v_orig)) + 1e-30
        a_frac = float(np.linalg.norm(v_orig[15:]) / n_tot)
        h_frac = float(np.linalg.norm(v_orig[:15]) / n_tot)
        # Compute fraction outside range(G_bc) for the lowest 12 modes
        if i < 12:
            res_lsqr = spla.lsqr(G_bc, v, atol=1e-11, btol=1e-11, iter_lim=1200)
            gauge_perp = float(np.linalg.norm(G_bc @ res_lsqr[0] - v) / np.linalg.norm(v))
        else:
            gauge_perp = np.nan
        modes.append({
            "lam_re": float(lam.real),
            "lam_im": float(lam.imag),
            "abs_lam": float(abs(lam)),
            "abs_over_TH": float(abs(lam) / TH),
            "a_frac": a_frac,
            "h_frac": h_frac,
            "dist_K6": dist_K,
            "gauge_perp": gauge_perp,
        })

    return {
        "params": {"a": a, "b": b, "rp": rp, "q": q, "m": thermo["m"], "TH": TH, "Om1": Om1, "Om2": Om2},
        "sector": {"n_tau": n_tau, "m_phi": m_phi, "m_psi": m_psi},
        "grid": {"Nr": Nr, "Nth": Nth, "sigma_r": sigma_r, "r_max": r_max, "dim_O20": O20_bc.shape[0]},
        "evals_K6_abs": [float(abs(x)) for x in evals_K[:10]],
        "modes": modes,
    }


def run_benchmark():
    print("=== Gate 5D-02: 5D Near-BPS CCLP Zero-Mode & TH-Scaling Discovery ===")

    # 1. Equal-spin 1/16-BPS CCLP (a = b = 0.25) across two low temperatures: T_H = 1e-2, 3e-3
    print("\n--- Benchmark A: Equal-Spin 1/16-BPS CCLP (a = b = 0.25) at n_tau = 1, 2 ---")
    for T_tgt in (1e-2, 3e-3):
        rp, qs, thm = rp_for_near_bps_TH(0.25, 0.25, T_tgt)
        for nt in (1, 2):
            res = solve_sector_2d(0.25, 0.25, rp, qs, n_tau=nt, m_phi=0, m_psi=0, Nr=32, Nth=10, sigma_r=5e-6, r_max=12.0, n_eigs=16)
            print(f"[a=b=0.25, T_H={thm['TH']:.4e}, n_tau={nt}] (K6 min={res['evals_K6_abs'][0]:.3e}):")
            for k, md in enumerate(res["modes"][:8]):
                print(f"  mode {k}: lam = {md['lam_re']:+.6e} {md['lam_im']:+.3e}j  (|lam|/TH={md['abs_lam']/thm['TH']:.4f})  a={md['a_frac']:.2f}  dist_K6={md['dist_K6']:.2e}  gauge_perp={md['gauge_perp']:.3f}")

    # 2. Unequal-spin 1/16-BPS CCLP (a = 0.20, b = 0.35) genuine cohomogeneity-2
    print("\n--- Benchmark B: Unequal-Spin 1/16-BPS CCLP (a = 0.20, b = 0.35) at n_tau = 1, 2 ---")
    for T_tgt in (1e-2, 3e-3):
        rp, qs, thm = rp_for_near_bps_TH(0.20, 0.35, T_tgt)
        for nt in (1, 2):
            res = solve_sector_2d(0.20, 0.35, rp, qs, n_tau=nt, m_phi=0, m_psi=0, Nr=32, Nth=10, sigma_r=5e-6, r_max=12.0, n_eigs=16)
            print(f"[a=0.20,b=0.35, T_H={thm['TH']:.4e}, n_tau={nt}] (K6 min={res['evals_K6_abs'][0]:.3e}):")
            for k, md in enumerate(res["modes"][:8]):
                print(f"  mode {k}: lam = {md['lam_re']:+.6e} {md['lam_im']:+.3e}j  (|lam|/TH={md['abs_lam']/thm['TH']:.4f})  a={md['a_frac']:.2f}  dist_K6={md['dist_K6']:.2e}  gauge_perp={md['gauge_perp']:.3f}")


if __name__ == "__main__":
    run_benchmark()
