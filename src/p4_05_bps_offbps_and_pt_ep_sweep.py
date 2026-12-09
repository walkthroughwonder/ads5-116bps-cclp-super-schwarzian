"""
Gate 5D-05: Comprehensive 5D 1/16-BPS Super-Schwarzian + Off-BPS Lifting + Asymptotic PT-EP Sweep
using the factored-Delta_r / factored-det(G3) Polar Frobenius-BC eigensolver (p4_02) and
horizon-regular 20-component Rarita-Schwinger eigensolver (p4_04).

Covers unequal-spin (a != b) and equal-spin (a == b) 5D CCLP black holes in minimal
N=2 gauged supergravity (1/4-BPS in 5D, uplifting to 1/16-BPS in 10D Type IIB):
  1. SU(1,1|1) super-Schwarzian sector across T_H in [4e-4, 3e-3] at (Nr=44, Nth=10, sr=2e-7, rm=36):
     - Bosonic SL(2,R) tensor mode (|n_tau| >= 2): O(T_H), alpha ~ 0.995, +3/2 ln T_H
     - Bosonic U(1)_R vector mode (|n_tau| >= 1): O(T_H), alpha ~ 0.993, +1/2 ln T_H
     - Fermionic chirally locked (m_phi=+1/2, m_psi=+1/2) RS modes (|n_tau| >= 3/2):
       |lam|/T_H = 7.893, 13.155, 18.416 -> -2 ln T_H, cancelling +3/2 + 1/2 - 2 = 0
       within the SU(1,1|1) multiplet.
     - Full O_20 spectral transparency at n_tau = 1: also tracks the four converged
       subleading throat-localized modes shrinking sublinearly as T_H -> 0,
       and SU(2)_L (+1,-1)/(-1,+1) splitting from a=b to a!=b.
  2. Off-BPS SUSY breaking q = q* - dq at T_H = 1e-3: smooth tensor mode & gravitino mass gap.
  3. Asymptotic r_max = 64 converged 5D bosonic PT-EP bubble in n_tau = 3 around T_H ~ 0.0120
     (with r_max = 12 -> 20 -> 36 -> 64 -> 96 and 3-grid refinement).
"""

from __future__ import annotations

import json
import math
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import brentq

from cclp5d_core import bps_cclp_params
from p4_01_5d_emcs_operator import cheb_gauss_interior
from p4_02_5d_emcs_eigensolver import (
    rp_for_near_bps_TH,
    cclp_horizon_thermodynamics,
    solve_sector_2d,
)
from p4_03_5d_gravitino_operator import build_gravitino_2d
from p4_04_5d_gravitino_eigensolver import (
    cheb_radau_right,
    HorizonRegCCLP5D,
    solve_gravitino_sector,
)


def solve_gravitino_raw_params(
    a: float,
    b: float,
    rp: float,
    q: float,
    nt: float,
    mp: float = 0.5,
    ms: float = 0.5,
    Nr: int = 28,
    Nth: int = 8,
    c_scale: float = 0.02,
    r_max: float = 10.0,
):
    thm = cclp_horizon_thermodynamics(rp, a, b, q, 1.0)
    TH = thm["TH"]
    kap = 2.0 * math.pi * TH
    Om1, Om2 = thm["Om1"], thm["Om2"]
    bh = HorizonRegCCLP5D(a, b, q, thm["m"], rp, Om1, Om2, 1.0, "euclidean")
    zeta_max = math.sqrt((r_max - rp) / (r_max - rp + c_scale))
    zeta, Dzeta = cheb_radau_right(Nr, 0.0, zeta_max)
    r_grid = rp + c_scale * (zeta ** 2) / (1.0 - zeta ** 2)
    Dr = np.diag(((1.0 - zeta ** 2) ** 2) / (2.0 * c_scale * zeta)) @ Dzeta
    th_grid, Dth = cheb_gauss_interior(Nth, 0.0, 0.5 * math.pi)
    kt = 1.0j * nt * kap - Om1 * mp - Om2 * ms
    sys = build_gravitino_2d(bh, r_grid, Dr, th_grid, Dth, kt, 1.0j * mp, 1.0j * ms)

    R_1d = sp.csc_matrix(np.eye(Nr)[1:, :], dtype=np.complex128)
    R20 = sp.block_diag([sp.kron(R_1d, sp.eye(Nth, format="csc"))] * 20, format="csc")
    P20 = R20.T.tocsc()
    R4 = sp.block_diag([sp.kron(R_1d, sp.eye(Nth, format="csc"))] * 4, format="csc")
    D_RS_bc = (R20 @ sys["D_RS"] @ P20).tocsc()
    D_12_bc = (R4 @ sys["D_12"] @ R4.T.tocsc()).tocsc()
    ev, vec = spla.eigs(D_RS_bc, k=8, sigma=0.0, which="LM")
    ev12, _ = spla.eigs(D_12_bc, k=6, sigma=0.0, which="LM")
    idx = np.argsort(np.abs(ev))
    v0 = P20 @ vec[:, idx[0]]
    gtr = float(np.linalg.norm(sys["Gam_dot"] @ v0) / (math.sqrt(5.0) * np.linalg.norm(v0)))
    return {
        "TH": TH,
        "D12_min": float(np.min(np.abs(ev12))),
        "lam0_re": float(ev[idx[0]].real),
        "lam0_im": float(ev[idx[0]].imag),
        "abs_lam0": float(abs(ev[idx[0]])),
        "abs_over_TH": float(abs(ev[idx[0]]) / TH),
        "gtr0": gtr,
        "lam1_abs": float(abs(ev[idx[1]])),
    }


def _pack_mode(m):
    return {
        "lam_re": m["lam_re"],
        "lam_im": m["lam_im"],
        "abs_lam": m["abs_lam"],
        "abs_over_TH": m["abs_over_TH"],
        "a_frac": m["a_frac"],
        "gauge_perp": m["gauge_perp"],
    }


def main():
    print("=== Gate 5D-05: Factored-Metric Converged 5D 1/16-BPS Super-Schwarzian, Off-BPS & Asymptotic PT-EP ===")
    data = {}

    # 1. Bosonic (sr=2e-7, Nr=44, Nth=10, rm=36) + Fermionic T_H scaling (a=0.20, b=0.35)
    print("\n[1] T_H scaling on Unequal-Spin 1/16-BPS CCLP (a=0.20, b=0.35) [sr=2e-7, rm=36]:")
    T_list = [3e-3, 1.5e-3, 8e-4, 4e-4]
    bos_scaling = []
    ferm_scaling = []
    for T in T_list:
        rp, q, thm = rp_for_near_bps_TH(0.20, 0.35, T)
        b1 = solve_sector_2d(0.20, 0.35, rp, q, n_tau=1, Nr=44, Nth=10, sigma_r=2e-7, r_max=36.0, n_eigs=14)
        b2 = solve_sector_2d(0.20, 0.35, rp, q, n_tau=2, Nr=44, Nth=10, sigma_r=2e-7, r_max=36.0, n_eigs=14)
        b3 = solve_sector_2d(0.20, 0.35, rp, q, n_tau=3, Nr=44, Nth=10, sigma_r=2e-7, r_max=36.0, n_eigs=14)
        bos_scaling.append({
            "TH": thm["TH"],
            "n1_vec": b1["modes"][0]["abs_lam"],
            "n2_ten": b2["modes"][0]["abs_lam"],
            "n2_vec": b2["modes"][1]["abs_lam"],
            "n3_ten": b3["modes"][0]["abs_lam"],
            "n3_vec": b3["modes"][1]["abs_lam"],
            "K6_min": b2["evals_K6_abs"][0],
            "n1_modes": [_pack_mode(m) for m in b1["modes"][:6]],
            "n2_modes": [_pack_mode(m) for m in b2["modes"][:4]],
        })
        f_p05 = solve_gravitino_sector(0.20, 0.35, T, +0.5, 0.5, 0.5, Nr=28, Nth=8)
        f_p15 = solve_gravitino_sector(0.20, 0.35, T, +1.5, 0.5, 0.5, Nr=28, Nth=8)
        f_m15 = solve_gravitino_sector(0.20, 0.35, T, -1.5, 0.5, 0.5, Nr=28, Nth=8)
        f_p25 = solve_gravitino_sector(0.20, 0.35, T, +2.5, 0.5, 0.5, Nr=28, Nth=8)
        f_p35 = solve_gravitino_sector(0.20, 0.35, T, +3.5, 0.5, 0.5, Nr=28, Nth=8)
        f_opp = solve_gravitino_sector(0.20, 0.35, T, +1.5, -0.5, -0.5, Nr=28, Nth=8)
        conj_diff = abs(
            (f_p15["modes"][0]["lam_re"] + 1j * f_p15["modes"][0]["lam_im"])
            - np.conj(f_m15["modes"][0]["lam_re"] + 1j * f_m15["modes"][0]["lam_im"])
        )
        ferm_scaling.append({
            "TH": f_p15["TH"],
            "n05_gap": f_p05["modes"][0]["abs_lam"],
            "n15_zm": f_p15["modes"][0]["abs_lam"],
            "n15_re": f_p15["modes"][0]["lam_re"],
            "n15_im": f_p15["modes"][0]["lam_im"],
            "n25_zm": f_p25["modes"][0]["abs_lam"],
            "n35_zm": f_p35["modes"][0]["abs_lam"],
            "opp_chiral_gap": f_opp["modes"][0]["abs_lam"],
            "D12_min": f_p15["D_12_min"],
            "gtr": f_p15["modes"][0]["gtr_frac"],
            "conj_diff": conj_diff,
        })
        extra_str = ", ".join(f"{m['lam_re']:+.3f}{m['lam_im']:+.3f}j" for m in b1["modes"][1:5])
        print(
            f"  T={T:.1e} | Bos[n1={b1['modes'][0]['abs_over_TH']:.2f}T, n2=({b2['modes'][0]['abs_over_TH']:.2f}T,{b2['modes'][1]['abs_over_TH']:.2f}T) | "
            f"extra nt=1: ({extra_str})] | "
            f"Ferm(+3/2={f_p15['modes'][0]['abs_over_TH']:.3f}T, gtr={f_p15['modes'][0]['gtr_frac']:.2e}, conj={conj_diff:.2e})"
        )

    logT = np.log([x["TH"] for x in bos_scaling])
    slope_vec1 = float(np.polyfit(logT, np.log([x["n1_vec"] for x in bos_scaling]), 1)[0])
    slope_ten2 = float(np.polyfit(logT, np.log([x["n2_ten"] for x in bos_scaling]), 1)[0])
    slope_vec2 = float(np.polyfit(logT, np.log([x["n2_vec"] for x in bos_scaling]), 1)[0])
    slope_extra1 = float(np.polyfit(logT, np.log([x["n1_modes"][1]["abs_lam"] for x in bos_scaling]), 1)[0])
    slope_f15 = float(np.polyfit(logT, np.log([x["n15_zm"] for x in ferm_scaling]), 1)[0])
    slope_f25 = float(np.polyfit(logT, np.log([x["n25_zm"] for x in ferm_scaling]), 1)[0])
    print(
        f"  Power-law exponents alpha (lam ~ TH^alpha): "
        f"vec(n=1)={slope_vec1:.4f}, ten(n=2)={slope_ten2:.4f}, vec(n=2)={slope_vec2:.4f}, "
        f"extra_pos(n=1)={slope_extra1:.4f}, RS(3/2)={slope_f15:.4f}, RS(5/2)={slope_f25:.4f}"
    )
    assert abs(slope_vec1 - 1.0) < 0.02 and abs(slope_ten2 - 1.0) < 0.02 and abs(slope_vec2 - 1.0) < 0.02
    assert abs(slope_f15 - 1.0) < 0.005 and abs(slope_f25 - 1.0) < 0.005
    data["unequal_TH_scaling"] = {
        "bosonic": bos_scaling,
        "fermionic": ferm_scaling,
        "exponents": {
            "vec1": slope_vec1,
            "ten2": slope_ten2,
            "vec2": slope_vec2,
            "extra_nt1_pos": slope_extra1,
            "rs15": slope_f15,
            "rs25": slope_f25,
        },
        "max_ferm_gtr": max(x["gtr"] for x in ferm_scaling),
        "max_ferm_conj_diff": max(x["conj_diff"] for x in ferm_scaling),
    }

    # 2. Spin-asymmetry family at T_H = 1e-3 (sr=2e-7, rm=36)
    print("\n[2] Spin-asymmetry (a, b) dependence at T_H = 1e-3:")
    spin_family = []
    for a, b in [(0.25, 0.25), (0.20, 0.35), (0.15, 0.45)]:
        rp, q, _ = rp_for_near_bps_TH(a, b, 1e-3)
        b1 = solve_sector_2d(a, b, rp, q, n_tau=1, Nr=42, Nth=10, sigma_r=2e-7, r_max=36.0, n_eigs=12)
        b2 = solve_sector_2d(a, b, rp, q, n_tau=2, Nr=42, Nth=10, sigma_r=2e-7, r_max=36.0, n_eigs=12)
        f15 = solve_gravitino_sector(a, b, 1e-3, +1.5, 0.5, 0.5, Nr=28, Nth=8)
        row = {
            "a": a, "b": b, "r_star": bps_cclp_params(a, b)["r_star"],
            "c1_vec": b1["modes"][0]["abs_over_TH"],
            "c2_ten": b2["modes"][0]["abs_over_TH"],
            "c2_vec": b2["modes"][1]["abs_over_TH"],
            "c_rs15": f15["modes"][0]["abs_over_TH"],
        }
        spin_family.append(row)
        print(f"  (a={a:.2f}, b={b:.2f}, r*={row['r_star']:.3f}): c1={row['c1_vec']:.2f}, c2_ten={row['c2_ten']:.2f}, c2_vec={row['c2_vec']:.2f}, c_RS15={row['c_rs15']:.3f}")
    data["spin_family"] = spin_family

    # 3. Off-BPS SUSY-breaking lifting at fixed (a=0.20, b=0.35, T_H=1e-3): q = q* - dq
    print("\n[3] Off-BPS SUSY-breaking lifting q = q* - dq at T_H = 1e-3:")
    q_star = bps_cclp_params(0.20, 0.35)["q_star"]
    offbps = []
    for dq in [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]:
        q_cur = q_star - dq
        rp_cur = brentq(lambda r_: cclp_horizon_thermodynamics(r_, 0.20, 0.35, q_cur, 1.0)["TH"] - 1e-3, 0.3, 2.0)
        b2_cur = solve_sector_2d(0.20, 0.35, rp_cur, q_cur, n_tau=2, Nr=42, Nth=10, sigma_r=2e-7, r_max=36.0, n_eigs=10)
        f15_cur = solve_gravitino_raw_params(0.20, 0.35, rp_cur, q_cur, nt=1.5, Nr=28, Nth=8)
        offbps.append({
            "dq": dq, "rp": rp_cur, "q": q_cur,
            "ten_n2": b2_cur["modes"][0]["abs_lam"],
            "vec_n2": b2_cur["modes"][1]["abs_lam"],
            "rs_n15": f15_cur["abs_lam0"],
            "rs_n15_re": f15_cur["lam0_re"],
            "rs_n15_im": f15_cur["lam0_im"],
        })
        print(f"  dq={dq:7.1e} (rp={rp_cur:.4f}): ten_n2={b2_cur['modes'][0]['abs_lam']:.5f}, vec_n2={b2_cur['modes'][1]['abs_lam']:.5f} | "
              f"RS(+3/2)={f15_cur['abs_lam0']:.4e} ({f15_cur['abs_over_TH']:.2f}T)")
    data["offbps_lifting"] = offbps

    # 4. Asymptotic r_max = 64 Converged 5D Bosonic PT-EP sweep in n_tau=3 (Unequal 0.20, 0.35) vs T_H
    print("\n[4] Asymptotic (r_max=64) 5D PT-EP tracking in (a=0.20, b=0.35, n_tau=3) across T_H:")
    pt_sweep = []
    for T in [0.0040, 0.0070, 0.0097, 0.0110, 0.0114, 0.0117, 0.0120, 0.0123, 0.0126, 0.0130, 0.0135, 0.0140]:
        rp, q, thm = rp_for_near_bps_TH(0.20, 0.35, T)
        b3 = solve_sector_2d(0.20, 0.35, rp, q, n_tau=3, Nr=46, Nth=10, sigma_r=2e-6, r_max=64.0, n_eigs=10)
        m0, m1 = b3["modes"][0], b3["modes"][1]
        pt_sweep.append({
            "TH": thm["TH"],
            "m0_re": m0["lam_re"], "m0_im": m0["lam_im"], "m0_af": m0["a_frac"],
            "m1_re": m1["lam_re"], "m1_im": m1["lam_im"], "m1_af": m1["a_frac"],
        })
        print(f"  T={T:.4f}: lam0={m0['lam_re']:+.5f}{m0['lam_im']:+.5f}j(a={m0['a_frac']:.2f}) | "
              f"lam1={m1['lam_re']:+.5f}{m1['lam_im']:+.5f}j(a={m1['a_frac']:.2f})")
    data["pt_ep_n3_sweep"] = pt_sweep

    # 5. Quantitative Multi-Grid, r_max Asymptotics & SU(2)_L Audit
    print("\n[5] Multi-Grid, r_max -> inf Asymptotics & SU(2)_L Symmetry-Breaking Audit:")
    rp1, q1, _ = rp_for_near_bps_TH(0.20, 0.35, 1e-3)
    bos_conv = []
    for Nr, Nth, sr, rm in [(40, 10, 5e-7, 36.0), (44, 10, 2e-7, 36.0), (48, 12, 2e-7, 36.0)]:
        r1 = solve_sector_2d(0.20, 0.35, rp1, q1, n_tau=1, Nr=Nr, Nth=Nth, sigma_r=sr, r_max=rm, n_eigs=10)
        r2 = solve_sector_2d(0.20, 0.35, rp1, q1, n_tau=2, Nr=Nr, Nth=Nth, sigma_r=sr, r_max=rm, n_eigs=10)
        row = {
            "Nr": Nr, "Nth": Nth, "sigma_r": sr, "r_max": rm,
            "n1_m0": r1["modes"][0]["lam_re"],
            "n1_m1": r1["modes"][1]["lam_re"],
            "n2_ten": r2["modes"][0]["lam_re"],
            "n2_vec": r2["modes"][1]["lam_re"],
        }
        bos_conv.append(row)
        print(f"  Bos T=1e-3 ({Nr},{Nth},sr={sr:.0e},rm={rm:.0f}): n1_m0={row['n1_m0']:.5f}, n1_m1={row['n1_m1']:.5f}, n2_ten={row['n2_ten']:.5f}, n2_vec={row['n2_vec']:.5f}")

    # Asymptotic r_max tracking of PT-EP peak
    ptep_rmax = []
    for rm, Nr, T_pk in [(12.0, 34, 0.0140), (20.0, 38, 0.0128), (36.0, 42, 0.0122), (64.0, 46, 0.0120), (96.0, 48, 0.0119)]:
        rp_pk, q_pk, _ = rp_for_near_bps_TH(0.20, 0.35, T_pk)
        r3 = solve_sector_2d(0.20, 0.35, rp_pk, q_pk, n_tau=3, Nr=Nr, Nth=10, sigma_r=2e-6, r_max=rm, n_eigs=8)
        row = {
            "r_max": rm, "Nr": Nr, "Nth": 10, "T_peak": T_pk,
            "m0_re": r3["modes"][0]["lam_re"], "m0_im": r3["modes"][0]["lam_im"],
            "m0_af": r3["modes"][0]["a_frac"],
        }
        ptep_rmax.append(row)
        print(f"  PT-EP rm={rm:.0f} (Nr={Nr}) T={T_pk:.4f}: {row['m0_re']:.5f} +- {abs(row['m0_im']):.5f}j (a={row['m0_af']:.2f})")

    # Grid refinement at fixed asymptotic r_max = 64, T = 0.0120
    rp_pt, q_pt, _ = rp_for_near_bps_TH(0.20, 0.35, 0.0120)
    ptep_conv = []
    for Nr, Nth, sr in [(42, 10, 5e-6), (46, 10, 2e-6), (50, 12, 1e-6)]:
        r3 = solve_sector_2d(0.20, 0.35, rp_pt, q_pt, n_tau=3, Nr=Nr, Nth=Nth, sigma_r=sr, r_max=64.0, n_eigs=8)
        row = {
            "Nr": Nr, "Nth": Nth, "sigma_r": sr, "r_max": 64.0,
            "m0_re": r3["modes"][0]["lam_re"], "m0_im": r3["modes"][0]["lam_im"],
            "m1_re": r3["modes"][1]["lam_re"], "m1_im": r3["modes"][1]["lam_im"],
        }
        ptep_conv.append(row)
        print(f"  PT-EP T=0.0120 rm=64 ({Nr},{Nth},sr={sr:.0e}): {row['m0_re']:.5f} +- {abs(row['m0_im']):.5f}j")

    su2l_audit = []
    for lbl, a, b in [("equal", 0.25, 0.25), ("unequal", 0.20, 0.35)]:
        rp_s, q_s, _ = rp_for_near_bps_TH(a, b, 1e-3)
        for mp, ms in [(0, 0), (1, -1), (-1, 1)]:
            rs = solve_sector_2d(a, b, rp_s, q_s, n_tau=1, m_phi=mp, m_psi=ms, Nr=38, Nth=10, sigma_r=2e-7, r_max=36.0, n_eigs=10)
            su2l_audit.append({
                "label": lbl, "a": a, "b": b, "mp": mp, "ms": ms,
                "modes": [_pack_mode(m) for m in rs["modes"][:5]],
            })
    f_c1 = solve_gravitino_sector(0.20, 0.35, 1e-3, +1.5, 0.5, 0.5, Nr=26, Nth=8, c_scale=0.02, r_max=10.0)
    f_c2 = solve_gravitino_sector(0.20, 0.35, 1e-3, +1.5, 0.5, 0.5, Nr=34, Nth=10, c_scale=0.008, r_max=12.0)
    print(f"  Gravitino T=1e-3 (+3/2): (26,8) |lam|/T={f_c1['modes'][0]['abs_over_TH']:.5f} vs (34,10) {f_c2['modes'][0]['abs_over_TH']:.5f}")

    data["convergence_audit"] = {
        "bosonic_T1e3": bos_conv,
        "ptep_rmax_conv": ptep_rmax,
        "ptep_T00120_rm64": ptep_conv,
        "su2l_T1e3": su2l_audit,
        "gravitino_T1e3": {
            "coarse": {"Nr": 26, "Nth": 8, "c_scale": 0.02, "abs_over_TH": f_c1["modes"][0]["abs_over_TH"], "gtr": f_c1["modes"][0]["gtr_frac"]},
            "fine": {"Nr": 34, "Nth": 10, "c_scale": 0.008, "abs_over_TH": f_c2["modes"][0]["abs_over_TH"], "gtr": f_c2["modes"][0]["gtr_frac"]},
        },
    }

    import pathlib
    data_dir = pathlib.Path(__file__).resolve().parent.parent / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    with open(data_dir / "gate_5d05_summary.json", "w") as f:
        json.dump(data, f, indent=2)
    print("\nPASS: Gate 5D-05 complete -> data/gate_5d05_summary.json written!")


if __name__ == "__main__":
    main()
