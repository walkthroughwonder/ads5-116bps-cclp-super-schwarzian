"""
Master 12-Gate Verification Runner for Paper IV (v2.0)
(5D Rotating 1/16-BPS AdS5 CCLP Black Holes: DeWitt R_xi Gauge Invariance,
n_tau=3 PT-EP Falsification, Complexified SUSY Pairing, Zero-Parameter BHIT/NHEG
Analytic Slopes, and Zero-Shared-Code 1D ODE Benchmarks).

Modes:
  python3 src/verify_all_paper4.py [--verify-fast]
      Runs Gates 5D-00, 5D-01, 5D-03, 5D-07, 5D-08 (--fast), 5D-09 (--fast),
      5D-10, and 5D-11 (--fast) live in read-only --no-write mode on tracked JSONs,
      executes live 2D bosonic & gravitino checks, and cross-verifies all archived
      Gate 5D-05..5D-11 JSON datasets.
  python3 src/verify_all_paper4.py --full
      Runs Gates 5D-00..5D-11 end-to-end (regenerating data/*.json and
      figures/fig_p4_5d_116bps_discovery.png) followed by all assertions.
"""

import argparse
import json
import pathlib
import subprocess
import sys

SRC_DIR = pathlib.Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
DATA_DIR = ROOT_DIR / "data"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from p4_02_5d_emcs_eigensolver import rp_for_near_bps_TH, solve_sector_2d
from p4_04_5d_gravitino_eigensolver import solve_gravitino_sector


def run_step(cmd):
    print(f"\n>>> Running: {' '.join(cmd)}")
    res = subprocess.run(cmd, check=True)
    assert res.returncode == 0


def run_live_eigensolver_gates():
    print("\n>>> Running LIVE Factored-Delta_r Bosonic & Gravitino Convergence Gates")
    rp1, q1, _ = rp_for_near_bps_TH(0.20, 0.35, 1e-3)

    b1_c = solve_sector_2d(0.20, 0.35, rp1, q1, n_tau=1, Nr=40, Nth=10, sigma_r=5e-7, r_max=36.0, n_eigs=10)
    b1_f = solve_sector_2d(0.20, 0.35, rp1, q1, n_tau=1, Nr=44, Nth=10, sigma_r=2e-7, r_max=36.0, n_eigs=10)
    rel_n1 = abs(b1_c["modes"][0]["lam_re"] - b1_f["modes"][0]["lam_re"]) / abs(b1_f["modes"][0]["lam_re"])
    b2_c = solve_sector_2d(0.20, 0.35, rp1, q1, n_tau=2, Nr=40, Nth=10, sigma_r=5e-7, r_max=36.0, n_eigs=10)
    b2_f = solve_sector_2d(0.20, 0.35, rp1, q1, n_tau=2, Nr=44, Nth=10, sigma_r=2e-7, r_max=36.0, n_eigs=10)
    rel_n2 = abs(b2_c["modes"][0]["lam_re"] - b2_f["modes"][0]["lam_re"]) / abs(b2_f["modes"][0]["lam_re"])
    print(
        f"  [Live O_20 T=1e-3 rm=36] nt=1 m0={b1_f['modes'][0]['lam_re']:.5f} (rel={rel_n1:.2e}), "
        f"nt=2 ten={b2_f['modes'][0]['lam_re']:.5f} (rel={rel_n2:.2e})"
    )
    assert rel_n1 < 0.01 and rel_n2 < 0.01
    assert any(m["lam_re"] < -0.5 for m in b1_f["modes"][:6])

    fp = solve_gravitino_sector(0.20, 0.35, 1e-3, +1.5, 0.5, 0.5, Nr=28, Nth=8)
    fm = solve_gravitino_sector(0.20, 0.35, 1e-3, -1.5, 0.5, 0.5, Nr=28, Nth=8)
    fo = solve_gravitino_sector(0.20, 0.35, 1e-3, +1.5, -0.5, -0.5, Nr=28, Nth=8)
    conj_diff = abs(
        (fp["modes"][0]["lam_re"] + 1j * fp["modes"][0]["lam_im"])
        - (fm["modes"][0]["lam_re"] - 1j * fm["modes"][0]["lam_im"])
    )
    assert 7.88 < fp["modes"][0]["abs_over_TH"] < 7.91
    assert fp["modes"][0]["gtr_frac"] < 2e-5
    assert conj_diff < 1e-11
    assert fo["modes"][0]["abs_lam"] > 0.5
    print(
        f"  [Live D_RS T=1e-3] |lam(+3/2)|/T={fp['modes'][0]['abs_over_TH']:.4f}, "
        f"gtr={fp['modes'][0]['gtr_frac']:.2e}, conj={conj_diff:.2e}, opp_gap={fo['modes'][0]['abs_lam']:.3f}"
    )


def verify_archived_datasets():
    with open(DATA_DIR / "gate_5d05_summary.json") as f:
        d5 = json.load(f)
    exp = d5["unequal_TH_scaling"]["exponents"]
    assert abs(exp["vec1"] - 1.0) < 0.02
    assert abs(exp["ten2"] - 1.0) < 0.02
    assert abs(exp["vec2"] - 1.0) < 0.02
    assert abs(exp["rs15"] - 1.0) < 0.005
    assert abs(exp["rs25"] - 1.0) < 0.005

    with open(DATA_DIR / "gate_5d07_summary.json") as f:
        d7 = json.load(f)
    assert d7["complex_susy_T1e3"]["KS_sv_min"] < 1e-13
    assert d7["complex_susy_T1e3"]["einstein_err"] < 1e-13
    assert abs(d7["covariant_su2l"]["0_0"]["a_frac_cov"] - d7["covariant_su2l"]["1_-1"]["a_frac_cov"]) < 1e-4

    with open(DATA_DIR / "gate_5d08_dewitt_rxi_audit.json") as f:
        d8 = json.load(f)
    assert d8["algebraic_oracles"]["euclidean"]["sym_L_cov"] < 1e-13
    assert d8["algebraic_oracles"]["euclidean"]["adjoint_B_cov_G_lift"] < 1e-13
    assert d8["rxi_invariance_T1e3"]["m1_rel_spread"] < 5e-3
    assert d8["rxi_invariance_T1e3"]["m4_rel_spread"] < 5e-3
    assert d8["rxi_invariance_T1e3"]["m23_abs_rel_spread"] < 5e-3
    assert d8["rxi_invariance_T1e3"]["max_tr_frac_extra"] < 0.01
    assert d8["ptep_falsification_T00120_rm64"]["covariant_ten3_rel_spread"] < 5e-4
    assert d8["ptep_falsification_T00120_rm64"]["covariant_ten3_rel_spread_40x10"] < 2e-4
    # Verify ALL covariant n_tau=3 modes across T_H in [0.006, 0.022] are strictly real!
    for row in d8["covariant_T_scan_rm64"]:
        assert all(abs(m["lam_im"]) < 1e-4 for m in row["modes"])
    # Verify decoupled bubble breaks at xi_g=0.4 and exists at xi_g=1.0 (T_H=0.0120)!
    dec_sw = d8["ptep_falsification_T00120_rm64"]["decoupled_xi_sweep"]
    assert abs(dec_sw[0]["m0"]["lam_im"]) < 1e-5 and abs(dec_sw[1]["m0"]["lam_im"]) > 0.005

    with open(DATA_DIR / "gate_5d09_complex_susy_pairing.json") as f:
        d9 = json.load(f)
    assert d9["linearized_susy_map_S_eps"]["direct_G_lift_res"] < 1e-5
    assert d9["linearized_susy_map_S_eps"]["onshell_L_phys_res"] < 2e-3
    s4 = d9["complex_susy_gravitino_spectrum"]["T_4.0e-04"]
    assert 5.24 < s4["n=+3/2 (+,+)"]["abs_over_TH"] < 5.29
    assert 10.50 < s4["n=-3/2 (+,+)"]["abs_over_TH"] < 10.55
    assert 10.50 < s4["n=+5/2 (+,+)"]["abs_over_TH"] < 10.55
    assert s4["n=+3/2 (+,+)"]["gtr"] < 5e-5 and s4["n=+5/2 (+,+)"]["gtr"] < 5e-5

    with open(DATA_DIR / "gate_5d10_nheg_bhit_analytic.json") as f:
        d10 = json.load(f)
    assert d10["first_law_max_err"] < 1e-14
    for sp_data in d10["spins"].values():
        assert sp_data["rel_err_ten2"] < 0.01
        assert sp_data["rel_err_rs15"] < 0.015
        assert sp_data["chi3_sym_asym"] < 1e-10
        a_s, b_s = sp_data["a"], sp_data["b"]
        r_ex = 1.0 + ((1.0 - a_s * a_s) ** 2 + (1.0 - b_s * b_s) ** 2) / (3.0 * (a_s + b_s) ** 2 * (a_s + b_s + 2.0) ** 2)
        r_num = sp_data["chi_QQ_fixedJ"] / sp_data["Chi3_eigs_dr1e5"][0]
        assert abs(r_num - r_ex) / r_ex < 1e-4

    with open(DATA_DIR / "gate_5d11_1d_benchmarks.json") as f:
        d11 = json.load(f)
    assert d11["rn5d_1d_intertwining"] < 1e-9
    assert d11["rn5d_1d_vs_2d_T1e3_n2"]["vec_rel"] < 1e-7
    assert d11["eqspin_1d_oracles"]["einstein_err"] < 1e-13
    assert d11["eqspin_1d_vs_2d_T1e3_n3"]["ten_rel"] < 1e-5
    # Direct p4_10 vs p4_11 cross-assertions (eliminates any analytic/numerical factor-of-2 mismatch!)
    rn_low = min(d11["rn5d_lowT_asymptotics"], key=lambda r: r["TH"])
    rn_an = d10["static_rn_ads5_r08"]
    assert abs(rn_low["ten2_over_TH"] - rn_an["pred_ten2"]) / rn_an["pred_ten2"] < 5e-3
    assert abs(rn_low["vec1_over_TH"] - rn_an["pred_vec1_exact"]) / rn_an["pred_vec1_exact"] < 5e-3
    assert abs(rn_low["vec2_over_TH"] - rn_an["pred_vec2_exact"]) / rn_an["pred_vec2_exact"] < 1e-2
    eq_3e4 = min(d11["eqspin_lowT_scaling"], key=lambda r: abs(r["TH"] - 3e-4))
    eq_an = d10["spins"]["0.25_0.25"]["pred_c2_ten"]
    assert abs(eq_3e4["ten2_over_TH"] - eq_an) / eq_an < 1e-3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-fast", action="store_true", help="Run fast 12-gate oracle + live checks")
    parser.add_argument("--full", action="store_true", help="Re-run all sweeps, deep audits, and figure")
    args = parser.parse_args()

    py = sys.executable
    no_write = [] if args.full else ["--no-write"]
    run_step([py, str(SRC_DIR / "p4_00_cclp5d_geom_and_bps_audit.py"), *no_write])
    run_step([py, str(SRC_DIR / "p4_01_5d_emcs_operator.py"), *no_write])
    run_step([py, str(SRC_DIR / "p4_03_5d_gravitino_operator.py"), *no_write])

    if args.full:
        run_step([py, str(SRC_DIR / "p4_02_5d_emcs_eigensolver.py")])
        run_step([py, str(SRC_DIR / "p4_04_5d_gravitino_eigensolver.py")])
        run_step([py, str(SRC_DIR / "p4_05_bps_offbps_and_pt_ep_sweep.py")])
        run_step([py, str(SRC_DIR / "p4_07_complex_susy_and_gauge_audit.py")])
        run_step([py, str(SRC_DIR / "p4_08_dewitt_rxi_and_ptep_falsification.py")])
        run_step([py, str(SRC_DIR / "p4_09_complex_susy_pairing.py")])
        run_step([py, str(SRC_DIR / "p4_10_nheg_bhit_analytic_slopes.py")])
        run_step([py, str(SRC_DIR / "p4_11_independent_1d_benchmarks.py")])
        run_step([py, str(SRC_DIR / "p4_06_render_figure_and_zoom.py")])
    else:
        run_step([py, str(SRC_DIR / "p4_07_complex_susy_and_gauge_audit.py"), "--no-write"])
        run_step([py, str(SRC_DIR / "p4_08_dewitt_rxi_and_ptep_falsification.py"), "--fast", "--no-write"])
        run_step([py, str(SRC_DIR / "p4_09_complex_susy_pairing.py"), "--fast", "--no-write"])
        run_step([py, str(SRC_DIR / "p4_10_nheg_bhit_analytic_slopes.py"), "--no-write"])
        run_step([py, str(SRC_DIR / "p4_11_independent_1d_benchmarks.py"), "--fast", "--no-write"])
        run_live_eigensolver_gates()

    verify_archived_datasets()
    print("\nALL 12 PAPER IV (v2.0) GATES (5D-00..5D-11) & ARCHIVED DATASETS VERIFIED CLEANLY!")


if __name__ == "__main__":
    main()
