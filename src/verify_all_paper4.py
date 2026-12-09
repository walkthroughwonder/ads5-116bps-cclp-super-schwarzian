"""
Master verification runner for Paper IV (5D Rotating 1/16-BPS AdS5 CCLP Black Holes).

Modes:
  python3 src/verify_all_paper4.py [--verify-fast]
      Runs Gates 5D-00, 5D-01, 5D-03, 5D-07 live (read-only on tracked JSONs via --no-write),
      executes live 2D bosonic (factored-Delta_r Polar-BC), gravitino (D_RS), and asymptotic
      r_max=64 n_tau=3 PT-EP bubble checks, and cross-verifies archived Gate 5D-05 / 5D-06 / 5D-07 JSONs.
  python3 src/verify_all_paper4.py --full
      Runs Gates 5D-00..5D-07 end-to-end (regenerating data/*.json and figures/fig_p4_5d_116bps_discovery.png)
      followed by all assertions.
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
    print("\n>>> Running LIVE Factored-Delta_r Bosonic, Gravitino & Asymptotic PT-EP Gates")
    rp1, q1, _ = rp_for_near_bps_TH(0.20, 0.35, 1e-3)

    # 1. Bosonic sigma_r + grid convergence at T_H = 1e-3, n_tau = 1, 2 (rm = 36)
    b1_c = solve_sector_2d(0.20, 0.35, rp1, q1, n_tau=1, Nr=40, Nth=10, sigma_r=5e-7, r_max=36.0, n_eigs=10)
    b1_f = solve_sector_2d(0.20, 0.35, rp1, q1, n_tau=1, Nr=44, Nth=10, sigma_r=2e-7, r_max=36.0, n_eigs=10)
    rel_n1 = abs(b1_c["modes"][0]["lam_re"] - b1_f["modes"][0]["lam_re"]) / abs(b1_f["modes"][0]["lam_re"])
    b2_c = solve_sector_2d(0.20, 0.35, rp1, q1, n_tau=2, Nr=40, Nth=10, sigma_r=5e-7, r_max=36.0, n_eigs=10)
    b2_f = solve_sector_2d(0.20, 0.35, rp1, q1, n_tau=2, Nr=44, Nth=10, sigma_r=2e-7, r_max=36.0, n_eigs=10)
    rel_n2 = abs(b2_c["modes"][0]["lam_re"] - b2_f["modes"][0]["lam_re"]) / abs(b2_f["modes"][0]["lam_re"])
    print(f"  [Live O_20 T=1e-3 rm=36] nt=1 m0={b1_f['modes'][0]['lam_re']:.5f} (sr=5e-7->2e-7 rel={rel_n1:.2e}), "
          f"nt=2 ten={b2_f['modes'][0]['lam_re']:.5f} (rel={rel_n2:.2e})")
    assert rel_n1 < 0.01 and rel_n2 < 0.01
    assert any(m["lam_re"] < -0.5 for m in b1_f["modes"][:6])

    # 2. Live asymptotic n_tau=3 PT-EP check at r_max = 64: real at 0.0097 & 0.0140, complex bubble at 0.0120
    rp_old, q_old, _ = rp_for_near_bps_TH(0.20, 0.35, 0.0097)
    r_old = solve_sector_2d(0.20, 0.35, rp_old, q_old, n_tau=3, Nr=46, Nth=10, sigma_r=2e-6, r_max=64.0, n_eigs=8)
    gap_0097 = abs(r_old["modes"][1]["lam_re"] - r_old["modes"][0]["lam_re"])
    assert abs(r_old["modes"][0]["lam_im"]) < 1e-6 and gap_0097 > 0.03

    rp_hi, q_hi, _ = rp_for_near_bps_TH(0.20, 0.35, 0.0140)
    r_hi = solve_sector_2d(0.20, 0.35, rp_hi, q_hi, n_tau=3, Nr=46, Nth=10, sigma_r=2e-6, r_max=64.0, n_eigs=8)
    gap_0140 = abs(r_hi["modes"][1]["lam_re"] - r_hi["modes"][0]["lam_re"])
    assert abs(r_hi["modes"][0]["lam_im"]) < 1e-6 and gap_0140 > 0.03

    rp_true, q_true, _ = rp_for_near_bps_TH(0.20, 0.35, 0.0120)
    r_true = solve_sector_2d(0.20, 0.35, rp_true, q_true, n_tau=3, Nr=46, Nth=10, sigma_r=2e-6, r_max=64.0, n_eigs=8)
    m0, m1 = r_true["modes"][0], r_true["modes"][1]
    assert abs(m0["lam_im"]) > 0.004 and abs(m0["lam_re"] - m1["lam_re"]) < 1e-4 and abs(m0["lam_im"] + m1["lam_im"]) < 1e-4
    print(f"  [Live Asymp PT-EP nt=3 rm=64] T=0.0097 real gap={gap_0097:.4f} | T=0.0120 bubble={m0['lam_re']:.5f} +- {abs(m0['lam_im']):.5f}j | T=0.0140 real gap={gap_0140:.4f}")

    # 3. Live Gravitino D_RS checks at T=1e-3
    fp = solve_gravitino_sector(0.20, 0.35, 1e-3, +1.5, 0.5, 0.5, Nr=28, Nth=8)
    fm = solve_gravitino_sector(0.20, 0.35, 1e-3, -1.5, 0.5, 0.5, Nr=28, Nth=8)
    fo = solve_gravitino_sector(0.20, 0.35, 1e-3, +1.5, -0.5, -0.5, Nr=28, Nth=8)
    conj_diff = abs((fp["modes"][0]["lam_re"] + 1j * fp["modes"][0]["lam_im"]) - (fm["modes"][0]["lam_re"] - 1j * fm["modes"][0]["lam_im"]))
    assert 7.88 < fp["modes"][0]["abs_over_TH"] < 7.91
    assert fp["modes"][0]["gtr_frac"] < 2e-5
    assert conj_diff < 1e-11
    assert fo["modes"][0]["abs_lam"] > 0.5
    print(f"  [Live D_RS T=1e-3] |lam(+3/2)|/T={fp['modes'][0]['abs_over_TH']:.4f}, gtr={fp['modes'][0]['gtr_frac']:.2e}, conj={conj_diff:.2e}, opp_gap={fo['modes'][0]['abs_lam']:.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-fast", action="store_true", help="Run fast oracle + live eigensolver checks")
    parser.add_argument("--full", action="store_true", help="Re-run all sweeps, zoom, figure, and Gate 5D-07")
    args = parser.parse_args()

    py = sys.executable
    no_write = [] if args.full else ["--no-write"]
    run_step([py, str(SRC_DIR / "p4_00_cclp5d_geom_and_bps_audit.py"), *no_write])
    run_step([py, str(SRC_DIR / "p4_01_5d_emcs_operator.py"), *no_write])
    run_step([py, str(SRC_DIR / "p4_03_5d_gravitino_operator.py"), *no_write])

    if args.full:
        run_step([py, str(SRC_DIR / "p4_02_5d_emcs_eigensolver.py")])
        run_step([py, str(SRC_DIR / "p4_04_5d_gravitino_eigensolver.py")])
        zoom_path = DATA_DIR / "gate_5d06_ptep_zoom.json"
        if zoom_path.exists():
            zoom_path.unlink()
        run_step([py, str(SRC_DIR / "p4_05_bps_offbps_and_pt_ep_sweep.py")])
        run_step([py, str(SRC_DIR / "p4_06_render_figure_and_zoom.py")])
        run_step([py, str(SRC_DIR / "p4_07_complex_susy_and_gauge_audit.py")])
    else:
        run_step([py, str(SRC_DIR / "p4_07_complex_susy_and_gauge_audit.py"), "--no-write"])
        run_live_eigensolver_gates()

    with open(DATA_DIR / "gate_5d05_summary.json") as f:
        d5 = json.load(f)
    exp = d5["unequal_TH_scaling"]["exponents"]
    assert abs(exp["vec1"] - 1.0) < 0.02
    assert abs(exp["ten2"] - 1.0) < 0.02
    assert abs(exp["vec2"] - 1.0) < 0.02
    assert abs(exp["rs15"] - 1.0) < 0.005
    assert abs(exp["rs25"] - 1.0) < 0.005

    tens = [x["ten_n2"] for x in d5["offbps_lifting"]]
    assert max(abs(t - tens[0]) / tens[0] for t in tens) < 0.03

    ptep_c = d5["convergence_audit"]["ptep_T00120_rm64"]
    assert all(abs(r["m0_im"]) > 0.005 for r in ptep_c)

    with open(DATA_DIR / "gate_5d07_summary.json") as f:
        d7 = json.load(f)
    assert d7["complex_susy_T1e3"]["KS_sv_min"] < 1e-13
    assert d7["complex_susy_T1e3"]["einstein_err"] < 1e-13
    assert abs(d7["covariant_su2l"]["0_0"]["a_frac_cov"] - d7["covariant_su2l"]["1_-1"]["a_frac_cov"]) < 1e-4

    print("\nALL PAPER IV CORE ORACLES, LIVE EIGENSOLVER GATES, ASYMPTOTIC PT-EP, AND GATE 5D-07 VERIFIED CLEANLY!")


if __name__ == "__main__":
    main()
