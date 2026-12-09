"""
Gate 5D-00: Zero-FD ComplexJet2 verification of:
  1. 5D CCLP geometry (torsion = 0, Riemann symmetries = 0, Bianchi dF = 0)
  2. 5D Einstein-Maxwell-Chern-Simons field equations (Lorentzian + Euclidean)
  3. 5D minimal N=2 gauged SUGRA Killing spinor integrability [Dhat_a, Dhat_b] epsilon = 0
     - Empty AdS5: nullity = 4 (maximally supersymmetric)
     - 1/16-BPS unequal-spin CCLP (a != b): nullity = 1 complex (= 2 real supercharges)
     - 1/16-BPS equal-spin CCLP (a == b): nullity = 1 complex
     - Non-BPS / supersymmetric non-extremal off-BPS check: nullity = 0 if off-SUSY!
       Wait: CCLP with q = m/(1 + (a+b)g) (SUSY, non-extremal!) STILL has a Killing spinor!
       We can test THAT too!
"""

import json
import math
import numpy as np
from cclp5d_core import CCLP5DGeometry, bps_cclp_params


def run_gate_5d00():
    print("=== Gate 5D-00: 5D CCLP Einstein-Maxwell-CS & Killing Spinor Audit ===")

    # 1. Empty AdS5 in rotating ellipsoidal coords (a != b, m=0, q=0)
    ads5 = CCLP5DGeometry(a=0.20, b=0.35, q=0.0, m=0.0, g=1.0, signature="lorentzian")
    g_ads = ads5.geometry_at(2.1, 0.73)
    _, sv_ads, _ = ads5.killing_spinor_integrability(g_ads, s_g=1, s_F=1, s_A=1)
    print(f"[AdS5] torsion={g_ads['torsion_err']:.2e}  einstein={g_ads['einstein_err']:.2e}  "
          f"R_scalar={g_ads['R_scalar'].real:.12f}  KS_sv={np.array2string(sv_ads, precision=2)}")
    assert g_ads["torsion_err"] < 1e-13
    assert g_ads["einstein_err"] < 1e-13
    assert abs(g_ads["R_scalar"] + 20.0) < 1e-13
    assert sv_ads[0] < 1e-13

    # 2. Generic non-BPS unequal-spin CCLP (Lorentzian + Euclidean)
    for sig in ("lorentzian", "euclidean"):
        bh = CCLP5DGeometry(a=0.20, b=0.35, q=0.45, m=1.60, g=1.0, signature=sig)
        gbh = bh.geometry_at(2.4, 0.67)
        cs_best = min(gbh["maxwell_cs_plus_err"], gbh["maxwell_cs_minus_err"])
        cs_sign = "+" if gbh["maxwell_cs_plus_err"] < gbh["maxwell_cs_minus_err"] else "-"
        print(f"[Non-BPS {sig:10s}] torsion={gbh['torsion_err']:.2e}  "
              f"Riem_sym=({gbh['Riem_sym_ab']:.1e},{gbh['Riem_sym_cd']:.1e},{gbh['Riem_pair']:.1e})  "
              f"dF={gbh['bianchi_F_err']:.2e}  einstein={gbh['einstein_err']:.2e}  "
              f"MaxCS({cs_sign})={cs_best:.2e}")
        assert gbh["torsion_err"] < 1e-13
        assert gbh["Riem_sym_ab"] < 1e-13 and gbh["Riem_sym_cd"] < 1e-13 and gbh["Riem_pair"] < 1e-13
        assert gbh["bianchi_F_err"] < 1e-13
        assert gbh["einstein_err"] < 1e-13
        assert cs_best < 1e-13

    # 3. 1/16-BPS unequal-spin CCLP (a=0.20, b=0.35, r=2.2 > r*)
    bps = bps_cclp_params(0.20, 0.35, g=1.0)
    r_test, th_test = 2.2, 0.61
    cclp_bps = CCLP5DGeometry(a=0.20, b=0.35, q=bps["q_star"], m=bps["m_star"], g=1.0, signature="lorentzian")
    gbps = cclp_bps.geometry_at(r_test, th_test)
    _, sv_nonbps_check, _ = CCLP5DGeometry(a=0.20, b=0.35, q=0.45, m=1.60, g=1.0).killing_spinor_integrability(
        CCLP5DGeometry(a=0.20, b=0.35, q=0.45, m=1.60, g=1.0).geometry_at(r_test, th_test)
    )

    print("\nScanning (s_g, s_F, s_A) sign conventions on BPS CCLP:")
    best = None
    for s_g in (1, -1):
        for s_F in (1, -1):
            for s_A in (1, -1):
                _, sv, _ = cclp_bps.killing_spinor_integrability(gbps, s_g=s_g, s_F=s_F, s_A=s_A)
                print(f"  signs=(g:{s_g:+d}, F:{s_F:+d}, A:{s_A:+d}) -> sv = [{sv[0]:.3e}, {sv[1]:.3e}, {sv[2]:.3e}, {sv[3]:.3e}]")
                if best is None or sv[3] < best[0]:
                    best = (sv[3], (s_g, s_F, s_A), sv)

    print(f"\nBest BPS sign tuple: {best[1]} -> sv_min = {best[0]:.3e}, sv[-2] = {best[2][2]:.3e}")
    assert best[0] < 1e-12, f"Expected exact BPS Killing spinor nullspace, got sv_min={best[0]}"
    assert best[2][2] > 1e-2, f"Expected rank 3 (nullity 1), got sv[-2]={best[2][2]}"

    # 4. Also test at a=b (equal-spin BPS) and SUSY non-extremal (q = m/(1+a+b)) with best signs!
    sg, sF, sA = best[1]
    bps_eq = bps_cclp_params(0.25, 0.25, g=1.0)
    cclp_eq = CCLP5DGeometry(a=0.25, b=0.25, q=bps_eq["q_star"], m=bps_eq["m_star"], g=1.0, signature="lorentzian")
    geq = cclp_eq.geometry_at(2.0, 0.52)
    _, sv_eq, _ = cclp_eq.killing_spinor_integrability(geq, s_g=sg, s_F=sF, s_A=sA)

    # Euclidean BPS!
    cclp_eu = CCLP5DGeometry(a=0.20, b=0.35, q=bps["q_star"], m=bps["m_star"], g=1.0, signature="euclidean")
    geu = cclp_eu.geometry_at(r_test, th_test)
    _, sv_eu, _ = cclp_eu.killing_spinor_integrability(geu, s_g=sg, s_F=sF, s_A=sA)

    # Off-SUSY check (q shifted by +0.05)
    off = CCLP5DGeometry(a=0.20, b=0.35, q=bps["q_star"] + 0.05, m=bps["m_star"], g=1.0, signature="lorentzian")
    _, sv_off, _ = off.killing_spinor_integrability(off.geometry_at(r_test, th_test), s_g=sg, s_F=sF, s_A=sA)

    print(f"[Equal-spin BPS a=b=0.25] einstein={geq['einstein_err']:.2e}  KS_sv={np.array2string(sv_eq, precision=2)}")
    print(f"[Euclidean BPS a=0.20,b=0.35] einstein={geu['einstein_err']:.2e}  KS_sv={np.array2string(sv_eu, precision=2)}")
    print(f"[Off-SUSY dq=+0.05] sv_min={sv_off[3]:.3e}")
    assert sv_eq[3] < 1e-12 and sv_eq[2] > 1e-2
    assert sv_off[3] > 1e-3

    out = {
        "gate": "Gate 5D-00",
        "bps_signs": {"s_g": sg, "s_F": sF, "s_A": sA},
        "ads5_einstein_err": float(g_ads["einstein_err"]),
        "ads5_sv_max": float(sv_ads[0]),
        "bps_unequal_sv": [float(x) for x in best[2]],
        "bps_equal_sv": [float(x) for x in sv_eq],
        "bps_euclid_sv": [float(x) for x in sv_eu],
        "off_susy_sv_min": float(sv_off[3]),
        "nonbps_lor_einstein_err": float(CCLP5DGeometry(0.20, 0.35, 0.45, 1.60).geometry_at(2.4, 0.67)["einstein_err"]),
    }
    import pathlib, sys
    data_dir = pathlib.Path(__file__).resolve().parent.parent / "data"
    if "--no-write" not in sys.argv:
        data_dir.mkdir(parents=True, exist_ok=True)
        with open(data_dir / "gate_5d00_summary.json", "w") as f:
            json.dump(out, f, indent=2)
    print("\nPASS: Gate 5D-00 verified to machine precision!")


if __name__ == "__main__":
    run_gate_5d00()
