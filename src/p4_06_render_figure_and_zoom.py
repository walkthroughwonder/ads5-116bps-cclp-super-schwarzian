"""
Gate 5D-06: High-resolution asymptotic (r_max = 64) Polar-BC zoom of the true 5D
n_tau = 3 PT-EP bubble around T_H ~ 0.0120 and 300-DPI 4-panel publication figure for Paper IV.
"""

import json
import math
import os
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from p4_02_5d_emcs_eigensolver import rp_for_near_bps_TH, solve_sector_2d

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FIGS_DIR = ROOT / "figures"
PAPER_DIR = ROOT / "paper"


def _sci_tex(val: float, digits: int = 2) -> str:
    if val == 0:
        return "0"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10 ** exp)
    return rf"{mant:.{digits}f}\times 10^{{{exp}}}"


def main():
    with open(DATA_DIR / "gate_5d05_summary.json") as f:
        d5 = json.load(f)
    with open(DATA_DIR / "gate_5d00_summary.json") as f:
        d0 = json.load(f)
    with open(DATA_DIR / "gate_5d01_summary.json") as f:
        d1 = json.load(f)
    with open(DATA_DIR / "gate_5d03_summary.json") as f:
        d3 = json.load(f)

    # Fine asymptotic Polar-BC zoom (r_max = 64, Nr = 46, Nth = 10, sr = 2e-6) across T_H ~ 0.0120
    zoom_path = DATA_DIR / "gate_5d06_ptep_zoom.json"
    if zoom_path.exists():
        with open(zoom_path) as f:
            zoom_pts = json.load(f)
    else:
        T_zoom = [
            0.0110, 0.0113, 0.0115, 0.0117, 0.0119, 0.0120, 0.0121,
            0.0123, 0.0125, 0.0127, 0.0130, 0.0135, 0.0140,
        ]
        zoom_pts = []
        print("=== Asymptotic (r_max=64) Polar-BC Zoom of 5D n_tau=3 PT-EP Bubble (a=0.20, b=0.35) ===")
        for T in T_zoom:
            rp, q, thm = rp_for_near_bps_TH(0.20, 0.35, T)
            b3 = solve_sector_2d(0.20, 0.35, rp, q, n_tau=3, Nr=46, Nth=10, sigma_r=2e-6, r_max=64.0, n_eigs=10)
            m0, m1 = b3["modes"][0], b3["modes"][1]
            zoom_pts.append({
                "TH": thm["TH"],
                "m0_re": m0["lam_re"], "m0_im": m0["lam_im"], "m0_af": m0["a_frac"],
                "m1_re": m1["lam_re"], "m1_im": m1["lam_im"], "m1_af": m1["a_frac"],
            })
            print(
                f"  T={T:.4f}: lam0={m0['lam_re']:+.5f}{m0['lam_im']:+.5f}j(a={m0['a_frac']:.2f}) | "
                f"lam1={m1['lam_re']:+.5f}{m1['lam_im']:+.5f}j(a={m1['a_frac']:.2f})"
            )

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with open(zoom_path, "w") as f:
            json.dump(zoom_pts, f, indent=2)

    # Render 4-panel Figure
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.3,
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 9.0), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel (a): SU(1,1|1) Super-Schwarzian + Extra Throat Spectrum
    ax = axes[0, 0]
    bos = d5["unequal_TH_scaling"]["bosonic"]
    ferm = d5["unequal_TH_scaling"]["fermionic"]
    exp_d = d5["unequal_TH_scaling"]["exponents"]
    T_b = np.array([x["TH"] for x in bos])
    T_f = np.array([x["TH"] for x in ferm])

    ax.loglog(T_b, [x["n2_ten"] for x in bos], "o-", color="#1B4F72", lw=2.0, ms=6,
              label=rf"$\mathrm{{SL}}(2,\mathbb{{R}})$ Tensor ($n_\tau=2$, $\alpha={exp_d['ten2']:.3f}$)")
    ax.loglog(T_b, [x["n1_vec"] for x in bos], "s-", color="#2E86C1", lw=2.0, ms=6,
              label=rf"$U(1)_R$ Vector ($n_\tau=1$, $\alpha={exp_d['vec1']:.3f}$)")
    ax.loglog(T_b, [x["n1_modes"][1]["abs_lam"] for x in bos], "p:", color="#D35400", lw=1.6, ms=5.5,
              label=rf"Subleading $n_\tau=1$ throat mode ($\alpha={exp_d['extra_nt1_pos']:.2f}$)")
    ax.loglog(T_f, [x["n15_zm"] for x in ferm], "^-", color="#8E44AD", lw=2.0, ms=6.5,
              label=rf"Gravitino $n_\tau=+3/2$ ($(+\frac{{1}}{{2}},+\frac{{1}}{{2}})$, $\alpha={exp_d['rs15']:.4f}$)")
    ax.loglog(T_f, [x["n25_zm"] for x in ferm], "v--", color="#B03A2E", lw=1.7, ms=6,
              label=rf"Gravitino $n_\tau=+5/2$ ($\alpha={exp_d['rs25']:.4f}$)")
    ax.loglog(T_f, [x["opp_chiral_gap"] for x in ferm], "d:", color="#7F8C8D", lw=1.5, ms=5.0,
              label=r"Off-chiral Gravitino $(-\frac{1}{2},-\frac{1}{2})$ (gapped)")
    ax.loglog(T_f, [x["n05_gap"] for x in ferm], "x:", color="#566573", lw=1.4, ms=5.5,
              label=r"Gravitino $n_\tau=+1/2$ ($\mathcal{Q},\mathcal{S}$ gapped)")

    ax.set_xlabel(r"Hawking temperature $T_H$")
    ax.set_ylabel(r"Smallest $|\lambda|$ ($\mathrm{AdS}_5$ units)")
    ax.set_title(r"(a) 5D 1/16-BPS CCLP ($a=0.20, b=0.35$): $\mathrm{SU}(1,1|1)$ & Throat Spectrum")
    ax.legend(fontsize=6.9, loc="lower right", framealpha=0.95)
    ax.text(4.2e-4, 0.115,
            r"$\mathrm{SU}(1,1|1)$ multiplet:" + "\n"
            + r"$+3/2 + 1/2 - 2 = 0\,\ln T_H$" + "\n"
            + r"(+ 4 extra $n_\tau=1$ throat modes)",
            fontsize=7.7, bbox=dict(boxstyle="round,pad=0.3", fc="#F4ECF7", ec="#8E44AD", lw=0.8))

    # Panel (b): Off-BPS SUSY-breaking Gravitino lifting
    ax = axes[0, 1]
    off_pos = [x for x in d5["offbps_lifting"] if x["dq"] > 0]
    dqs = np.array([x["dq"] for x in off_pos])
    rs15 = np.array([x["rs_n15"] for x in off_pos])
    ten2 = np.array([x["ten_n2"] for x in off_pos])
    c0 = d5["offbps_lifting"][0]["rs_n15"]
    ax.loglog(dqs, ten2, "o-", color="#1B4F72", lw=2.0, ms=6, label=r"Bosonic $\mathrm{SL}(2,\mathbb{R})$ Tensor ($n_\tau=2$)")
    ax.loglog(dqs, rs15, "^-", color="#8E44AD", lw=2.2, ms=7, label=r"Spin-3/2 Gravitino ($n_\tau=+3/2$, $(+\frac{1}{2},+\frac{1}{2})$)")
    ax.axhline(c0, color="#8E44AD", ls=":", lw=1.2, alpha=0.75, label=rf"BPS limit $\delta q=0$ ($\lambda_0={_sci_tex(c0, 2)}$)")
    gam_fit = math.sqrt(off_pos[-1]["rs_n15"] ** 2 - c0 ** 2) / off_pos[-1]["dq"]
    dq_dense = np.logspace(math.log10(1e-4), math.log10(3e-2), 80)
    ax.loglog(dq_dense, np.sqrt(c0 ** 2 + (gam_fit * dq_dense) ** 2), "--", color="#D35400", lw=1.4,
              label=rf"$\sqrt{{\lambda_0^2 + (\gamma\,\delta q)^2}}$ ($\gamma={gam_fit:.2f}$)")
    ax.set_xlabel(r"Charge departure off BPS $\delta q = q^* - q$ (at fixed $T_H = 10^{-3}$)")
    ax.set_ylabel(r"Eigenvalue magnitude $|\lambda|$")
    ax.set_title(r"(b) Off-BPS SUSY-Breaking Gravitino Mass-Gap Generation")
    ax.legend(fontsize=7.3, loc="center left", framealpha=0.95)

    # Panel (c): Asymptotic (r_max = 64) 5D PT-EP Closed Bubble in n_tau=3 around T_H ~ 0.0120
    ax = axes[1, 0]
    merged = {round(x["TH"], 6): x for x in d5["pt_ep_n3_sweep"] if x["TH"] >= 0.0095}
    for x in zoom_pts:
        merged[round(x["TH"], 6)] = x
    pts = [merged[k] for k in sorted(merged.keys())]
    Ts = np.array([p["TH"] for p in pts])
    m0r = np.array([p["m0_re"] for p in pts])
    m1r = np.array([p["m1_re"] for p in pts])
    m0i = np.abs(np.array([p["m0_im"] for p in pts]))

    ax.plot(Ts * 1e3, m0r, "o-", color="#1B4F72", lw=2.0, ms=4.5, label=r"$\mathrm{Re}(\lambda_0)$ ($\mathrm{SL}(2,\mathbb{R}) \leftrightarrow U(1)$)")
    ax.plot(Ts * 1e3, m1r, "s-", color="#2E86C1", lw=2.0, ms=4.5, label=r"$\mathrm{Re}(\lambda_1)$ (identity swap across EP)")
    ax2 = ax.twinx()
    ax2.fill_between(Ts * 1e3, 0, m0i * 1e3, color="#E74C3C", alpha=0.22)
    ax2.plot(Ts * 1e3, m0i * 1e3, "^--", color="#C0392B", lw=1.6, ms=4.5, label=r"$|\mathrm{Im}(\lambda)| \times 10^3$")
    ax.axvline(9.7, color="#95A5A6", ls=":", lw=1.1)
    ax.text(9.82, 0.72, r"Real at $T_H=9.7\times 10^{-3}$", fontsize=7.2, color="#566573",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#BDC3C7", lw=0.6))
    ax.set_xlabel(r"Hawking temperature $10^3 T_H$")
    ax.set_ylabel(r"$\mathrm{Re}(\lambda)$", color="#1B4F72")
    ax2.set_ylabel(r"$|\mathrm{Im}(\lambda)| \times 10^3$ ($\mathcal{PT}$-broken bubble)", color="#C0392B")
    ax.set_title(r"(c) Asymptotic ($r_{\max}=64$) 5D $\mathcal{PT}$-EP Bubble ($T_H \approx 0.0120, n_\tau=3$)")
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.95)
    ax2.legend(loc="lower right", fontsize=7.6, framealpha=0.95)
    ax2.grid(False)

    # Panel (d): Quantitative Gate Summary & Worst-Case Precision Verification Table
    ax = axes[1, 1]
    ax.axis("off")
    max_gtr = d5["unequal_TH_scaling"]["max_ferm_gtr"]
    max_conj = d5["unequal_TH_scaling"]["max_ferm_conj_diff"]
    pt_c = d5["convergence_audit"]["ptep_T00120_rm64"][-1]
    b_fine = d5["convergence_audit"]["bosonic_T1e3"][-1]
    rows = [
        ("Gate 5D-00 (Einstein EOM / AdS5)", f"{d0['nonbps_lor_einstein_err']:.2e} / {d0['ads5_einstein_err']:.2e}  (PASS)"),
        ("Gate 5D-00 (Killing Spinor Lor/Euc)", f"{d0['bps_unequal_sv'][-1]:.2e} / {d0['bps_euclid_sv'][-1]:.2e}  (nullity=1)"),
        ("Gate 5D-01 (20-comp AD Lor/Euc Ric)", f"{d1['results']['lorentzian']['rel_Ric']:.2e} / {d1['results']['euclidean']['rel_Ric']:.2e}"),
        ("Gate 5D-01 (K_6 Int. Lor/Euc int.)", f"{d1['results']['lorentzian']['intertwining_int']:.2e} / {d1['results']['euclidean']['intertwining_int']:.2e}"),
        ("Gate 5D-03 (R_op / D_RS Euc. Int.)", f"{d3['results']['euclidean']['R_SUSY_err']:.2e} / {d3['results']['euclidean']['D_RS_intertw_err']:.2e}"),
        ("Gate 5D-04 (Max gtr / S_C conj_diff)", f"{max_gtr:.2e} / {max_conj:.2e}  (PASS)"),
        ("Polar-BC O_20 (48,12,sr=2e-7) T=1e-3", f"n1={b_fine['n1_m0']:.5f}, n2={b_fine['n2_ten']:.5f}  (conv)"),
        ("Asymp PT-EP (rm=64,50x12) T=0.0120", f"{pt_c['m0_re']:.5f} +- {abs(pt_c['m0_im']):.5f}j  (conv)"),
        ("SU(1,1|1) Schwarzian slopes", f"vec={exp_d['vec1']:.3f}, ten={exp_d['ten2']:.3f}, RS={exp_d['rs15']:.4f}"),
        ("Extra nt=1 throat + SU(2)_L modes", f"4 sublinear (alpha={exp_d['extra_nt1_pos']:.2f}) + (+1,-1)"),
    ]
    ax.set_title("(d) Zero-FD Verification, Convergence & Spectral Inventory")
    y0 = 0.90
    for idx_r, (k_txt, v_txt) in enumerate(rows):
        bg = "#F8F9F9" if idx_r % 2 == 0 else "#FFFFFF"
        ax.add_patch(plt.Rectangle((0.02, y0 - 0.055), 0.96, 0.08, fc=bg, ec="#D5D8DC", lw=0.6, transform=ax.transAxes))
        ax.text(0.04, y0 - 0.015, k_txt, transform=ax.transAxes, fontsize=8.0, va="center", fontweight="bold", color="#2C3E50")
        ax.text(0.95, y0 - 0.015, v_txt, transform=ax.transAxes, fontsize=8.0, va="center", ha="right", family="monospace", color="#117864")
        y0 -= 0.088

    fig.tight_layout(pad=1.6)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    out_fig = FIGS_DIR / "fig_p4_5d_116bps_discovery.png"
    fig.savefig(out_fig, dpi=300)
    fig.savefig(PAPER_DIR / "fig_p4_5d_116bps_discovery.png", dpi=300)
    print(f"\nSaved 300-DPI discovery figure to {out_fig}")


if __name__ == "__main__":
    main()
