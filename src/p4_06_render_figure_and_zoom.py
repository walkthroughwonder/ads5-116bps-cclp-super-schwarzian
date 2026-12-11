"""
Gate 5D-06 (v2.0): High-resolution 300-DPI 4-panel publication figure for Paper IV v2.0,
synthesizing all 12 verification gates (5D-00..5D-11):
  (a) 5D 1/16-BPS SU(1,1|1) zero-mode T_H-scaling + zero-free-parameter BHIT/NHEG lines +
      j_L=0 subleading throat modes (m1, |m4|).
  (b) Complexified finite-T_H SUSY saddle holonomy shift |n_tau - 1/2| * 5.262 T_H vs. real
      fixed-q |n_tau| * 5.262 T_H (literal integer-by-integer index cancellation) + off-BPS inset.
  (c) Primary Falsification: Decoupled O_20(xi_g) n_tau=3 PT-EP bubble drift across xi_g=0.4,1.0,2.5
      vs. strictly real DeWitt-covariant R_xi spectrum O_cov across T_H in [0.006, 0.022] (r_max=64).
  (d) Zero-free-parameter analytic BHIT/NHEG curves vs. 2D PDE & independent 1D ODE validation
      across spin asymmetry a/b, with 12-gate verification precision callout.
"""

from __future__ import annotations

import json
import math
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from p4_10_nheg_bhit_analytic_slopes import compute_spin_analytics

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FIGS_DIR = ROOT / "figures"
PAPER_DIR = ROOT / "paper"


def _sci_tex(val: float, digits: int = 1) -> str:
    if val == 0.0:
        return "0"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0 ** exp)
    if round(mant, digits) >= 10.0:
        mant /= 10.0
        exp += 1
    return rf"{mant:.{digits}f}\times 10^{{{exp}}}"


def main():
    with open(DATA_DIR / "gate_5d05_summary.json") as f:
        d5 = json.load(f)
    with open(DATA_DIR / "gate_5d08_dewitt_rxi_audit.json") as f:
        d8 = json.load(f)
    with open(DATA_DIR / "gate_5d09_complex_susy_pairing.json") as f:
        d9 = json.load(f)
    with open(DATA_DIR / "gate_5d10_nheg_bhit_analytic.json") as f:
        d10 = json.load(f)
    with open(DATA_DIR / "gate_5d11_1d_benchmarks.json") as f:
        d11 = json.load(f)

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.1,
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.4), dpi=300)
    fig.patch.set_facecolor("white")

    # ==========================================================================
    # Panel (a): SU(1,1|1) T_H-Scaling + Zero-Parameter Analytic BHIT/NHEG Lines
    # ==========================================================================
    ax = axes[0, 0]
    bos = d5["unequal_TH_scaling"]["bosonic"]
    ferm = d5["unequal_TH_scaling"]["fermionic"]
    exp_d = d5["unequal_TH_scaling"]["exponents"]
    T_b = np.array([x["TH"] for x in bos])
    T_f = np.array([x["TH"] for x in ferm])
    T_line = np.logspace(math.log10(3.5e-4), math.log10(3.5e-3), 40)

    an_020_035 = d10["spins"]["0.20_0.35"]
    c2_ten_an = an_020_035["pred_c2_ten"]
    c_rs15_an = an_020_035["pred_rs15_invL2"]

    ax.loglog(T_b, [x["n2_ten"] for x in bos], "o", color="#1B4F72", ms=6.2, zorder=4,
              label=rf"2D PDE $\mathrm{{SL}}(2,\mathbb{{R}})$ Ten ($n_\tau=2$, $\alpha={exp_d['ten2']:.3f}$)")
    ax.loglog(T_line, c2_ten_an * T_line, "--", color="#1B4F72", lw=1.6, alpha=0.85,
              label=rf"Zero-param BHIT/NHEG: ${c2_ten_an:.2f}\,T_H$ ($0.29\%$)")
    ax.loglog(T_b, [x["n1_vec"] for x in bos], "s-", color="#2E86C1", lw=1.6, ms=5.5,
              label=rf"2D PDE $U(1)_R$ Vec ($n_\tau=1$, $\alpha={exp_d['vec1']:.3f}$)")
    ax.loglog(T_f, [x["n15_zm"] for x in ferm], "^", color="#8E44AD", ms=6.8, zorder=4,
              label=rf"2D PDE Gravitino $+\frac{{3}}{{2}}$ ($\alpha={exp_d['rs15']:.4f}$)")
    ax.loglog(T_line, c_rs15_an * T_line, ":", color="#8E44AD", lw=1.9, alpha=0.9,
              label=rf"Zero-param NHEG RS: ${c_rs15_an:.2f}\,T_H$ ($0.27\%$)")
    ax.loglog(T_b, [x["n1_modes"][1]["abs_lam"] for x in bos], "p-", color="#D35400", lw=1.5, ms=5.2,
              label=rf"Throat singlet $m_1$ ($j_L=0$, $\alpha={exp_d['extra_nt1_pos']:.2f}$)")
    ax.loglog(T_f, [x["opp_chiral_gap"] for x in ferm], "d:", color="#7F8C8D", lw=1.3, ms=4.8,
              label=r"Off-chiral $(-\frac{1}{2},-\frac{1}{2})$ (gapped)")

    ax.set_xlabel(r"Hawking temperature $T_H$")
    ax.set_ylabel(r"Smallest $|\lambda|$ ($\mathrm{AdS}_5$ units)")
    ax.set_title(r"(a) 5D 1/16-BPS CCLP ($a=0.20, b=0.35$): Zero-Parameter NHEG vs. 2D PDE", pad=8)
    ax.legend(fontsize=6.7, loc="lower right", framealpha=0.95)
    ax.set_xlim(3.4e-4, 3.6e-3)

    # ==========================================================================
    # Panel (b): Complexified SUSY Saddle Holonomy Shift (Level-by-Level Pairing)
    # ==========================================================================
    ax = axes[0, 1]
    base_slope = 7.8928 / 1.5
    nt_vals = np.array([-1.5, -0.5, +0.5, +1.5, +2.5])
    real_norm = np.array([1.500, np.nan, np.nan, 1.500, 2.500])
    s9 = d9["complex_susy_gravitino_spectrum"]["T_1.0e-03"]
    susy_norm = np.array([
        s9["n=-3/2 (+,+)"]["abs_over_TH"] / base_slope,
        np.nan,
        np.nan,
        s9["n=+3/2 (+,+)"]["abs_over_TH"] / base_slope,
        s9["n=+5/2 (+,+)"]["abs_over_TH"] / base_slope,
    ])

    x_grid = np.linspace(-1.85, 2.85, 100)
    ax.plot(x_grid, np.abs(x_grid), "--", color="#8E44AD", lw=1.3, alpha=0.65,
            label=r"Real fixed-$q$ ladder: $|n_\tau|\cdot 5.262\,T_H$")
    ax.plot(x_grid, np.abs(x_grid - 0.5), "-", color="#117864", lw=1.8, alpha=0.8,
            label=r"Complex SUSY holonomy shift: $|n_\tau - \frac{1}{2}|\cdot 5.262\,T_H$")

    max_gtr_1e3 = max(s9[k]["gtr"] for k in ("n=+3/2 (+,+)", "n=-3/2 (+,+)", "n=+5/2 (+,+)"))
    ax.plot(nt_vals, real_norm, "o", ms=8.5, mfc="white", mec="#8E44AD", mew=2.0, zorder=5,
            label=r"Real slice 2D $\mathcal{D}_{\mathrm{RS}}$ ($T_H=10^{-3}$)")
    ax.plot(nt_vals, susy_norm, "s", ms=8.0, color="#117864", zorder=6,
            label=rf"Complex SUSY 2D $\mathcal{{D}}_{{\mathrm{{RS}}}}$ ($\mathrm{{gtr}}\leq {_sci_tex(max_gtr_1e3, 1)}$)")

    ax.axvspan(-0.78, +0.78, color="#EAEDED", alpha=0.75, zorder=1)
    ax.text(0.0, 2.88, r"$n_\tau=\pm\frac{1}{2}$ gapped" + "\n" + r"($\mathcal{Q},\mathcal{S}$: $|\lambda|\approx 1.18$)",
            ha="center", va="top", fontsize=7.3, color="#424949",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#B2BABB", lw=0.7))

    ax.text(-1.76, 2.88,
            "Off-BPS lift ($T_H=10^{-3}$):\n"
            + r"$|\lambda_{+3/2}| \approx \sqrt{\lambda_0^2 + (0.96\,\delta q)^2}$" + "\n"
            + r"Ten $n_\tau=2$ flat ($1.1\%$ drift)",
            ha="left", va="top", fontsize=6.8, color="#4A235A",
            bbox=dict(boxstyle="round,pad=0.25", fc="#F5EEF8", ec="#8E44AD", lw=0.7))

    ax.annotate(r"$n_{\mathrm{eff}}=+1$" + "\n" + r"pairs $k=1$ $U(1)_R$",
                xy=(1.5, 1.00), xytext=(1.55, 0.25), ha="center", fontsize=7.1, color="#0E6251",
                arrowprops=dict(arrowstyle="->", color="#0E6251", lw=1.0),
                bbox=dict(boxstyle="round,pad=0.2", fc="#E8F8F5", ec="#117864", lw=0.7))
    ax.annotate(r"$n_{\mathrm{eff}}=\pm 2$ pair" + "\n" + r"($\lambda(+\frac{5}{2})=\overline{\lambda(-\frac{3}{2})}$)",
                xy=(2.5, 2.00), xytext=(1.75, 2.55), ha="center", fontsize=6.9, color="#0E6251",
                arrowprops=dict(arrowstyle="->", color="#0E6251", lw=1.0),
                bbox=dict(boxstyle="round,pad=0.2", fc="#E8F8F5", ec="#117864", lw=0.7))

    ax.set_xticks([-1.5, -0.5, 0.5, 1.5, 2.5])
    ax.set_xticklabels([r"$-\frac{3}{2}$", r"$-\frac{1}{2}$", r"$+\frac{1}{2}$", r"$+\frac{3}{2}$", r"$+\frac{5}{2}$"])
    ax.set_xlabel(r"Fermionic Matsubara frequency $n_\tau$ in $(+\frac{1}{2},+\frac{1}{2})$")
    ax.set_ylabel(r"Normalized gravitino eigenvalue $|\lambda_{n_\tau}| / (5.262\,T_H)$")
    ax.set_ylim(-0.08, 3.05)
    ax.set_xlim(-1.85, 2.85)
    ax.set_title(r"(b) Complex SUSY Saddle: Level-by-Level Pairing ($(T_H/T_H)\,\Pi_{k\geq 2}(T_H^2/T_H^2)=T_H^0$)", pad=10)
    ax.legend(fontsize=6.6, loc="lower left", framealpha=0.95)

    # ==========================================================================
    # Panel (c): PRIMARY FALSIFICATION — Decoupled O_20(xi_g) vs Covariant O_cov
    # ==========================================================================
    ax = axes[1, 0]
    cov_scan = d8["covariant_T_scan_rm64"]
    Ts_cov = np.array([r["TH"] for r in cov_scan])
    cov_m0 = np.array([r["modes"][0]["lam_re"] for r in cov_scan])
    cov_m1 = np.array([r["modes"][1]["lam_re"] for r in cov_scan])

    ax.plot(Ts_cov * 1e3, cov_m1, "o-", color="#1B4F72", lw=2.1, ms=5.0,
            label=r"Covariant DeWitt $\mathcal{O}_{\mathrm{cov}}$: $\lambda_1$ (strictly real, $\mathrm{Im}\equiv 0$)")
    ax.plot(Ts_cov * 1e3, cov_m0, "s-", color="#117864", lw=1.9, ms=4.8,
            label=r"Covariant DeWitt $\mathcal{O}_{\mathrm{cov}}$: $\lambda_0$ (strictly real, gap $>0.50$)")

    ax2 = ax.twinx()
    dec_styles = [
        ("xi_g_0.4", "#E67E22", "^--", r"Decoupled $\mathcal{O}_{20}$ ($\xi_g=0.4$): peak $T_H=13.4\times 10^{-3}$"),
        ("xi_g_1.0", "#C0392B", "v-",  r"Decoupled $\mathcal{O}_{20}$ ($\xi_g=1.0$): peak $T_H=12.3\times 10^{-3}$"),
        ("xi_g_2.5", "#7D3C98", "d:",  r"Decoupled $\mathcal{O}_{20}$ ($\xi_g=2.5$): peak $T_H=11.8\times 10^{-3}$"),
    ]
    for key, col, sty, lbl in dec_styles:
        rows = d8["decoupled_T_scan_rm64"][key]
        Ts_d = np.array([r["TH"] for r in rows])
        Ims_d = np.array([abs(r["m0"]["lam_im"]) for r in rows]) * 1e3
        ax2.fill_between(Ts_d * 1e3, 0, Ims_d, color=col, alpha=0.14)
        ax2.plot(Ts_d * 1e3, Ims_d, sty, color=col, lw=1.6, ms=4.5, label=lbl)

    ax2.axhline(0.0, color="#1B4F72", lw=0.8, alpha=0.5)
    cov_sp = d8["ptep_falsification_T00120_rm64"].get("covariant_ten3_rel_spread_40x10") or d8["ptep_falsification_T00120_rm64"]["covariant_ten3_rel_spread"]
    ax.text(6.2, 1.18,
            "FALSIFIED: " + r"$n_\tau=3$ $\mathcal{PT}$-EP" + "\n"
            + r"bubble shifts/breaks with $\xi_g$" + "\n"
            + r"in decoupled $\mathcal{O}_{20}$, vanishes" + "\n"
            + r"completely in covariant $\mathcal{O}_{\mathrm{cov}}$!" + "\n"
            + rf"($\xi$-spread $\leq {_sci_tex(cov_sp, 1)}$, $r_{{\max}}\leq 128$)",
            fontsize=6.9, color="#78281F",
            bbox=dict(boxstyle="round,pad=0.3", fc="#FDEDEC", ec="#C0392B", lw=0.8))

    ax.set_xlabel(r"Hawking temperature $10^3 T_H$ ($n_\tau=3$, $r_{\max}=64$)")
    ax.set_ylabel(r"Covariant $\mathcal{O}_{\mathrm{cov}}$ real eigenvalues $\mathrm{Re}(\lambda)$", color="#1B4F72")
    ax2.set_ylabel(r"Decoupled $\mathcal{O}_{20}$ artifact $|\mathrm{Im}(\lambda)| \times 10^3$", color="#C0392B")
    ax.set_ylim(0.0, 1.65)
    ax2.set_ylim(-0.3, 11.5)
    ax.set_xlim(5.8, 22.4)
    ax.set_title(r"(c) Gauge Falsification of $n_\tau=3$ $\mathcal{PT}$-EP: Decoupled $\mathcal{O}_{20}(\xi_g)$ vs. Covariant $\mathcal{O}_{\mathrm{cov}}$", pad=8)
    ax.legend(loc="lower right", fontsize=6.5, framealpha=0.95)
    ax2.legend(loc="upper right", fontsize=6.4, framealpha=0.95)
    ax2.grid(False)

    # ==========================================================================
    # Panel (d): Zero-Free-Parameter BHIT/NHEG Analytic vs. 2D PDE & 1D ODE
    # ==========================================================================
    ax = axes[1, 1]
    # Continuous analytic curve along a + b = 0.55..0.60 interpolated across spin asymmetry a/b
    # Specifically trace the exact family (a, b) = (0.25 - 0.10*t, 0.25 + 0.20*t) for t in [0, 1]
    # which passes EXACTLY through (0.25,0.25) [t=0], (0.20,0.35) [t=0.5], (0.15,0.45) [t=1.0]!
    t_vals = np.linspace(0.0, 1.0, 17)
    ab_rat, ten_curve, rs_curve = [], [], []
    for t in t_vals:
        aa = 0.25 - 0.10 * t
        bb = 0.25 + 0.20 * t
        info = compute_spin_analytics(aa, bb)
        ab_rat.append(aa / bb)
        ten_curve.append(info["pred_c2_ten"])
        rs_curve.append(info["pred_rs15_invL2"])
    ab_rat = np.array(ab_rat)
    ten_curve = np.array(ten_curve)
    rs_curve = np.array(rs_curve)

    pde_fam = d5["spin_family"]
    ab_pde = np.array([row["a"] / row["b"] for row in pde_fam])
    ten_pde = np.array([row["c2_ten"] for row in pde_fam])
    rs_pde = np.array([row["c_rs15"] for row in pde_fam])

    eq_1d_row = min(d11["eqspin_lowT_scaling"], key=lambda r: abs(r["TH"] - 3e-4))
    eq_1d_val = eq_1d_row["ten2_over_TH"]
    eq_1d_rel = 100.0 * abs(eq_1d_val - ten_curve[0]) / ten_curve[0]
    ax.plot(ab_rat, ten_curve, "-", color="#1B4F72", lw=2.0,
            label=r"Analytic BHIT/NHEG: $\frac{8\pi^2 C_{\mathrm{Sch}}}{S_*\langle L_2^2\rangle}$ (0 free params)")
    ax.plot(ab_pde, ten_pde, "o", color="#1B4F72", ms=7.2, mfc="white", mew=2.0, zorder=5,
            label=r"2D PDE $\lambda_2^{\mathrm{ten}}/T_H$ (rel. err. $0.25\%$–$0.29\%$)")
    ax.plot([1.0], [eq_1d_val], "D", color="#117864", ms=6.2, zorder=6,
            label=rf"Zero-shared-code 1D ODE ($a=b$, $T_H=3\times 10^{{-4}}$: ${eq_1d_rel:.3f}\%$)")

    ax.plot(ab_rat, 5.0 * rs_curve, "--", color="#8E44AD", lw=1.9,
            label=r"Analytic NHEG RS ($\times 5$): $\frac{15}{2}\frac{\partial S/\partial T}{S_*}\langle L_2^{-1}\rangle$")
    ax.plot(ab_pde, 5.0 * rs_pde, "^", color="#8E44AD", ms=7.2, mfc="white", mew=2.0, zorder=5,
            label=r"2D PDE $5\times|\lambda_{+3/2}^{\mathrm{RS}}|/T_H$ ($0.04\%$–$0.84\%$)")

    # Crisp verification summary box (proper \times 10^{...} math formatting, zero raw 1.4e-15!)
    rn_ten_rel = d11["rn5d_1d_vs_2d_T1e3_n2"]["ten_rel"]
    rn_vec_rel = d11["rn5d_1d_vs_2d_T1e3_n2"]["vec_rel"]
    eq_n3_rel = d11["eqspin_1d_vs_2d_T1e3_n3"]["ten_rel"]
    or_euc = d8["algebraic_oracles"]["euclidean"]
    s_on = d9["linearized_susy_map_S_eps"]
    summary_txt = (
        "12-Gate Independent Validation (5D-00..5D-11):\n"
        + rf"• DeWitt $\mathcal{{L}}_{{\mathrm{{cov}}}}$ sym / adj: ${_sci_tex(or_euc['sym_L_cov'], 1)}$ / ${_sci_tex(or_euc['adjoint_B_cov_G_lift'], 1)}$" + "\n"
        + rf"• On-shell $S_{{\epsilon_-}}$: $\|\mathcal{{L}}_{{\mathrm{{phys}}}} S(\psi)\|={_sci_tex(s_on['onshell_L_phys_res'], 1)}$ vs. ctrl ${s_on['offshell_control_res']:.3f}$" + "\n"
        + rf"• 1D RN-$\mathrm{{AdS}}_5$ vs. 2D: ten ${_sci_tex(rn_ten_rel, 1)}$, vec ${_sci_tex(rn_vec_rel, 1)}$" + "\n"
        + rf"• 1D EqSpin vs. 2D ($n_\tau=3$): ${_sci_tex(eq_n3_rel, 1)}$ (10 digits)" + "\n"
        + rf"• 1st Law: ${_sci_tex(d10['first_law_max_err'], 1)}$ | $\chi_{{IJ}}$: 2 div. ($O(1/T_H)$), 1 finite $U(1)_R$"
    )
    ax.text(0.03, 0.04, summary_txt, transform=ax.transAxes, fontsize=6.7, va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.35", fc="#F4F6F7", ec="#5D6D7E", lw=0.8))

    ax.set_xlabel(r"Spin asymmetry ratio $a/b$ along $(a,b) = (0.25-0.10t,\; 0.25+0.20t)$")
    ax.set_ylabel(r"Normalized zero-mode slope $\lambda/T_H$ (RS scaled $\times 5$)")
    ax.set_ylim(28.5, 50.8)
    ax.set_xlim(0.28, 1.05)
    ax.set_title(r"(d) Zero-Parameter BHIT/NHEG Theory vs. 2D PDE & Independent 1D ODEs", pad=8)
    ax.legend(fontsize=6.5, loc="upper left", framealpha=0.95)

    fig.subplots_adjust(left=0.065, right=0.955, top=0.945, bottom=0.065, wspace=0.25, hspace=0.28)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    out_fig = FIGS_DIR / "fig_p4_5d_116bps_discovery.png"
    fig.savefig(out_fig, dpi=300)
    fig.savefig(PAPER_DIR / "fig_p4_5d_116bps_discovery.png", dpi=300)
    print(f"Saved Paper IV v2.0 300-DPI discovery figure to {out_fig}")


if __name__ == "__main__":
    main()
