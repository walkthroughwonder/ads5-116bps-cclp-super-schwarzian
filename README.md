# Full-Spacetime 2D $(r,\theta)$ One-Loop Quantum Gravity on 5D Rotating 1/16-BPS AdS₅ CCLP Black Holes

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25169652.svg)](https://doi.org/10.5281/zenodo.25169652)

**Covariant DeWitt $R_\xi$ Gauge Invariance, Falsification of the Decoupled-Gauge $\mathcal{PT}$-EP Bubble, Holonomy-Shifted Complex SUSY Pairing, Zero-Parameter Analytic Super-Schwarzian Slopes, and Zero-Shared-Code 1D ODE Benchmarks.**

Standalone, zero-finite-difference (`ComplexDual` / `ComplexJet2`) 2D $(r,\theta)$ 20-component Einstein–Maxwell–Chern–Simons ($\mathcal{O}_{20}$ and exact DeWitt-covariant $\mathcal{L}_{\mathrm{cov}}(\xi_g, \xi_A)$) and 20-component spin-3/2 Rarita–Schwinger gravitino ($\mathcal{D}_{\mathrm{RS}}$) spectral solvers, independent zero-shared-code 1D radial ODE benchmarks, archived datasets, publication manuscript, and 12-gate verification suite (`5D-00`–`5D-11`) on rotating charged five-dimensional Chong–Cvetič–Lü–Pope (CCLP) $\mathrm{AdS}_5$ black holes with unequal angular momenta ($a \neq b$) in minimal 5D $\mathcal{N}=2$ gauged supergravity.

Solutions on the BPS locus preserve 2 of 8 real supercharges (1/4-BPS in minimal 5D $\mathcal{N}=2$ gauged supergravity), lifting consistently to 1/16-BPS black holes (2 of 32 real supercharges) in 10D Type IIB supergravity on $\mathrm{AdS}_5 \times S^5$ (truncating the $S^5$ $\mathrm{SO}(6)_R$ scalar/KK gauge sector). This repository extends our companion 4D rotating black-hole spectral series: Paper I ([`10.5281/zenodo.24717016`](https://doi.org/10.5281/zenodo.24717016)), Paper II ([`10.5281/zenodo.24738198`](https://doi.org/10.5281/zenodo.24738198)), and Paper III ([`10.5281/zenodo.24760109`](https://doi.org/10.5281/zenodo.24760109)).

> **Epistemic Scope & AI Disclosure:** Computational architecture, symbolic/numerical implementation, and verification were assisted by Google Gemini. Passing `bash reproduce_all.sh --verify-fast` confirms internal mathematical and numerical self-consistency and reproducibility of all archived outputs, not peer-reviewed proof of new physical theorems; all code, data, and negative falsifications are released under the MIT license for independent inspection and critique.

## Summary of Audited Results (12 Gates: 5D-00 – 5D-11)

All numbers below match `data/gate_5d00..11*.json` and `paper/paper.tex` directly.

1. **Exact DeWitt-Metric Covariant $R_\xi$ Operator & Primary Falsification of the 5D $n_\tau=3$ $\mathcal{PT}$-EP Bubble (`p4_08`):**
   - Constructing the exact 20-component DeWitt supermetric $G_{\mathrm{DW}}^{abcd} = \frac{1}{2}(g^{ac}g^{bd}+g^{ad}g^{bc}-g^{ab}g^{cd})$, GHP conformal rotation, DeWitt-covariant gauge functional $B_{\mathrm{cov}} = -G_{\mathrm{lift}}^T \mathcal{G}_{\mathrm{DW}} = (\nabla^c\bar{h}_{cb} - F_{bc}a^c,\; \nabla^c a_c)$, and two-parameter operator $\mathcal{L}_{\mathrm{cov}}(\xi_g, \xi_A) = \mathcal{L}_{\mathrm{phys}} - \mathcal{G}_{\mathrm{DW}} G_{\mathrm{lift}}\,\mathrm{diag}(\xi_g I_5, \xi_A I_1)\,B_{\mathrm{cov}}$ satisfies all 7 algebraic gauge/symmetry/BRST/adjointness oracles at $(\xi_g, \xi_A) = (0.4, 2.5)$ with nonzero $(k_t, k_\phi, k_\psi)$:
     - **Euclidean:** `1A (L_phys G_lift = 0) = 9.49e-11`, `1B (L_phys / L_cov sym) = 7.76e-16 / 1.43e-15`, `1C (intertw) = 4.62e-12`, `1D/1D0 = 5.92e-12`, `1E (adjoint) = 1.80e-16`.
     - **Lorentzian:** `1A = 1.17e-10`, `1B = 7.64e-15 / 3.00e-15`, `1C = 1.11e-11`, `1D/1D0 = 7.16e-12`, `1E = 2.05e-15`.
   - **Primary Negative Finding (Falsification of the 5D $n_\tau=3$ $\mathcal{PT}$-EP bubble):** The apparent $n_\tau=3$ re-entrant $\mathcal{PT}$-EP bubble found in decoupled harmonic+Lorenz gauge $\mathcal{O}_{20}$ is a **gauge-dependent artifact** of non-DeWitt-orthogonal gauge fixing whenever $F_{ab} \neq 0$:
     - In **decoupled $\mathcal{O}_{20}(\xi_g)$** (`r_max = 64`), the bubble peak shifts dramatically with $\xi_g$ (`T_H = 0.0134` with `0.85041 ± 0.00921j` at `xi_g = 0.4`, `0.0123` with `0.78244 ± 0.00685j` at `xi_g = 1.0`, `0.0118` with `0.75264 ± 0.00574j` at `xi_g = 2.5`) and breaks completely into two real modes (`+0.76815, +0.78942`) at `T_H = 0.0120, xi_g = 0.4`.
     - In **exact DeWitt-covariant $\mathcal{O}_{\mathrm{cov}}(\xi_g, \xi_A)$**, the spectrum is **100% strictly real across the entire window $T_H \in [0.006, 0.022]$**, invariant to `4.6e-4` at `(36,8)` and `8.1e-5` at `(40,10)` across $(\xi_g, \xi_A) \in [0.4, 2.5]^2$, and UV-converged across `r_max = 36 -> 64 -> 128` (`0.76503 -> 0.76516 -> 0.76515`, strictly real).
     - At `T_H = 1e-3`, the $n_\tau=2$ $\mathrm{SL}(2,\mathbb{R})$ tensor (`a_frac = 0.0085–0.0395`) shifts `0.55%` across all five $(\xi_g, \xi_A) \in [0.4, 2.5]^2$ corners (vs. a $6.25\times$ factor / `+525%` for pure-gauge ghosts), and all four extra $n_\tau=1$ throat modes (`m1 = +0.3726`, `m4 = -0.5176`, `m2,3 = +0.3291 ± 0.6048j`, `tr_frac <= 0.0014`) stay invariant to `0.085%–0.30%`.

2. **Exact Finite-$T_H$ Complexified SUSY Saddle, Linearized SUSY Map $S_{\epsilon_-}$, and Level-by-Level Pairing (`p4_07`, `p4_09`):**
   - On the exact complexified finite-$T_H$ supersymmetric CCLP saddle (`r_+ = 0.78786420 - 0.00091257j`, `q = 0.89099661 - 0.00280202j`, `einstein_err = 5.77e-15`, `KS_sv_min = 2.66e-15`, $\beta(\Omega_1+\Omega_2-2\Phi_{\mathrm{BHIT}}+1) = 2\pi\mathrm{i}$):
     - Both global 2D Killing spinors $\epsilon_\pm$ satisfy `||Dhat eps_±|| = 1.323e-7` on `(18,16)` (`1.206e-10` on smooth interior `(12,10)` patch) vs. `1.419e-3` on the real fixed-$q=q^*$ slice.
     - Non-circular extraction of the linearized local-SUSY map $S_{\epsilon_-}: \psi_+(+\frac{3}{2},+\frac{1}{2},+\frac{1}{2}) \mapsto (h_{ab}, a_c)(n_\tau=1,0,0)$ yields `c_S = -0.000000 - 1.732058j` (exact $-\mathrm{i}\sqrt{3} = -1.732051\mathrm{i}$), verifying both gauge-to-gauge intertwining (`1.07e-6`) and non-pure-gauge on-shell intertwining (`||L_phys S(psi)||_int = 8.287e-4` vs. `1.235` off-shell control; `65.7%` non-gauge bosonic output).
     - The $2\pi\mathrm{i}$ holonomy shifts the $(+\frac{1}{2},+\frac{1}{2})$ gravitino zero-mode ladder from $|n_\tau|\cdot 5.262\,T_H$ (real slice) to **`|\lambda^{\mathrm{SUSY}}_{n_\tau}| = |n_\tau - \frac{1}{2}|\cdot 5.262\,T_H`**: $n_\tau = \pm\frac{1}{2}$ gapped (`1.18`), $n_\tau = +\frac{3}{2}$ at `5.266 -> 5.264 -> 5.262 T_H` (`1×`, pairing $k=1$ $U(1)_R$), and $n_\tau = -\frac{3}{2}, +\frac{5}{2}$ conjugate-paired at `10.522 / 10.527 T_H` (`2×`, pairing $k=2$ $\mathrm{SL}(2,\mathbb{R}) + U(1)_R$, unsquared $\Gamma$-trace ratio $\|\Gamma\cdot\psi\|/(\sqrt{5}\|\psi\|) \le 5.5\times 10^{-6}$ at $T_H=10^{-3}$ and $\le 4.2\times 10^{-5}$ across all $T_H$), giving literal level-by-level cancellation $\frac{T_H}{T_H}\prod_{k\ge 2}\frac{T_H^2}{T_H^2} \equiv T_H^0$. All other angular gravitino sectors remain $O(1)$ gapped (`0.55–1.21`).

3. **Zero-Free-Parameter Analytic BHIT/NHEG Slopes & $U(1)^3 \to U(1)_R$ Proof (`p4_10`, `v2.1` zero-FD complex-step):**
   - Exact CCLP First Law `2.941e-16` (complex-step); $\partial S/\partial T|_{a,b,q^*} / \partial S/\partial T|_{J_1,J_2,Q} = 1.0000000000$.
   - Zero-free-parameter $\mathrm{SL}(2,\mathbb{R})$ tensor formula $\lambda_n^{\mathrm{ten}}/T_H = n \frac{4\pi^2 C_{\mathrm{Sch}}^{\mathrm{BHIT}}}{S_*\langle L_2^2\rangle_{S^3}}$ matches 2D PDE across `(0.25,0.25)`, `(0.20,0.35)`, `(0.15,0.45)` to `0.29%`, `0.29%`, `0.25%` (`0.043%` vs. converged 1D equal-spin ODE at $T_H=3\times 10^{-4}$: `46.0967` vs. `46.0767`).
   - Zero-free-parameter gravitino formula $|\lambda_{n_\tau}^{\mathrm{RS}}|/T_H = |n_\tau|\frac{\partial S/\partial T}{S_*}\langle L_2^{-1}\rangle_{S^3}$ matches to `0.04%` (`8.145` vs. `8.149`), `0.27%` (`7.872` vs. `7.893`), `0.84%` (`7.718` vs. `7.783`), with exact Killing-spinor scaling $|\epsilon(\theta)|^2 \propto \rho_*(\theta)$ (`p = 0.9998`).
   - Static 5D RN–$\mathrm{AdS}_5$ (`r_*=0.8`) closed forms: `12 pi / r_* = 47.123890` (`n=2` tensor) and `(8 pi^2 / S_*) chi_QQ = 4 pi (1+3r_*^2)/r_*^3 = 71.667582` (`n=1` vector; `143.335164` for `n=2`, `rel = 1.10e-5`, directly verified to `0.18%–0.71%` against the 1D ODE at $T_H=10^{-4}$).
   - Exact complex-step $3\times 3$ grand-canonical susceptibility matrix $\chi_{IJ} = \partial(J_1,J_2,Q)/\partial(\Omega_1,\Omega_2,\Phi)|_{T_H}$ (Maxwell symmetry $\le 3.1\times 10^{-12}$) has **2 eigenvalues diverging as $O(1/T_H)$** along the 2D BPS surface ($\Omega_1=\Omega_2=\Phi_{\mathrm{BHIT}}\equiv 1$) and **1 finite $O(1)$ eigenvalue** (`0.5236`, `0.6330`, `0.7754` at $\delta r = 10^{-5}$), related to the fixed-$(J_1,J_2)$ compressibility $\chi_{QQ}|_{T,J_1,J_2} = \frac{3}{4}K_R^{\mathrm{BHIT}}$ by the exact normal-angle ratio $1 + \frac{(1-a^2)^2+(1-b^2)^2}{3(a+b)^2(a+b+2)^2}$ ($= 11/8$ at $a=b=0.25$, `1.2867` at `(0.20,0.35)`, `1.2180` at `(0.15,0.45)`), explaining analytically why $U(1)^3 \to U(1)_R$.

4. **Independent Zero-Shared-Code 1D Radial ODE Benchmarks, $\mathrm{SU}(2)_L$ Classification & Electric Norm Flip (`p4_11`):**
   - **Static 5D RN–$\mathrm{AdS}_5$ (`a=b=0, r_*=0.80`):** Zero-shared-code 6-component s-wave 1D ODE (`intertwining = 9.634e-11`) matches full 2D `p4_02` at `T_H = 1e-3, n_tau = 2` to **`1.05e-6`** (tensor) and **`1.12e-8`** (vector), converges smoothly to the closed-form analytic slopes at `T_H = 1e-4` (`ten2/T = 47.2099` vs. `47.1239`, `vec1/T = 71.4727` vs. `71.6676`, `vec2/T = 142.3112` vs. `143.3352`), and demonstrates the Euclidean electric covariant-gauge bilinear-norm sign flip (`+0.068806 -> -0.011997`, `|d_xi| = 1.05e-4`, bulk `1.829299` invariant to `1.04e-7`).
   - **Cohomogeneity-1 equal-spin 5D CCLP (`a=b=0.25`):** Zero-shared-code 20-component $j_L=0$ Maurer–Cartan 1D ODE (`Einstein = 1.05e-14`, `MaxCS = 1.90e-15`, `intertwining = 3.791e-12`) matches full 2D `p4_02` to **`5.03e-8`** (`n_tau=2`, **8 digits**) and **`1.98e-10`** (`n_tau=3`, **10 digits**!), tracks the zero-parameter BHIT/NHEG slope `46.0767` across $T_H \in [10^{-4}, 3\times 10^{-3}]$ (`45.9093 -> 46.0263 -> 46.0967 -> 46.1511`, `0.043%` at `T_H = 3e-4`), and classifies the 4 extra $n_\tau=1$ throat modes: $m_0, m_1$ ($\sim T_H^{0.40}$), and negative $m_4$ ($\sim T_H^{0.67}$) are $j_L=0$ singlets, while $m_{2,3}$ are absent from $j_L=0$ and belong purely to a $j_L=1$ $\mathrm{SU}(2)_L$ triplet (`a_frac_cov = 0.569944` vs. `0.569939`, `7.1e-6`).

5. **Core Zero-FD Oracles & Real-Slice $\mathrm{SU}(1,1|1)$ / Off-BPS Sweeps (`p4_00`–`p4_05`):**
   - Exact horizon-factored $\Delta_r(w)$ and Cholesky ADM lapse (`cclp5d_core.py`); non-BPS Einstein `2.90e-15`, Maxwell–CS `3.72e-17`; BPS unequal-spin Killing-spinor nullity `1` (`6.79e-16` Lor / `6.58e-16` Euc); $\mathcal{O}_{20}$ AD linearization `5.50e-13`–`7.48e-13`; $\mathcal{D}_{\mathrm{RS}}$ Bianchi `3.90e-12` / intertwining `7.83e-13`; off-BPS charge detuning lifting $|\lambda_{+3/2}| \approx \sqrt{\lambda_0^2 + (\gamma\delta q)^2}$ ($\gamma \approx 0.96$).

## Quick Verification

Requires Python 3.10+ with `numpy`, `scipy`, and `matplotlib`.

```bash
bash reproduce_all.sh --verify-fast
```

Runs all 12 verification gates (`5D-00`–`5D-11`) in read-only `--no-write` mode (~25–30 min single-core with `OMP_NUM_THREADS=1`, using `--fast` live subsets for `5D-08`, `5D-09`, `5D-11`), cross-verifies all archived `data/gate_5d05..11*.json` files (including direct `p4_10` vs. `p4_11` analytic-to-1D-ODE assertions), and checks every tracked file against `MANIFEST_SHA256.txt`.

Pass `--full` to recompute every sweep, deep audit, and figure panel from scratch:

```bash
bash reproduce_all.sh --full
```

## Repository Layout

- `paper/` — Publication manuscript (`paper.tex`, `references.bib`, compiled `kerr_ads5_116bps_paper4_2026.pdf`, and 300-DPI `fig_p4_5d_116bps_discovery.png`).
- `src/` — Self-contained zero-FD 5D CCLP core (`cclp5d_core.py`), core oracles & 2D solvers (`p4_00`–`p4_05`), 4-panel figure script (`p4_06`), complexified SUSY / $\mathrm{SU}(2)_L$ audit (`p4_07`), DeWitt $R_\xi$ & $\mathcal{PT}$-EP falsification (`p4_08`), complexified SUSY pairing & linearized $S_{\epsilon_-}$ (`p4_09`), zero-parameter BHIT/NHEG analytic slopes (`p4_10`), independent zero-shared-code 1D ODE benchmarks (`p4_11`), and 12-gate verifier (`verify_all_paper4.py`).
- `data/` — Archived JSON datasets for Gates `5D-00`, `5D-01`, `5D-03`, `5D-05`, `5D-06`, `5D-07`, `5D-08`, `5D-09`, `5D-10`, and `5D-11`.
- `figures/` — 4-panel publication figure (`fig_p4_5d_116bps_discovery.png`).
- `MANIFEST_SHA256.txt` — Cryptographic SHA-256 hashes of all tracked release files.
