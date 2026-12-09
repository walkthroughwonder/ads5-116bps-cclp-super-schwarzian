# Full-Spacetime 2D $(r,\theta)$ One-Loop Quantum Gravity, Spin-3/2 Gravitino Zero Modes, and Asymptotic $\mathcal{PT}$-Exceptional Points on 5D Rotating 1/16-BPS AdS₅ CCLP Black Holes

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Standalone, zero-finite-difference (`ComplexDual` / `ComplexJet2`) 2D $(r,\theta)$ 20-component Einstein–Maxwell–Chern–Simons ($\mathcal{O}_{20}$) and 20-component spin-3/2 Rarita–Schwinger gravitino ($\mathcal{D}_{\mathrm{RS}}$) spectral solvers, archived datasets, publication manuscript, and 8-gate verification suite on rotating charged five-dimensional Chong–Cvetič–Lü–Pope (CCLP) $\mathrm{AdS}_5$ black holes with unequal angular momenta ($a \neq b$) in minimal 5D $\mathcal{N}=2$ gauged supergravity.

Solutions on the BPS locus preserve 2 of 8 real supercharges (1/4-BPS in minimal 5D $\mathcal{N}=2$ gauged supergravity), lifting consistently to 1/16-BPS black holes (2 of 32 real supercharges) in 10D Type IIB supergravity on $\mathrm{AdS}_5 \times S^5$ (truncating the $S^5$ $\mathrm{SO}(6)_R$ scalar/KK gauge sector). This repository extends our companion 4D rotating black-hole spectral series: Paper I ([`10.5281/zenodo.24717016`](https://doi.org/10.5281/zenodo.24717016)), Paper II ([`10.5281/zenodo.24738198`](https://doi.org/10.5281/zenodo.24738198)), and Paper III ([`10.5281/zenodo.24760109`](https://doi.org/10.5281/zenodo.24760109)).

> **Epistemic Scope & AI Disclosure:** Computational architecture, symbolic/numerical implementation, and verification were assisted by Google Gemini. Passing `bash reproduce_all.sh --verify-fast` confirms internal mathematical and numerical self-consistency and reproducibility of all archived outputs, not peer-reviewed proof of new physical theorems; all code and data are released under the MIT license for independent inspection and critique.

## Summary of Audited Numerical Results (Gates 5D-00 – 5D-07)

All numbers below match `data/gate_5d00..07*.json` and `paper/paper.tex` directly.

1. **Horizon-Factored Zero-FD 5D Oracles (`p4_00`, `p4_01`, `p4_03`):**
   - Exact factoring of $\Delta_r(w)$ around $w = r^2 - r_+^2 = u(2r_+ + u)$ and the ADM Cholesky lapse $g_{00,\mathrm{adm}} \propto \det G_{034} \propto \Delta_r$ (`src/cclp5d_core.py`) removes near-horizon `float64` cancellation down to $u = r - r_+ \sim 10^{-10}$ (scalar curvature $R = -23.958085$ stable to $10+$ digits at $T_H = 4\times 10^{-4}$).
   - **Gate 5D-00:** $\mathrm{AdS}_5$ Einstein residual `3.55e-15`, max Killing-spinor singular value `1.08e-15`; non-BPS unequal-spin `(a=0.20, b=0.35, q=0.45, m=1.60)` Einstein `2.90e-15`, Maxwell–CS `3.72e-17` (both Lorentzian and Euclidean); unequal-spin BPS `(0.20, 0.35)` Killing-spinor nullity `1` (`6.79e-16` Lorentzian / `6.58e-16` Euclidean, second singular value `8.13e-02`); equal-spin BPS `(0.25, 0.25)` `5.19e-16`; off-SUSY `dq = +0.05` `8.27e-03`.
   - **Gate 5D-01 (`N=30`):** 20-component bosonic $\mathcal{O}_{20}$ coordinate AD linearization `rel_Ric = 5.50e-13` (Lor) / `7.48e-13` (Euc), `rel_MaxCS = 2.91e-13` (Lor) / `2.11e-13` (Euc); $K_6$ ghost intertwining `7.79e-11` (Lor) / `7.81e-11` (Euc) interior (`2.49e-09` full).
   - **Gate 5D-03 (`N=28`):** 20-component gravitino $\mathcal{D}_{\mathrm{RS}}$ local-SUSY Bianchi `3.90e-12` (Lor) / `3.88e-12` (Euc) and $\mathcal{D}_{1/2}$ ghost intertwining `7.83e-13` (Lor) / `7.81e-13` (Euc).

2. **2D $(r,\theta)$ $\mathrm{SU}(1,1|1)$ Super-Schwarzian Multiplet on Unequal-Spin CCLP (`p4_02`, `p4_04`, `p4_05`):**
   - Primary unequal-spin benchmark `(a=0.20, b=0.35, g=1, r_* = 0.787401, q_* = 0.891)` across $T_H \in \{3\times 10^{-3}, 1.5\times 10^{-3}, 8\times 10^{-4}, 4\times 10^{-4}\}$ using Polar Frobenius-BC discretization `(44, 10, sigma_r=2e-7, r_max=36)` for $\mathcal{O}_{20}$ and horizon-regular gauge $A_\tau \to A_\tau - (A\cdot V_E)|_{r_+}$ `(28, 8, c=0.02, r_max=10)` for $\mathcal{D}_{\mathrm{RS}}$:
     - $\mathrm{SL}(2,\mathbb{R})$ tensor ($n_\tau = 2$): $\lambda_2^{\mathrm{ten}}/T_H = 43.43 \to 43.75$ (log-log exponent $\alpha = 0.9962$).
     - $U(1)_R$ vector ($n_\tau = 1$): $\lambda_1^{\mathrm{vec}}/T_H = 30.45 \to 31.35$ ($\alpha = 0.9860$); $n_\tau = 2$ vector $58.80 \to 61.12\,T_H$ ($\alpha = 0.9808$).
     - Chirally locked $(m_\phi, m_\psi) = (+1/2, +1/2)$ gravitino ($|n_\tau| \ge 3/2$): $|\lambda_{+3/2}| = 7.893\,T_H$ ($\alpha = 1.0000$), $|\lambda_{+5/2}| = 13.155\,T_H$ ($\alpha = 1.0000$), $|\lambda_{+7/2}| = 18.416\,T_H$; worst-case $\Gamma$-trace norm fraction `1.305e-5` (at $T_H = 3\times 10^{-3}$), $\pm n_\tau$ conjugate pairing $\le 2.583\times 10^{-13}$ (at $T_H = 1.5\times 10^{-3}$), spin-1/2 ghost $\mathcal{D}_{1/2} \ge 2.2589$, $n_\tau = +1/2$ gapped at `1.179–1.191`, and fixed-$q_R$ opposite-chirality $(-1/2, -1/2)$ gapped at `0.550–0.630`.
   - 3-grid bosonic convergence at $T_H = 10^{-3}, r_{\max} = 36$ across `(40,10,5e-7) -> (44,10,2e-7) -> (48,12,2e-7)`: `n1_m0 = 0.03118 -> 0.03120 -> 0.03125`, `n2_ten = 0.04377 -> 0.04367 -> 0.04365`; gravitino convergence `(26,8,c=0.02,rm=10) -> (34,10,c=0.008,rm=12)`: `7.89314 -> 7.89169` (`gtr = 2.34e-6 -> 2.15e-6`).
   - Within the $\mathrm{SU}(1,1|1)$ super-Schwarzian multiplet, the $\ln T_H$ coefficients cancel: $+3/2 + 1/2 - 2 = 0$.

3. **Off-BPS SUSY-Breaking Gravitino Lifting (`p4_05`):**
   - Detuning $q = q^* - \delta q$ at fixed $T_H = 10^{-3}$ across $\delta q \in [0, 3\times 10^{-2}]$ leaves the $n_\tau = 2$ bosonic tensor smooth (`0.04369 -> 0.04416`, `1.1%` drift) while lifting the $+3/2$ gravitino along $|\lambda_{+3/2}| \approx \sqrt{\lambda_0^2 + (\gamma\,\delta q)^2}$ ($\gamma \approx 0.96$, reaching `1.233e-2` at $\delta q = 10^{-2}$ and `2.991e-2` at $\delta q = 3\times 10^{-2}$).

4. **Full Unprojected $\mathcal{O}_{20}$ Throat Spectrum, $\mathrm{SU}(2)_L$ Triplet, and Complexified SUSY Saddle (`p4_07`):**
   - On fixed-$q=q^*$ unequal-spin CCLP at $n_\tau = 1$, four additional converged throat-localized ($s = -1$) modes shrink sublinearly with $T_H$: positive real $m_1$ (`0.806 -> 0.371`, $\alpha = 0.3852$), complex pair $m_{2,3}$ (`0.731±1.047j -> 0.163±0.520j`), and CS-shifted negative real $m_4$ (`-0.999` at $8\times 10^{-4}$ to `-0.598` at $4\times 10^{-4}$).
   - **Gauge-parameter sweep ($\xi_{\mathrm{GF}} \in [0.4, 2.5]$, $6.25\times$ variation in the gauge-fixing weight $\xi_{\mathrm{GF}}$):** relative shifts `0.72%` ($m_0$), `1.77%` ($m_1$), `0.32%` ($m_{2,3}$), and `6.95%` ($m_4$), confirming physical non-gauge status.
   - **Exact covariant $\mathrm{SU}(2)_L$ triplet (`a=b=0.25, T_H=1e-3, r_max=12`):** `(0,0)` eigenvalue `0.33170 + 0.77937j` (`a_frac_cov = 0.569944`) matches `(1,-1)` eigenvalue `0.33169 + 0.77937j` (`a_frac_cov = 0.569939`, relative difference `7.1e-6`) using the exact $\sqrt{|g|}(h_{ab}h^{ab} + a_c a^c)$ norm (with factor of 2 on off-diagonal $h_{ab}$).
   - **Complexified finite-$T_H$ supersymmetric saddle (`T_H = 1e-3`):** `r_+ = 0.78786420 - 0.00091257j`, `q = 0.89099661 - 0.00280202j`, `m = 1.38104475 - 0.00434313j` satisfies Einstein EOM to `5.77e-15`, Killing-spinor integrability to `2.66e-15`, and holonomy twist $\beta(\Omega_1 + \Omega_2 - 2\Phi_{\mathrm{BHIT}} + 1)/(2\pi \mathrm{i}) = 1.000000$, exhibiting the same unprojected $\mathcal{O}_{20}$ throat spectrum and illustrating the role of the mixed ensemble of Boruch–Heydeman–Iliesiu–Turiaci.

5. **Asymptotic $r_{\max} \to \infty$ 5D Re-Entrant $\mathcal{PT}$-EP Bubble (`n_tau = 3`, `p4_05` & `p4_06`):**
   - Tracking the $n_\tau = 3$ tensor–vector collision across $r_{\max} = 12 \to 20 \to 36 \to 64 \to 96$ removes the $O(1/r_{\max})$ Maxwell continuum-edge ($\lambda_{\mathrm{cont}} = 1$) Dirichlet box shift: peak moves smoothly from `T_H = 0.0140` (`0.88917 ± 0.00931j`, `rm=12`) to `T_H = 0.0120` (`0.76510 ± 0.00667j`, `rm=64`) and `T_H = 0.0119` (`0.75902 ± 0.00655j`, `rm=96`), extrapolating to $T_H \approx 0.0117\text{--}0.0118$, $\lambda \approx 0.75 \pm 0.0064\mathrm{i}$.
   - 3-grid refinement at `r_max = 64, T_H = 0.0120`: `(42,10,5e-6) -> (46,10,2e-6) -> (50,12,1e-6)` gives `0.76536 -> 0.76510 -> 0.76525 ± 0.00668j` (spread `< 3.5e-4`), with clean real gaps outside the bubble at `T_H = 0.0097` (`0.0427`) and `T_H = 0.0140` (`0.0482`) and full eigenvector identity swap (`a_frac`: `0.07 -> 0.40 -> 0.54` vs. `0.66 -> 0.07 -> 0.03`).

## Quick Verification

Requires Python 3.10+ with `numpy`, `scipy`, and `matplotlib`.

```bash
bash reproduce_all.sh --verify-fast
```

Runs Gates `5D-00`, `5D-01`, `5D-03`, and `5D-07` live (in read-only `--no-write` mode on tracked JSONs), executes live factored-$\Delta_r$ bosonic `sigma_r`/grid convergence checks (`T_H = 1e-3, r_max = 36`), live asymptotic `r_max = 64` $n_\tau = 3$ $\mathcal{PT}$-EP bubble checks (`T_H = 0.0097, 0.0120, 0.0140`), and live $\mathcal{D}_{\mathrm{RS}}$ zero-mode / chirality-gap checks, cross-verifies archived `gate_5d05_summary.json` and `gate_5d07_summary.json`, and checks every file against `MANIFEST_SHA256.txt` (measured runtime: ~6 minutes on a single CPU core with `OMP_NUM_THREADS=1`).

Pass `--full` to recompute every sweep, zoom, and figure panel from scratch:

```bash
bash reproduce_all.sh --full
```

## Repository Layout

- `paper/` — 11-page manuscript (`paper.tex`, `references.bib`, compiled `kerr_ads5_116bps_paper4_2026.pdf`, and 300-DPI `fig_p4_5d_116bps_discovery.png`).
- `src/` — Self-contained zero-FD 5D CCLP geometry and `ComplexDual`/`ComplexJet2` core (`cclp5d_core.py`), operator oracles (`p4_00`, `p4_01`, `p4_03`), 2D spectral solvers (`p4_02`, `p4_04`), sweeps and figure renderer (`p4_05`, `p4_06`), complexified SUSY / $\xi_{\mathrm{GF}}$ / covariant $\mathrm{SU}(2)_L$ audit (`p4_07`), and master verifier (`verify_all_paper4.py`).
- `data/` — Archived JSON datasets for Gates `5D-00`, `5D-01`, `5D-03`, `5D-05`, `5D-06`, and `5D-07`.
- `figures/` — 4-panel publication discovery figure (`fig_p4_5d_116bps_discovery.png`).
- `MANIFEST_SHA256.txt` — Cryptographic SHA-256 hashes of all tracked release files.
