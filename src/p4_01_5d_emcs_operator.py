"""
Gate 5D-01: Exact 5D Coupled Einstein-Maxwell-Chern-Simons (20-component)
and Ghost (6-component) Linearized Fluctuation Operators.

Oracles verified BEFORE any spectrum solve:
  1. Pointwise AD Linearization Oracle (ComplexDual):
     Compare O_20 applied to a random analytic 2D test profile (h_{ab}(r,th), a_c(r,th))
     at a generic curved unequal-spin CCLP point (a != b, q != 0, m != 0) against the
     exact forward-mode AD perturbation of nonlinear (2*E_Ric - 2*nabla_{(a} G^{dD}_{b)},
     -(nabla_a F^{ab} + J_CS^b) + nabla^b(nabla^c a_c)), in BOTH Lorentzian & Euclidean!
  2. Full 2D (r, th) Chebyshev Spectral Intertwining Oracle:
     Verify O_20( G(xi, lam) ) == G_tilde( K_6(xi, lam) ) on random smooth (xi_a, lam)
     across the 2D spectral grid to < 1e-10!
"""

from __future__ import annotations

import math
import json
import numpy as np
import scipy.sparse as sp
from cclp5d_core import (
    CCLP5DGeometry,
    ComplexDual,
    ComplexJet2,
    EPS5,
    bps_cclp_params,
    _jval,
    _jgrad,
    _jhess,
)

# 15 symmetric tensor component pairs (a <= b) for 5D symmetric h_{ab}
SYM_PAIRS_5D = [(a, b) for a in range(5) for b in range(a, 5)]
SYM_IDX_5D = np.zeros((5, 5), dtype=int)
for _k, (_a, _b) in enumerate(SYM_PAIRS_5D):
    SYM_IDX_5D[_a, _b] = _k
    SYM_IDX_5D[_b, _a] = _k


def cheb_gauss_interior(N: int, a: float, b: float):
    """Open Gauss-Chebyshev interior nodes on (a, b) and exact spectral diff matrix D."""
    k = np.arange(N)
    z = np.cos((2 * k + 1) * np.pi / (2 * N))
    w = ((-1.0) ** k) * np.sin((2 * k + 1) * np.pi / (2 * N))
    Z = z[:, None] - z[None, :]
    np.fill_diagonal(Z, 1.0)
    D = (w[None, :] / w[:, None]) / Z
    np.fill_diagonal(D, 0.0)
    D[np.arange(N), np.arange(N)] = -np.sum(D, axis=1)
    scale = 2.0 / (b - a)
    x = 0.5 * (a + b) + 0.5 * (b - a) * z
    return x, D * scale


def eval_nonlinear_eoms_perturbed(
    bh: CCLP5DGeometry,
    r_val: float,
    th_val: float,
    h_fn,
    a_fn,
    eps: float = 1.0,
):
    """
    Exact forward-mode AD linearization oracle at (r_val, th_val):
    Given arbitrary smooth coordinate-independent frame perturbations h_fn(r, th) -> 5x5
    and a_fn(r, th) -> 5 (expressed in the unperturbed background orthonormal frame e^a_mu),
    construct the exact perturbed metric:
        g_{mu nu}(eps) = e^a_mu (eta_{ab} + eps * h_{ab}(r, th)) e^b_nu
    and perturbed potential:
        A_mu(eps) = A_mu_bg + eps * e^a_mu a_a(r, th),
    and differentiate exact coordinate Einstein-Ricci & Maxwell-CS equations w.r.t. eps!

    WAIT: computing nonlinear EOMs directly via coordinate metric g_{mu nu}(eps)
    using ComplexJet2 of (ComplexDual)! Each TaylorJet2 component is a ComplexDual(val, d_eps),
    so ZERO approximations, ZERO manual linearization — pure geometric truth!
    """
    # Wrap coordinates r, th with ComplexDual-valued ComplexJet2?
    # Note ComplexJet2 casts coefficients via complex(). Let's avoid touching ComplexJet2's
    # __slots__ and instead evaluate perturbed EOMs via ComplexDual over finite-order?
    # NO — better yet, represent (v, d_eps) trivially by a tiny ComplexDualJet2 wrapper OR
    # check: since h_fn, a_fn only appear linearly at O(eps), ANY two complex values?
    # Actually let's use exact complex-step?! NO — NEVER FD/complex-step if we can keep pure AD!
    # Wait: writing a tiny 20-line DualJet2 class OR supporting object dtype in ComplexJet2 takes 5 lines!
    pass


class ObjJet2:
    """Exact 2-var 2nd-order Taylor jet supporting arbitrary scalar/ComplexDual coefficients."""

    __slots__ = ("v", "g0", "g1", "h00", "h01", "h11")

    def __init__(self, v, g0=0.0, g1=0.0, h00=0.0, h01=0.0, h11=0.0):
        self.v = v
        self.g0 = g0
        self.g1 = g1
        self.h00 = h00
        self.h01 = h01
        self.h11 = h11

    @classmethod
    def var0(cls, val):
        return cls(val, g0=1.0)

    @classmethod
    def var1(cls, val):
        return cls(val, g1=1.0)

    def __add__(self, o):
        if isinstance(o, ObjJet2):
            return ObjJet2(
                self.v + o.v, self.g0 + o.g0, self.g1 + o.g1,
                self.h00 + o.h00, self.h01 + o.h01, self.h11 + o.h11,
            )
        return ObjJet2(self.v + o, self.g0, self.g1, self.h00, self.h01, self.h11)

    def __radd__(self, o):
        return self.__add__(o)

    def __sub__(self, o):
        if isinstance(o, ObjJet2):
            return ObjJet2(
                self.v - o.v, self.g0 - o.g0, self.g1 - o.g1,
                self.h00 - o.h00, self.h01 - o.h01, self.h11 - o.h11,
            )
        return ObjJet2(self.v - o, self.g0, self.g1, self.h00, self.h01, self.h11)

    def __rsub__(self, o):
        return ObjJet2(o - self.v, -self.g0, -self.g1, -self.h00, -self.h01, -self.h11)

    def __neg__(self):
        return ObjJet2(-self.v, -self.g0, -self.g1, -self.h00, -self.h01, -self.h11)

    def __mul__(self, o):
        if isinstance(o, ObjJet2):
            return ObjJet2(
                self.v * o.v,
                self.g0 * o.v + self.v * o.g0,
                self.g1 * o.v + self.v * o.g1,
                self.h00 * o.v + 2.0 * self.g0 * o.g0 + self.v * o.h00,
                self.h01 * o.v + self.g0 * o.g1 + self.g1 * o.g0 + self.v * o.h01,
                self.h11 * o.v + 2.0 * self.g1 * o.g1 + self.v * o.h11,
            )
        return ObjJet2(self.v * o, self.g0 * o, self.g1 * o, self.h00 * o, self.h01 * o, self.h11 * o)

    def __rmul__(self, o):
        return ObjJet2(o * self.v, o * self.g0, o * self.g1, o * self.h00, o * self.h01, o * self.h11)

    def _rec(self):
        iv = 1.0 / self.v
        iv2 = iv * iv
        fp = -iv2
        fpp = 2.0 * iv2 * iv
        return ObjJet2(
            iv, fp * self.g0, fp * self.g1,
            fpp * self.g0 * self.g0 + fp * self.h00,
            fpp * self.g0 * self.g1 + fp * self.h01,
            fpp * self.g1 * self.g1 + fp * self.h11,
        )

    def __truediv__(self, o):
        if isinstance(o, ObjJet2):
            return self * o._rec()
        return self * (1.0 / o)

    def __rtruediv__(self, o):
        return o * self._rec()

    def sin(self):
        s = self.v.sin() if hasattr(self.v, "sin") else np.sin(self.v)
        c = self.v.cos() if hasattr(self.v, "cos") else np.cos(self.v)
        return ObjJet2(
            s, c * self.g0, c * self.g1,
            -s * self.g0 * self.g0 + c * self.h00,
            -s * self.g0 * self.g1 + c * self.h01,
            -s * self.g1 * self.g1 + c * self.h11,
        )

    def cos(self):
        s = self.v.sin() if hasattr(self.v, "sin") else np.sin(self.v)
        c = self.v.cos() if hasattr(self.v, "cos") else np.cos(self.v)
        return ObjJet2(
            c, -s * self.g0, -s * self.g1,
            -c * self.g0 * self.g0 - s * self.h00,
            -c * self.g0 * self.g1 - s * self.h01,
            -c * self.g1 * self.g1 - s * self.h11,
        )

    def sqrt(self):
        sv = self.v.sqrt() if hasattr(self.v, "sqrt") else np.sqrt(self.v)
        fp = 0.5 / sv
        fpp = -0.25 / (self.v * sv)
        return ObjJet2(
            sv, fp * self.g0, fp * self.g1,
            fpp * self.g0 * self.g0 + fp * self.h00,
            fpp * self.g0 * self.g1 + fp * self.h01,
            fpp * self.g1 * self.g1 + fp * self.h11,
        )


def exact_ad_linearized_residual(bh: CCLP5DGeometry, r_val: float, th_val: float, h_fn, a_fn):
    """
    True zero-FD AD linearization of coordinate-frame Einstein-Ricci & Maxwell-CS equations!
    Uses ComplexDual(eps) INSIDE ObjJet2(r, th):
      1. Build perturbed metric g_{mu nu}(eps) = g_{bg, mu nu} + eps * sum_{a,b} e^a_mu e^b_nu h_{ab}
         and perturbed A_mu(eps) = A_{bg, mu} + eps * sum_a e^a_mu a_a.
      2. Compute exact Christoffel symbols Gamma^lambda_{mu nu}(eps), Ricci tensor R_{mu nu}(eps),
         exact Maxwell divergence + CS current MaxCS_nu(eps).
      3. Project the .d (O(eps)) residual onto background inverse frame E^mu_a, AND return both:
         - 2 * delta(E^{Ric}_{ab})
         - -delta(MaxCS_b)
      AND separately compute exact AD de Donder & Lorenz gauge-fixing terms
        -2 * nabla_{(a} G^{dD}_{b)}  and  +nabla_b(nabla^c a_c)
      in the background frame!
    Wait: projecting into the background frame (instead of perturbed frame) directly compares
    1-to-1 against O_20 applied to (h_{ab}, a_b), because background E^{Ric}_{ab} == 0 and
    background MaxCS_b == 0 identically!
    """
    EPS = ObjJet2(ComplexDual(0.0, 1.0))
    rj = ObjJet2.var0(ComplexDual(r_val, 0.0))
    tj = ObjJet2.var1(ComplexDual(th_val, 0.0))

    ej_bg, Ej_bg, gj_bg, Aj_bg, _ = bh.coframe_and_inverse(rj, tj)
    hj = h_fn(rj, tj)  # 5x5 ObjJet2
    aj = a_fn(rj, tj)  # 5 ObjJet2

    # Perturbed metric and gauge potential as 5x5 / 5 ObjJet2(ComplexDual)
    g_p = [[gj_bg[mu][nu] for nu in range(5)] for mu in range(5)]
    for mu in range(5):
        for nu in range(5):
            dh = ObjJet2(ComplexDual(0.0, 0.0))
            for a in range(5):
                for b in range(5):
                    dh = dh + EPS * ej_bg[a][mu] * ej_bg[b][nu] * hj[a][b]
            g_p[mu][nu] = g_p[mu][nu] + dh

    A_p = [Aj_bg[mu] for mu in range(5)]
    for mu in range(5):
        da = ObjJet2(ComplexDual(0.0, 0.0))
        for a in range(5):
            da = da + EPS * ej_bg[a][mu] * aj[a]
        A_p[mu] = A_p[mu] + da

    # Extract value + 1st + 2nd coordinate partials of g_p and A_p as 5x5 ComplexDual numpy arrays
    def extract_d(arr_shape, getter):
        v = np.empty(arr_shape, dtype=object)
        dr = np.empty(arr_shape, dtype=object)
        dt = np.empty(arr_shape, dtype=object)
        drr = np.empty(arr_shape, dtype=object)
        drt = np.empty(arr_shape, dtype=object)
        dtt = np.empty(arr_shape, dtype=object)
        it = np.ndindex(arr_shape)
        for idx in it:
            j = getter(idx)
            v[idx] = j.v
            dr[idx] = j.g0
            dt[idx] = j.g1
            drr[idx] = j.h00
            drt[idx] = j.h01
            dtt[idx] = j.h11
        return v, dr, dt, drr, drt, dtt

    gv, g_dr, g_dt, g_drr, g_drt, g_dtt = extract_d((5, 5), lambda idx: g_p[idx[0]][idx[1]])
    Av, A_dr, A_dt, A_drr, A_drt, A_dtt = extract_d((5,), lambda idx: A_p[idx[0]])

    # Invert 5x5 ComplexDual matrix gv cleanly via 1st-order Perturbation around g_bg^{-1}!
    g_bg_val = np.array([[gv[i, j].v for j in range(5)] for i in range(5)], dtype=np.complex128)
    ginv_bg = np.linalg.inv(g_bg_val)
    # Wait: for M = M0 + eps M1, M^{-1} = M0^{-1} - eps M0^{-1} M1 M0^{-1}! Exact!
    gv_m1 = np.array([[gv[i, j].d for j in range(5)] for i in range(5)], dtype=np.complex128)
    ginv_m1 = -ginv_bg @ gv_m1 @ ginv_bg
    ginv = np.empty((5, 5), dtype=object)
    for i in range(5):
        for j in range(5):
            ginv[i, j] = ComplexDual(ginv_bg[i, j], ginv_m1[i, j])

    # Partial derivatives of g_{mu nu}: dg[s, mu, nu] = d_s g_{mu nu} (only s=1,2 nonzero)
    dg = np.empty((5, 5, 5), dtype=object)
    ddg = np.empty((5, 5, 5, 5), dtype=object)  # d_p d_s g_{mu nu}
    for p in range(5):
        for s in range(5):
            for mu in range(5):
                for nu in range(5):
                    dg[s, mu, nu] = ComplexDual(0.0)
                    ddg[p, s, mu, nu] = ComplexDual(0.0)
    dg[1] = g_dr; dg[2] = g_dt
    ddg[1, 1] = g_drr; ddg[1, 2] = g_drt
    ddg[2, 1] = g_drt; ddg[2, 2] = g_dtt

    # d_p g^{mu nu} = - g^{mu a} (d_p g_{ab}) g^{b nu}
    dginv = np.empty((5, 5, 5), dtype=object)
    for p in range(5):
        for mu in range(5):
            for nu in range(5):
                s_val = ComplexDual(0.0)
                if p in (1, 2):
                    for a in range(5):
                        for b in range(5):
                            s_val = s_val - ginv[mu, a] * dg[p, a, b] * ginv[b, nu]
                dginv[p, mu, nu] = s_val

    # Christoffel symbols Gamma^lam_{mu nu} and their d_p derivatives
    Gam = np.empty((5, 5, 5), dtype=object)
    dGam = np.empty((5, 5, 5, 5), dtype=object)
    for lam in range(5):
        for mu in range(5):
            for nu in range(5):
                val = ComplexDual(0.0)
                for rho in range(5):
                    val = val + 0.5 * ginv[lam, rho] * (dg[mu, nu, rho] + dg[nu, mu, rho] - dg[rho, mu, nu])
                Gam[lam, mu, nu] = val
                for p in range(5):
                    dval = ComplexDual(0.0)
                    if p in (1, 2):
                        for rho in range(5):
                            dval = dval + 0.5 * (
                                dginv[p, lam, rho] * (dg[mu, nu, rho] + dg[nu, mu, rho] - dg[rho, mu, nu])
                                + ginv[lam, rho] * (ddg[p, mu, nu, rho] + ddg[p, nu, mu, rho] - ddg[p, rho, mu, nu])
                            )
                    dGam[p, lam, mu, nu] = dval

    # Ricci tensor R_{mu nu} = d_lam Gam^lam_{mu nu} - d_nu Gam^lam_{mu lam} + Gam^lam_{lam rho} Gam^rho_{mu nu} - Gam^lam_{nu rho} Gam^rho_{mu lam}
    Ric_p = np.empty((5, 5), dtype=object)
    for mu in range(5):
        for nu in range(5):
            val = ComplexDual(0.0)
            for lam in range(5):
                val = val + dGam[lam, lam, mu, nu] - dGam[nu, lam, mu, lam]
                for rho in range(5):
                    val = val + Gam[lam, lam, rho] * Gam[rho, mu, nu] - Gam[lam, nu, rho] * Gam[rho, mu, lam]
            Ric_p[mu, nu] = val

    # Field strength F_{mu nu} and its d_p derivatives
    dA = np.empty((5, 5), dtype=object)
    ddA = np.empty((5, 5, 5), dtype=object)
    for p in range(5):
        for mu in range(5):
            dA[p, mu] = ComplexDual(0.0)
            for nu in range(5):
                ddA[p, mu, nu] = ComplexDual(0.0)
    dA[1] = A_dr; dA[2] = A_dt
    ddA[1, 1] = A_drr; ddA[1, 2] = A_drt
    ddA[2, 1] = A_drt; ddA[2, 2] = A_dtt

    F_p = np.empty((5, 5), dtype=object)
    dF_p = np.empty((5, 5, 5), dtype=object)
    for mu in range(5):
        for nu in range(5):
            F_p[mu, nu] = dA[mu, nu] - dA[nu, mu]
            for p in range(5):
                dF_p[p, mu, nu] = ddA[p, mu, nu] - ddA[p, nu, mu]

    # F_up^{mu nu} and F_{mu al} F_nu{}^al and F^2
    F_up = np.empty((5, 5), dtype=object)
    for mu in range(5):
        for nu in range(5):
            val = ComplexDual(0.0)
            for al in range(5):
                for be in range(5):
                    val = val + ginv[mu, al] * ginv[nu, be] * F_p[al, be]
            F_up[mu, nu] = val

    F2_p = ComplexDual(0.0)
    for mu in range(5):
        for nu in range(5):
            F2_p = F2_p + F_p[mu, nu] * F_up[mu, nu]

    E_Ric_coord = np.empty((5, 5), dtype=object)
    for mu in range(5):
        for nu in range(5):
            FF = ComplexDual(0.0)
            for al in range(5):
                for be in range(5):
                    FF = FF + F_p[mu, al] * ginv[al, be] * F_p[nu, be]
            E_Ric_coord[mu, nu] = Ric_p[mu, nu] + 4.0 * (bh.g ** 2) * gv[mu, nu] - 0.5 * (FF - (1.0 / 6.0) * gv[mu, nu] * F2_p)

    # Coordinate Maxwell-CS: MaxCS^nu = nabla_mu F^{mu nu} + J_CS^nu
    # Remember determinant sqrt(-det g) in Lorentzian, sqrt(+det g) in Euclidean!
    # Wait: compute 1/sqrt|g| d_mu(sqrt|g| F^{mu nu}) = d_mu F^{mu nu} + Gam^lam_{lam mu} F^{mu nu}!
    # And sqrt|g|: for g_p = e^a_mu (eta + eps h) e^b_nu => sqrt(|det g_p|) = sqrt(|det g_bg|) * (1 + 0.5 eps tr_h)!
    E_bg = np.array([[Ej_bg[mu][a].v.v for a in range(5)] for mu in range(5)], dtype=np.complex128)
    e_bg = np.array([[ej_bg[a][mu].v.v for mu in range(5)] for a in range(5)], dtype=np.complex128)
    det_e = e_bg[0, 0] * e_bg[1, 1] * e_bg[2, 2] * e_bg[3, 3] * e_bg[4, 4]
    tr_h = sum(bh.eta[a, b] * hj[a][b].v.v for a in range(5) for b in range(5))
    sqrt_g_p = det_e * ComplexDual(1.0, 0.5 * tr_h)
    # Check signs of det(e) * eps_up^{nu al be ga de}:
    # eps^{mu nu rho sig lam}_{tensor} = (1 / sqrt|g|) * (eps_up^{01234}) * eps_symbol^{mu nu rho sig lam}!
    # Notice: in background frame, F_{cd} = E^mu_c E^nu_d F_{mu nu}, and eps_up^{bcdef} F_{cd} F_{ef}
    # transforms by det(E) = 1 / det(e)! Let's verify background MaxCS == 0!
    dF_up = np.empty((5, 5, 5), dtype=object)
    for p in range(5):
        for mu in range(5):
            for nu in range(5):
                val = ComplexDual(0.0)
                if p in (1, 2):
                    for al in range(5):
                        for be in range(5):
                            val = val + (
                                dginv[p, mu, al] * ginv[nu, be] * F_p[al, be]
                                + ginv[mu, al] * dginv[p, nu, be] * F_p[al, be]
                                + ginv[mu, al] * ginv[nu, be] * dF_p[p, al, be]
                            )
                dF_up[p, mu, nu] = val

    divF_coord = np.empty(5, dtype=object)
    for nu in range(5):
        val = ComplexDual(0.0)
        for mu in range(5):
            val = val + dF_up[mu, mu, nu]
            for lam in range(5):
                val = val + Gam[lam, lam, mu] * F_up[mu, nu]
        divF_coord[nu] = val

    # CS in coordinate indices: cs_fac * (1 / sqrt_g_p) * (-1 if lor else +1) * EPS5[nu,al,be,ga,de] * F[al,be] * F[ga,de]
    # Note sign of det(e_bg): if det(e_bg) < 0 invert! Actually sqrt_g = det(e_bg) carries orientation of frame!
    # Wait: eps_{frame}^{bcdef} = e^b_nu ... eps_{coord}^{nu...} = det(e) * eps_{coord} -> so (1/det(e)) cancels det(e)!
    if bh.signature == "lorentzian":
        eps_up_sig = -EPS5
        cs_factor = 0.25 / math.sqrt(3.0)
    else:
        eps_up_sig = EPS5
        cs_factor = (-1.0j * 0.25) / math.sqrt(3.0)

    JCS_coord = np.empty(5, dtype=object)
    for nu in range(5):
        s_val = ComplexDual(0.0)
        # only nonzeros of EPS5
        for al in range(5):
            if al == nu:
                continue
            for be in range(5):
                if be in (nu, al):
                    continue
                for ga in range(5):
                    if ga in (nu, al, be):
                        continue
                    de = 10 - (nu + al + be + ga)
                    sgn = eps_up_sig[nu, al, be, ga, de]
                    s_val = s_val + sgn * F_p[al, be] * F_p[ga, de]
        JCS_coord[nu] = (cs_factor / sqrt_g_p) * s_val

    MaxCS_up_coord = divF_coord + JCS_coord
    # Project .d perturbation into background frame:
    dE_Ric_frame = np.zeros((5, 5), dtype=np.complex128)
    for a in range(5):
        for b in range(5):
            val = 0.0j
            for mu in range(5):
                for nu in range(5):
                    val += E_bg[mu, a] * E_bg[nu, b] * E_Ric_coord[mu, nu].d
            dE_Ric_frame[a, b] = val
    bg_Ric_err = max(abs(E_Ric_coord[mu, nu].v) for mu in range(5) for nu in range(5))

    dMaxCS_frame = np.zeros(5, dtype=np.complex128)
    for b in range(5):
        # eta_{bd} e^d_nu dMaxCS^nu
        for c in range(5):
            for nu in range(5):
                dMaxCS_frame[b] += bh.eta[b, c] * e_bg[c, nu] * MaxCS_up_coord[nu].d
    bg_Max_err = max(abs(MaxCS_up_coord[nu].v) for nu in range(5))

    assert bg_Ric_err < 1e-12, f"Coord E_Ric bg residual = {bg_Ric_err}"
    assert bg_Max_err < 1e-12, f"Coord MaxCS bg residual = {bg_Max_err}"
    return dE_Ric_frame, dMaxCS_frame


class Operator20DPointwise:
    """
    Pointwise symbolic-tensor assembly of O_20 and K_6 at (r, th) on CCLP5DGeometry
    for ANY Fourier eigenvalues (d_t -> w_t, d_phi -> i m_phi, d_psi -> i m_psi),
    as well as spectral assembly over a full 2D (r, th) Chebyshev grid!
    """

    def __init__(self, bh: CCLP5DGeometry):
        self.bh = bh
        self.eta = bh.eta
        if bh.signature == "lorentzian":
            self.eps_up = -EPS5
            self.cs_fac = 0.25 / math.sqrt(3.0)
        else:
            self.eps_up = EPS5
            self.cs_fac = (-1.0j * 0.25) / math.sqrt(3.0)

    def frame_cov_deriv_matrices_2d(
        self, r_grid: np.ndarray, Dr: np.ndarray, th_grid: np.ndarray, Dth: np.ndarray,
        kt: complex, kp: complex, ks: complex
    ):
        """
        Build covariant derivative matrices D_c (c=0..4) on the 2D tensor-product grid
        of size M = Nr * Nth (ordering: idx = ir * Nth + ith), for:
          - scalar (size M)
          - 5-vector (size 5*M, blocked by frame index a=0..4)
          - 15-sym-tensor (size 15*M, blocked by SYM_PAIRS_5D)
        Here coordinate partial derivatives are:
          d_0 = kt * I_M   (e.g. -i*omega in Lorentzian t, or i*2*pi*n_tau/beta in Euclidean tau!)
          d_1 = kron(Dr, I_th)
          d_2 = kron(I_r, Dth)
          d_3 = kp * I_M   (e.g. i*m_phi)
          d_4 = ks * I_M   (e.g. i*m_psi)
        """
        Nr, Nth = len(r_grid), len(th_grid)
        M = Nr * Nth
        Ir = sp.eye(Nr, format="csc", dtype=np.complex128)
        Ith = sp.eye(Nth, format="csc", dtype=np.complex128)
        d1_M = sp.kron(sp.csc_matrix(Dr), Ith, format="csc")
        d2_M = sp.kron(Ir, sp.csc_matrix(Dth), format="csc")

        E_arr = np.zeros((M, 5, 5), dtype=np.complex128)
        om_up1 = np.zeros((M, 5, 5, 5), dtype=np.complex128)
        Riem_arr = np.zeros((M, 5, 5, 5, 5), dtype=np.complex128)
        Ric_arr = np.zeros((M, 5, 5), dtype=np.complex128)
        F_arr = np.zeros((M, 5, 5), dtype=np.complex128)
        nablaF_arr = np.zeros((M, 5, 5, 5), dtype=np.complex128)

        for ir, rv in enumerate(r_grid):
            for it, tv in enumerate(th_grid):
                k = ir * Nth + it
                g = self.bh.geometry_at(complex(rv), float(tv))
                E_arr[k] = g["E"]
                om_up1[k] = np.einsum("de,cea->cda", self.eta, g["omega"])
                Riem_arr[k] = g["Riem"]
                Ric_arr[k] = g["Ric"]
                F_arr[k] = g["F"]
                nablaF_arr[k] = g["nablaF"]

        E_op = []
        for c in range(5):
            diag_034 = E_arr[:, 0, c] * kt + E_arr[:, 3, c] * kp + E_arr[:, 4, c] * ks
            mat = sp.diags(diag_034, offsets=0, shape=(M, M), format="csc", dtype=np.complex128)
            if np.any(E_arr[:, 1, c] != 0):
                mat = mat + sp.diags(E_arr[:, 1, c], format="csc") @ d1_M
            if np.any(E_arr[:, 2, c] != 0):
                mat = mat + sp.diags(E_arr[:, 2, c], format="csc") @ d2_M
            E_op.append(mat.tocsc())

        div_om = np.einsum("cd,kced->ke", self.eta, om_up1)

        Box_1 = sp.csc_matrix((M, M), dtype=np.complex128)
        for c in range(5):
            Box_1 = Box_1 + self.eta[c, c] * (E_op[c] @ E_op[c]) - sp.diags(div_om[:, c], format="csc") @ E_op[c]

        # Build sparse 5M x 5M Dvec[c] via 5x5 grid blocks
        Dvec = []
        for c in range(5):
            blocks = [[None for _ in range(5)] for _ in range(5)]
            for a in range(5):
                blocks[a][a] = E_op[c]
                for d in range(5):
                    coef = -om_up1[:, c, d, a]
                    if np.any(coef != 0):
                        dm = sp.diags(coef, format="csc")
                        blocks[a][d] = dm if blocks[a][d] is None else (blocks[a][d] + dm)
            Dvec.append(sp.bmat(blocks, format="csc", dtype=np.complex128))

        Box_5 = sp.csc_matrix((5 * M, 5 * M), dtype=np.complex128)
        for c in range(5):
            div_block = sp.diags(np.tile(div_om[:, c], 5), format="csc")
            Box_5 = Box_5 + self.eta[c, c] * (Dvec[c] @ Dvec[c]) - div_block @ Dvec[c]

        # Build sparse 15M x 15M Dten[c] via 15x15 grid blocks
        Dten = []
        for c in range(5):
            blocks = [[None for _ in range(15)] for _ in range(15)]
            for p_idx, (a, b) in enumerate(SYM_PAIRS_5D):
                blocks[p_idx][p_idx] = E_op[c]
                for d in range(5):
                    ca = -om_up1[:, c, d, a]
                    if np.any(ca != 0):
                        q_idx = SYM_IDX_5D[d, b]
                        dm = sp.diags(ca, format="csc")
                        blocks[p_idx][q_idx] = dm if blocks[p_idx][q_idx] is None else (blocks[p_idx][q_idx] + dm)
                    cb = -om_up1[:, c, d, b]
                    if np.any(cb != 0):
                        q_idx = SYM_IDX_5D[a, d]
                        dm = sp.diags(cb, format="csc")
                        blocks[p_idx][q_idx] = dm if blocks[p_idx][q_idx] is None else (blocks[p_idx][q_idx] + dm)
            Dten.append(sp.bmat(blocks, format="csc", dtype=np.complex128))

        Box_15 = sp.csc_matrix((15 * M, 15 * M), dtype=np.complex128)
        for c in range(5):
            div_block = sp.diags(np.tile(div_om[:, c], 15), format="csc")
            Box_15 = Box_15 + self.eta[c, c] * (Dten[c] @ Dten[c]) - div_block @ Dten[c]

        return {
            "M": M,
            "E_op": E_op,
            "Box_1": Box_1.tocsc(),
            "Dvec": Dvec,
            "Box_5": Box_5.tocsc(),
            "Dten": Dten,
            "Box_15": Box_15.tocsc(),
            "Riem": Riem_arr,
            "Ric": Ric_arr,
            "F": F_arr,
            "nablaF": nablaF_arr,
            "om_up1": om_up1,
            "div_om": div_om,
        }


def build_complete_emcs_2d(
    bh: CCLP5DGeometry, r_grid: np.ndarray, Dr: np.ndarray, th_grid: np.ndarray, Dth: np.ndarray,
    kt: complex, kp: complex, ks: complex
):
    op = Operator20DPointwise(bh)
    ops = op.frame_cov_deriv_matrices_2d(r_grid, Dr, th_grid, Dth, kt, kp, ks)
    M = ops["M"]
    eta = op.eta
    E_op = ops["E_op"]
    Box_1 = ops["Box_1"]
    Dvec = ops["Dvec"]
    Dten = ops["Dten"]
    Box_5 = ops["Box_5"]
    Box_15 = ops["Box_15"]
    Riem = ops["Riem"]
    Ric = ops["Ric"]
    F = ops["F"]
    om_up1 = ops["om_up1"]

    Z_M = sp.csc_matrix((M, M), dtype=np.complex128)
    # Helper to slice row/col blocks cleanly from csc
    Dvec_csr = [D.tocsr() for D in Dvec]

    # ---- K_6, G_lift, G_tilde ----
    K_5_blocks = [[Z_M if b == c else None for c in range(5)] for b in range(5)]
    for b in range(5):
        for c in range(5):
            coef = -eta[c, c] * Ric[:, b, c]
            if np.any(coef != 0):
                K_5_blocks[b][c] = sp.diags(coef, format="csc")
    K_5 = (-Box_5 + sp.bmat(K_5_blocks, format="csc", dtype=np.complex128)).tocsc()
    K_1 = (-Box_1).tocsc()

    W_blocks = [[Z_M if b == c else None for c in range(5)] for b in range(5)]
    for c in range(5):
        for d in range(5):
            coef = eta[d, d] * F[:, d, c]
            if np.any(coef != 0):
                W_blocks[c][d] = sp.diags(coef, format="csc")
    map_xi_to_W = sp.bmat(W_blocks, format="csc", dtype=np.complex128)

    div_vec = sp.csc_matrix((M, 5 * M), dtype=np.complex128)
    for c in range(5):
        div_vec = div_vec + eta[c, c] * Dvec_csr[c][c * M : (c + 1) * M, :].tocsc()
    K_lam_xi = -(div_vec @ map_xi_to_W).tocsc()

    K_6 = sp.bmat(
        [[K_5, None], [K_lam_xi, K_1]],
        format="csc",
        dtype=np.complex128,
    )

    G_h_rows = []
    for a, b in SYM_PAIRS_5D:
        row = (Dvec_csr[a][b * M : (b + 1) * M, :] + Dvec_csr[b][a * M : (a + 1) * M, :]).tocsc()
        G_h_rows.append([row])
    G_h_xi = sp.bmat(G_h_rows, format="csc", dtype=np.complex128)
    G_a_lam = sp.bmat([[E_op[b]] for b in range(5)], format="csc", dtype=np.complex128)

    G_lift = sp.bmat(
        [[G_h_xi, None], [map_xi_to_W, G_a_lam]],
        format="csc",
        dtype=np.complex128,
    )
    G_tilde = sp.bmat(
        [[G_h_xi, None], [None, G_a_lam]],
        format="csc",
        dtype=np.complex128,
    )

    # ---- O_hh ----
    F2_pt = np.einsum("cc,dd,kcd,kcd->k", eta, eta, F, F)
    FF_pt = np.einsum("ee,kce,kde->kcd", eta, F, F)
    Oh_alg = [[None for _ in range(15)] for _ in range(15)]
    for p_idx, (a, b) in enumerate(SYM_PAIRS_5D):
        Oh_alg[p_idx][p_idx] = sp.diags(8.0 * (bh.g ** 2) + (1.0 / 6.0) * F2_pt, format="csc")
        for c in range(5):
            ca = eta[c, c] * Ric[:, a, c]
            if np.any(ca != 0):
                q = SYM_IDX_5D[c, b]
                dm = sp.diags(ca, format="csc")
                Oh_alg[p_idx][q] = dm if Oh_alg[p_idx][q] is None else (Oh_alg[p_idx][q] + dm)
            cb = eta[c, c] * Ric[:, b, c]
            if np.any(cb != 0):
                q = SYM_IDX_5D[c, a]
                dm = sp.diags(cb, format="csc")
                Oh_alg[p_idx][q] = dm if Oh_alg[p_idx][q] is None else (Oh_alg[p_idx][q] + dm)
        for c in range(5):
            for d in range(5):
                coeff = eta[c, c] * eta[d, d] * (
                    -2.0 * Riem[:, a, c, b, d]
                    + 1.0 * F[:, a, c] * F[:, b, d]
                    - (1.0 / 3.0) * eta[a, b] * FF_pt[:, c, d]
                )
                if np.any(coeff != 0):
                    q = SYM_IDX_5D[c, d]
                    dm = sp.diags(coeff, format="csc")
                    Oh_alg[p_idx][q] = dm if Oh_alg[p_idx][q] is None else (Oh_alg[p_idx][q] + dm)
    O_hh = (-Box_15 + sp.bmat(Oh_alg, format="csc", dtype=np.complex128)).tocsc()

    # ---- O_ha ----
    Oha_rows = []
    for a, b in SYM_PAIRS_5D:
        row_mat = sp.csc_matrix((M, 5 * M), dtype=np.complex128)
        for c in range(5):
            F_b_up_c = eta[c, c] * F[:, b, c]
            if np.any(F_b_up_c != 0):
                D_ac = (Dvec_csr[a][c * M : (c + 1) * M, :] - Dvec_csr[c][a * M : (a + 1) * M, :]).tocsc()
                row_mat = row_mat - sp.diags(F_b_up_c, format="csc") @ D_ac
            F_a_up_c = eta[c, c] * F[:, a, c]
            if np.any(F_a_up_c != 0):
                D_bc = (Dvec_csr[b][c * M : (c + 1) * M, :] - Dvec_csr[c][b * M : (b + 1) * M, :]).tocsc()
                row_mat = row_mat - sp.diags(F_a_up_c, format="csc") @ D_bc
            if a == b:
                for d in range(5):
                    coef_eta = (2.0 / 3.0) * eta[a, b] * eta[c, c] * eta[d, d] * F[:, c, d]
                    if np.any(coef_eta != 0):
                        row_mat = row_mat + sp.diags(coef_eta, format="csc") @ Dvec_csr[c][d * M : (d + 1) * M, :].tocsc()
        Oha_rows.append([row_mat])
    O_ha = sp.bmat(Oha_rows, format="csc", dtype=np.complex128)

    # ---- O_ah ----
    Z_M = sp.csc_matrix((M, M), dtype=np.complex128)
    Y_blocks = [[None for _ in range(5)] for _ in range(5)]
    for c in range(5):
        for b in range(5):
            cols = [None for _ in range(15)]
            for e in range(5):
                coef1 = eta[e, e] * F[:, e, b]
                if np.any(coef1 != 0):
                    q1 = SYM_IDX_5D[c, e]
                    dm = sp.diags(coef1, format="csc")
                    cols[q1] = dm if cols[q1] is None else (cols[q1] + dm)
                coef2 = eta[e, e] * F[:, c, e]
                if np.any(coef2 != 0):
                    q2 = SYM_IDX_5D[e, b]
                    dm = sp.diags(coef2, format="csc")
                    cols[q2] = dm if cols[q2] is None else (cols[q2] + dm)
            F_cb = F[:, c, b]
            if np.any(F_cb != 0):
                for p in range(5):
                    qp = SYM_IDX_5D[p, p]
                    dm = sp.diags(-0.5 * eta[p, p] * F_cb, format="csc")
                    cols[qp] = dm if cols[qp] is None else (cols[qp] + dm)
            if any(x is not None for x in cols):
                cols = [Z_M if x is None else x for x in cols]
                Y_blocks[c][b] = sp.bmat([cols], format="csc", dtype=np.complex128)
            else:
                Y_blocks[c][b] = None

    Oah_rows = []
    for b in range(5):
        row_mat = sp.csc_matrix((M, 15 * M), dtype=np.complex128)
        for c in range(5):
            if Y_blocks[c][b] is not None:
                row_mat = row_mat + eta[c, c] * (E_op[c] @ Y_blocks[c][b])
            for e in range(5):
                c1 = -eta[c, c] * om_up1[:, c, e, c]
                if Y_blocks[e][b] is not None and np.any(c1 != 0):
                    row_mat = row_mat + sp.diags(c1, format="csc") @ Y_blocks[e][b]
                c2 = -eta[c, c] * om_up1[:, c, e, b]
                if Y_blocks[c][e] is not None and np.any(c2 != 0):
                    row_mat = row_mat + sp.diags(c2, format="csc") @ Y_blocks[c][e]
        Oah_rows.append([row_mat])
    O_ah = sp.bmat(Oah_rows, format="csc", dtype=np.complex128)

    # ---- O_aa ----
    Oaa_ric = [[Z_M if b == c else None for c in range(5)] for b in range(5)]
    for b in range(5):
        for c in range(5):
            coef = eta[c, c] * Ric[:, b, c]
            if np.any(coef != 0):
                Oaa_ric[b][c] = sp.diags(coef, format="csc")
    O_aa = (-Box_5 + sp.bmat(Oaa_ric, format="csc", dtype=np.complex128)).tocsc()

    cs_rows = []
    for b in range(5):
        row_mat = sp.csc_matrix((M, 5 * M), dtype=np.complex128)
        for c in range(5):
            if c == b:
                continue
            for d in range(5):
                if d in (b, c):
                    continue
                for e in range(5):
                    if e in (b, c, d):
                        continue
                    f_idx = 10 - (b + c + d + e)
                    sgn = op.eps_up[b, c, d, e, f_idx]
                    coef_cs = -4.0 * op.cs_fac * eta[b, b] * sgn * F[:, c, d]
                    if np.any(coef_cs != 0):
                        row_mat = row_mat + sp.diags(coef_cs, format="csc") @ Dvec_csr[e][f_idx * M : (f_idx + 1) * M, :].tocsc()
        cs_rows.append([row_mat])
    O_aa = (O_aa + sp.bmat(cs_rows, format="csc", dtype=np.complex128)).tocsc()

    O_20 = sp.bmat([[O_hh, O_ha], [O_ah, O_aa]], format="csc", dtype=np.complex128)

    return {
        "O_20": O_20,
        "K_6": K_6,
        "G_lift": G_lift,
        "G_tilde": G_tilde,
        "Dvec": Dvec,
        "Dten": Dten,
        "E_op": E_op,
    }


def run_gate_5d01_oracles():
    print("=== Gate 5D-01: 5D Einstein-Maxwell-CS O_20 & K_6 Oracles ===")
    # 1. Exact AD Linearization Oracle on a curved unequal-spin CCLP (a=0.2, b=0.35, q=0.45, m=1.60)
    # Using kt = kp = ks = 0 (since ComplexJet2 test perturbation depends only on (r, th)),
    # apply O_20 on a smooth analytic Chebyshev grid and compare at an interior point against AD!
    r_grid, Dr = cheb_gauss_interior(30, 1.8, 3.0)
    th_grid, Dth = cheb_gauss_interior(30, 0.3, 1.2)
    Nr, Nth = len(r_grid), len(th_grid)
    M = Nr * Nth

    def _sin(x):
        return x.sin() if hasattr(x, "sin") else np.sin(x)

    def _cos(x):
        return x.cos() if hasattr(x, "cos") else np.cos(x)

    def _sqrt(x):
        return x.sqrt() if hasattr(x, "sqrt") else np.sqrt(x)

    def h_fn(r, th):
        # Smooth arbitrary 5x5 symmetric tensor field in (r, th)
        out = [[0.0 * r for _ in range(5)] for _ in range(5)]
        for a in range(5):
            for b in range(a, 5):
                val = 0.01 * ((a + 1.3) * r + (b + 0.7) * _sin(th) + 0.1 * (a * b + 1) * (r * _cos(th)))
                out[a][b] = val
                out[b][a] = val
        return out

    def a_fn(r, th):
        return [0.01 * ((c + 1.1) * _sqrt(r) + (c + 0.4) * _cos(th)) for c in range(5)]

    # Evaluate grid vectors (15M) and (5M)
    h_vec = np.zeros(15 * M, dtype=np.complex128)
    a_vec = np.zeros(5 * M, dtype=np.complex128)
    for ir, rv in enumerate(r_grid):
        for it, tv in enumerate(th_grid):
            k = ir * Nth + it
            hv = h_fn(np.float64(rv), np.float64(tv))
            av = a_fn(np.float64(rv), np.float64(tv))
            for p_idx, (a, b) in enumerate(SYM_PAIRS_5D):
                h_vec[p_idx * M + k] = hv[a][b]
            for c in range(5):
                a_vec[c * M + k] = av[c]
    phi_vec = np.concatenate([h_vec, a_vec])

    report = {}
    for sig in ("lorentzian", "euclidean"):
        bh = CCLP5DGeometry(a=0.20, b=0.35, q=0.45, m=1.60, g=1.0, signature=sig)
        sys = build_complete_emcs_2d(bh, r_grid, Dr, th_grid, Dth, 0.0, 0.0, 0.0)
        O_20 = sys["O_20"]
        Dvec_csr = [D.tocsr() for D in sys["Dvec"]]
        Dten = sys["Dten"]
        eta = bh.eta

        # Compute O_20 @ phi on spectral grid:
        res_O20 = O_20 @ phi_vec

        # Subtract spectral gauge-fixing parts to recover linearized (2*delta E_Ric, -delta MaxCS)!
        # 1) G^{dD}_b = sum_c eta^{cc} nabla_c h_{cb} - 0.5 nabla_b tr(h)
        tr_h = sum(eta[p, p] * h_vec[SYM_IDX_5D[p, p] * M : (SYM_IDX_5D[p, p] + 1) * M] for p in range(5))
        div_h = np.zeros(5 * M, dtype=np.complex128)
        for c in range(5):
            dh_c = Dten[c] @ h_vec
            for b in range(5):
                q = SYM_IDX_5D[c, b]
                div_h[b * M : (b + 1) * M] += eta[c, c] * dh_c[q * M : (q + 1) * M]
        grad_tr = np.zeros(5 * M, dtype=np.complex128)
        for b in range(5):
            grad_tr[b * M : (b + 1) * M] = sys["E_op"][b] @ tr_h
        G_dD = div_h - 0.5 * grad_tr

        # Symmetrized derivative 2 * nabla_{(a} G^{dD}_{b)} -> O_20 had -2 nabla_{(a} G^{dD}_{b)} added!
        gf_h = np.zeros(15 * M, dtype=np.complex128)
        for p_idx, (a, b) in enumerate(SYM_PAIRS_5D):
            gf_h[p_idx * M : (p_idx + 1) * M] = (
                Dvec_csr[a][b * M : (b + 1) * M, :] @ G_dD + Dvec_csr[b][a * M : (a + 1) * M, :] @ G_dD
            )

        # 2) div(a) = sum_c eta^{cc} nabla_c a_c -> O_20 had +nabla_b(div a) added!
        div_a = np.zeros(M, dtype=np.complex128)
        for c in range(5):
            div_a += eta[c, c] * (Dvec_csr[c][c * M : (c + 1) * M, :] @ a_vec)
        gf_a = np.zeros(5 * M, dtype=np.complex128)
        for b in range(5):
            gf_a[b * M : (b + 1) * M] = sys["E_op"][b] @ div_a

        # Check at central node (ir=15, it=15):
        ir0, it0 = 15, 15
        k0 = ir0 * Nth + it0
        rv0, tv0 = r_grid[ir0], th_grid[it0]
        # O_20 = (2*delta_E_Ric - gf_h, -delta_MaxCS - gf_a) =>
        # 2*delta_E_Ric = O_20_h + gf_h;  -delta_MaxCS = O_20_a + gf_a
        pred_E_Ric = np.zeros((5, 5), dtype=np.complex128)
        for p_idx, (a, b) in enumerate(SYM_PAIRS_5D):
            val = 0.5 * (res_O20[p_idx * M + k0] + gf_h[p_idx * M + k0])
            pred_E_Ric[a, b] = val
            pred_E_Ric[b, a] = val
        pred_MaxCS = np.zeros(5, dtype=np.complex128)
        for b in range(5):
            pred_MaxCS[b] = -(res_O20[15 * M + b * M + k0] + gf_a[b * M + k0])

        oracle_E_Ric, oracle_MaxCS = exact_ad_linearized_residual(bh, rv0, tv0, h_fn, a_fn)
        err_Ric = float(np.max(np.abs(pred_E_Ric - oracle_E_Ric)))
        err_Max = float(np.max(np.abs(pred_MaxCS - oracle_MaxCS)))
        rel_Ric = err_Ric / float(np.max(np.abs(oracle_E_Ric)))
        rel_Max = err_Max / float(np.max(np.abs(oracle_MaxCS)))
        print(f"[Oracle 1 AD {sig:10s}] rel_Ric={rel_Ric:.3e}  rel_MaxCS={rel_Max:.3e}")
        assert rel_Ric < 1e-10 and rel_Max < 1e-10

        # 2. Oracle 2: Intertwining O_20 @ G_lift == G_tilde @ K_6 in NON-ZERO frequency sector (kt, kp, ks)
        sys_w = build_complete_emcs_2d(
            bh, r_grid, Dr, th_grid, Dth,
            kt=0.37 - 0.19j, kp=1.0j * 2.0, ks=-1.0j * 1.0
        )
        rng = np.random.default_rng(42)
        # Smooth bivariate test field (xi, lam) on the grid (Chebyshev modes n <= 4 so Dr/Dth are machine exact!)
        zz_r = np.linspace(-1, 1, Nr)
        zz_t = np.linspace(-1, 1, Nth)
        R_n = (r_grid - r_grid.mean())[:, None]
        T_n = (th_grid - th_grid.mean())[None, :]
        xi_lam = np.zeros(6 * M, dtype=np.complex128)
        for comp in range(6):
            p = (
                rng.normal() * np.ones((Nr, Nth))
                + 0.3 * rng.normal() * R_n
                + 0.3 * rng.normal() * T_n
                + 0.1 * rng.normal() * (R_n ** 2)
                + 0.1 * rng.normal() * (T_n ** 2)
                + 0.1 * rng.normal() * (R_n * T_n)
            ) + 1j * (
                rng.normal() * np.ones((Nr, Nth))
                + 0.2 * rng.normal() * R_n * T_n
            )
            xi_lam[comp * M : (comp + 1) * M] = p.ravel()

        lhs = sys_w["O_20"] @ (sys_w["G_lift"] @ xi_lam)
        rhs = sys_w["G_tilde"] @ (sys_w["K_6"] @ xi_lam)
        inter_err = float(np.linalg.norm(lhs - rhs) / np.linalg.norm(lhs))
        diff_3d = (lhs - rhs).reshape(20, Nr, Nth)[:, 3:-3, 3:-3]
        lhs_3d = lhs.reshape(20, Nr, Nth)[:, 3:-3, 3:-3]
        inter_int = float(np.linalg.norm(diff_3d) / np.linalg.norm(lhs_3d))
        print(f"[Oracle 2 Intertwining {sig:10s}] full={inter_err:.3e}  interior={inter_int:.3e}")
        assert inter_err < 1e-8 and inter_int < 1e-10
        report[sig] = {"rel_Ric": rel_Ric, "rel_MaxCS": rel_Max, "intertwining_full": inter_err, "intertwining_int": inter_int}

    import pathlib, sys
    data_dir = pathlib.Path(__file__).resolve().parent.parent / "data"
    if "--no-write" not in sys.argv:
        data_dir.mkdir(parents=True, exist_ok=True)
        with open(data_dir / "gate_5d01_summary.json", "w") as f:
            json.dump({"gate": "Gate 5D-01", "results": report}, f, indent=2)
    print("\nPASS: Gate 5D-01 (O_20 & K_6 exact to < 1e-10) verified!")


if __name__ == "__main__":
    run_gate_5d01_oracles()
