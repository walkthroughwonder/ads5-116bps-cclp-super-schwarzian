"""
Exact 5D Chong-Cvetic-Lu-Pope (CCLP) minimal N=2 gauged supergravity core.

Provides:
  - ComplexDual : first-order complex forward-mode automatic differentiation
  - ComplexJet2 : second-order 2-variable (r, th) complex forward-mode AD
                  giving exact pointwise value, gradient, and Hessian to 1e-16
                  with zero finite differences
  - CCLP5DGeometry : exact 5D metric, Cholesky/ADM orthonormal 5-frame e^a_mu,
                     Maxwell potential A_mu, spin connection omega_{c,ab},
                     Riemann curvature R_{abcd}, Einstein-Maxwell-Chern-Simons
                     field equations, and 5D Clifford algebra / Killing spinor
                     integrability [Dhat_a, Dhat_b] epsilon = 0.
"""

from __future__ import annotations

import math
import numpy as np


class ComplexDual:
    """First-order complex forward-mode dual number f = v + d * eps (eps^2 = 0)."""

    __slots__ = ("v", "d")

    def __init__(self, v, d=0.0):
        self.v = complex(v)
        self.d = complex(d)

    def __add__(self, o):
        if isinstance(o, ComplexDual):
            return ComplexDual(self.v + o.v, self.d + o.d)
        return ComplexDual(self.v + o, self.d)

    def __radd__(self, o):
        return ComplexDual(o + self.v, self.d)

    def __sub__(self, o):
        if isinstance(o, ComplexDual):
            return ComplexDual(self.v - o.v, self.d - o.d)
        return ComplexDual(self.v - o, self.d)

    def __rsub__(self, o):
        return ComplexDual(o - self.v, -self.d)

    def __neg__(self):
        return ComplexDual(-self.v, -self.d)

    def __mul__(self, o):
        if isinstance(o, ComplexDual):
            return ComplexDual(self.v * o.v, self.d * o.v + self.v * o.d)
        return ComplexDual(self.v * o, self.d * o)

    def __rmul__(self, o):
        return ComplexDual(o * self.v, o * self.d)

    def __truediv__(self, o):
        if isinstance(o, ComplexDual):
            return ComplexDual(
                self.v / o.v,
                (self.d * o.v - self.v * o.d) / (o.v * o.v),
            )
        return ComplexDual(self.v / o, self.d / o)

    def __rtruediv__(self, o):
        return ComplexDual(o / self.v, -o * self.d / (self.v * self.v))

    def sqrt(self):
        sv = np.sqrt(self.v)
        return ComplexDual(sv, self.d / (2.0 * sv))

    def sin(self):
        return ComplexDual(np.sin(self.v), np.cos(self.v) * self.d)

    def cos(self):
        return ComplexDual(np.cos(self.v), -np.sin(self.v) * self.d)


class ComplexJet2:
    """
    Second-order complex Taylor jet in two coordinates (x0, x1):
      f(x0 + h0, x1 + h1) = v + g0*h0 + g1*h1 + 0.5*h00*h0^2 + h01*h0*h1 + 0.5*h11*h1^2.
    Notice h01 is the true mixed second partial d^2 f / dx0 dx1 (stored unhalved),
    and h00 = d^2 f / dx0^2, h11 = d^2 f / dx1^2 (stored unhalved!).
    """

    __slots__ = ("v", "g0", "g1", "h00", "h01", "h11")

    def __init__(self, v, g0=0.0, g1=0.0, h00=0.0, h01=0.0, h11=0.0):
        self.v = complex(v)
        self.g0 = complex(g0)
        self.g1 = complex(g1)
        self.h00 = complex(h00)
        self.h01 = complex(h01)
        self.h11 = complex(h11)

    @classmethod
    def var0(cls, val):
        return cls(val, g0=1.0)

    @classmethod
    def var1(cls, val):
        return cls(val, g1=1.0)

    def __add__(self, o):
        if isinstance(o, ComplexJet2):
            return ComplexJet2(
                self.v + o.v,
                self.g0 + o.g0,
                self.g1 + o.g1,
                self.h00 + o.h00,
                self.h01 + o.h01,
                self.h11 + o.h11,
            )
        return ComplexJet2(self.v + o, self.g0, self.g1, self.h00, self.h01, self.h11)

    def __radd__(self, o):
        return self.__add__(o)

    def __sub__(self, o):
        if isinstance(o, ComplexJet2):
            return ComplexJet2(
                self.v - o.v,
                self.g0 - o.g0,
                self.g1 - o.g1,
                self.h00 - o.h00,
                self.h01 - o.h01,
                self.h11 - o.h11,
            )
        return ComplexJet2(self.v - o, self.g0, self.g1, self.h00, self.h01, self.h11)

    def __rsub__(self, o):
        return ComplexJet2(
            o - self.v, -self.g0, -self.g1, -self.h00, -self.h01, -self.h11
        )

    def __neg__(self):
        return ComplexJet2(
            -self.v, -self.g0, -self.g1, -self.h00, -self.h01, -self.h11
        )

    def __mul__(self, o):
        if isinstance(o, ComplexJet2):
            return ComplexJet2(
                self.v * o.v,
                self.g0 * o.v + self.v * o.g0,
                self.g1 * o.v + self.v * o.g1,
                self.h00 * o.v + 2.0 * self.g0 * o.g0 + self.v * o.h00,
                self.h01 * o.v + self.g0 * o.g1 + self.g1 * o.g0 + self.v * o.h01,
                self.h11 * o.v + 2.0 * self.g1 * o.g1 + self.v * o.h11,
            )
        return ComplexJet2(
            self.v * o,
            self.g0 * o,
            self.g1 * o,
            self.h00 * o,
            self.h01 * o,
            self.h11 * o,
        )

    def __rmul__(self, o):
        return self.__mul__(o)

    def __pow__(self, n: int):
        assert isinstance(n, int) and n >= 0
        if n == 0:
            return ComplexJet2(1.0)
        res = ComplexJet2(1.0)
        for _ in range(n):
            res = res * self
        return res

    def __truediv__(self, o):
        if isinstance(o, ComplexJet2):
            inv_o = o.reciprocal()
            return self * inv_o
        return ComplexJet2(
            self.v / o,
            self.g0 / o,
            self.g1 / o,
            self.h00 / o,
            self.h01 / o,
            self.h11 / o,
        )

    def __rtruediv__(self, o):
        return o * self.reciprocal()

    def chain(self, fv, fp, fpp):
        return ComplexJet2(
            fv,
            fp * self.g0,
            fp * self.g1,
            fpp * self.g0 * self.g0 + fp * self.h00,
            fpp * self.g0 * self.g1 + fp * self.h01,
            fpp * self.g1 * self.g1 + fp * self.h11,
        )

    def reciprocal(self):
        iv = 1.0 / self.v
        iv2 = iv * iv
        return self.chain(iv, -iv2, 2.0 * iv2 * iv)

    def sqrt(self):
        sv = np.sqrt(self.v)
        return self.chain(sv, 0.5 / sv, -0.25 / (self.v * sv))

    def sin(self):
        s = np.sin(self.v)
        c = np.cos(self.v)
        return self.chain(s, c, -s)

    def cos(self):
        c = np.cos(self.v)
        s = np.sin(self.v)
        return self.chain(c, -s, -c)


def _jval(x):
    return x.v if isinstance(x, ComplexJet2) else complex(x)


def _jgrad(x):
    """Return [dx0, dx1] (which in 5D CCLP are d_r and d_theta; t,phi,psi are Killing)."""
    if isinstance(x, ComplexJet2):
        return (x.g0, x.g1)
    return (0.0 + 0.0j, 0.0 + 0.0j)


def _jhess(x):
    if isinstance(x, ComplexJet2):
        return (x.h00, x.h01, x.h11)
    return (0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j)


def build_5d_clifford_matrices(signature="lorentzian"):
    """
    Build 4x4 5D Clifford matrices Gamma_a obeying {Gamma_a, Gamma_b} = 2 * eta_{ab} I_4.

    Coordinates/frame ordering: a = 0 (t or tau), 1 (r), 2 (theta), 3 (phi), 4 (psi).
    Euclidean (+,+,+,+,+): Hermitian Pauli-tensor basis with Gamma_0 Gamma_1 Gamma_2 Gamma_3 Gamma_4 = +I_4
    Lorentzian (-,+,+,+,+): Gamma_0 = i * Gamma_0^E so Gamma_0^2 = -I_4, Gamma_j^2 = +I_4.
    """
    I2 = np.eye(2, dtype=np.complex128)
    s1 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    s2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    s3 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

    g1 = np.kron(s1, s1)
    g2 = np.kron(s1, s2)
    g3 = np.kron(s1, s3)
    g4 = np.kron(s2, I2)
    g0_E = np.kron(s3, I2)  # Hermitian, squares to +I, g0_E @ g1 @ g2 @ g3 @ g4 = I4? Let's check:
    # (s3 x I)(s1 x s1)(s1 x s2)(s1 x s3)(s2 x I) = (s3 s1 s1 s1 s2) x (s1 s2 s3)
    # s1 s2 s3 = i I; s3 s1 s2 = i I =>product = i*i I = -I. Flip g0_E -> -s3 x I gives +I!
    g0_E = -g0_E

    if signature == "euclidean":
        gammas = [g0_E, g1, g2, g3, g4]
        eta = np.diag([1.0, 1.0, 1.0, 1.0, 1.0])
    elif signature == "lorentzian":
        gammas = [1.0j * g0_E, g1, g2, g3, g4]
        eta = np.diag([-1.0, 1.0, 1.0, 1.0, 1.0])
    else:
        raise ValueError(f"Unknown signature: {signature}")

    return gammas, eta


def bps_cclp_params(a: float, b: float, g: float = 1.0):
    """
    Exact 1/16-BPS (5D 1/4-BPS) black hole parameters in Chong-Cvetic-Lu-Pope (hep-th/0506029):
      r^* = sqrt((a + b + a*b*g) / g)
      q^* = (a + b)(1 + a*g)(1 + b*g) / g   [actually CCLP q^* = (a+b)(1+ag)(1+bg)/g? Wait check g!]
    Let's keep exact g-scaling:
      g m^* = (a + b)(1 + ag)(1 + bg)(1 + ag + bg) => m^* = (a + b)(1 + ag)(1 + bg)(1 + ag + bg) / g?
    Wait: check dimensions! [a] = L, [g] = 1/L, [m] = L^2, [q] = L^2!
      In CCLP eq (27)-(28):
        q = m / (1 + (a+b)g)
        g m = (a+b)(1+ag)(1+bg)(1+ag+bg) => m has dimension [a]/[g] = L^2, q = (a+b)(1+ag)(1+bg)/g!
    """
    r_star = math.sqrt((a + b + a * b * g) / g)
    q_star = (a + b) * (1.0 + a * g) * (1.0 + b * g) / g
    m_star = q_star * (1.0 + (a + b) * g)
    return {"r_star": r_star, "q_star": q_star, "m_star": m_star}


def levi_civita_5d():
    """Exact 5D Levi-Civita symbol eps[a,b,c,d,e] with eps[0,1,2,3,4] = +1."""
    eps = np.zeros((5, 5, 5, 5, 5), dtype=np.float64)
    from itertools import permutations

    for p in permutations(range(5)):
        # count inversions
        inv = 0
        for i in range(5):
            for j in range(i + 1, 5):
                if p[i] > p[j]:
                    inv += 1
        eps[p] = 1.0 if (inv % 2 == 0) else -1.0
    return eps


EPS5 = levi_civita_5d()


class CCLP5DGeometry:
    """
    Exact 5D Chong-Cvetic-Lu-Pope (CCLP) black hole geometry in coordinates (t, r, th, phi, psi).

    Supports both Lorentzian (-,+,+,+,+) and Euclidean (+,+,+,+,+) analytic continuation (t = -i tau).
    Action normalization (cclp.tex eq. 1):
      L = (R + 12 g^2) *1 - 1/2 *F^F + 1/(3 sqrt(3)) F^F^A
        = (R + 12 g^2 - 1/4 F_{ab} F^{ab}) sqrt(-g) + CS
    """

    def __init__(self, a: float, b: float, q: float, m: float, g: float = 1.0, signature: str = "lorentzian", rp=None):
        self.a = complex(a)
        self.b = complex(b)
        self.q = complex(q)
        self.m = complex(m)
        self.g = complex(g)
        self.signature = signature
        self.rp = complex(rp) if rp is not None else None
        self.gammas, self.eta = build_5d_clifford_matrices(signature)

    def metric_and_potential(self, r, th):
        """
        Compute exact 5x5 covariant metric g_{mu nu} and gauge potential A_mu
        in coordinates mu = (0: t/tau, 1: r, 2: th, 3: phi, 4: psi).
        Accepts float, complex, ComplexDual, or ComplexJet2 for (r, th).
        """
        a, b, q, m, g = self.a, self.b, self.q, self.m, self.g
        g2 = g * g
        Xi_a = 1.0 - a * a * g2
        Xi_b = 1.0 - b * b * g2

        sin_t = th.sin() if hasattr(th, "sin") else np.sin(th)
        cos_t = th.cos() if hasattr(th, "cos") else np.cos(th)
        s2 = sin_t * sin_t
        c2 = cos_t * cos_t

        r2 = r * r
        rho2 = r2 + a * a * c2 + b * b * s2
        Delta_th = 1.0 - a * a * g2 * c2 - b * b * g2 * s2
        if self.rp is not None:
            rp = self.rp
            rp2 = rp * rp
            u = r - rp
            w = u * (2.0 * rp + u)
            c1_hor = (rp2 * rp2 * (1.0 + g2 * (a * a + b * b + 2.0 * rp2)) - (a * b + q) ** 2) / rp2
            c2_hor = 1.0 + g2 * (a * a + b * b + 3.0 * rp2)
            Delta_r = (w / r2) * (c1_hor + c2_hor * w + g2 * w * w)
        else:
            Delta_r = ((r2 + a * a) * (r2 + b * b) * (1.0 + g2 * r2) + q * q + 2.0 * a * b * q) / r2 - 2.0 * m
        ft = 2.0 * m * rho2 - q * q + 2.0 * a * b * q * g2 * rho2

        # Components of 1-forms dt, dphi, dpsi in (t, phi, psi):
        # nu = b s2 dphi + a c2 dpsi
        nu = {3: b * s2, 4: a * c2}
        # w  = (a s2 / Xi_a) dphi + (b c2 / Xi_b) dpsi
        w = {3: a * s2 / Xi_a, 4: b * c2 / Xi_b}
        # alpha = (Delta_th / (Xi_a Xi_b)) dt - w
        alpha = {0: Delta_th / (Xi_a * Xi_b), 3: -w[3], 4: -w[4]}

        # 5x5 Lorentzian metric g_{mu nu} in (t, r, th, phi, psi)
        zero = r * 0.0
        gmat = [[zero for _ in range(5)] for _ in range(5)]
        gmat[1][1] = rho2 / Delta_r
        gmat[2][2] = rho2 / Delta_th

        # -(Delta_th (1 + g2 r2) / (Xi_a Xi_b)) dt^2
        gmat[0][0] = -Delta_th * (1.0 + g2 * r2) / (Xi_a * Xi_b)
        # -2 (Delta_th q / (rho2 Xi_a Xi_b)) dt nu
        for j in (3, 4):
            val = -Delta_th * q * nu[j] / (rho2 * Xi_a * Xi_b)
            gmat[0][j] = gmat[0][j] + val
            gmat[j][0] = gmat[j][0] + val
        # + 2 q / rho2 * nu * w (symmetrized)
        for i in (3, 4):
            for j in (3, 4):
                val = (q / rho2) * (nu[i] * w[j] + nu[j] * w[i])
                gmat[i][j] = gmat[i][j] + val
        # + ft / rho2^2 * alpha * alpha
        rho4 = rho2 * rho2
        for i in (0, 3, 4):
            for j in (0, 3, 4):
                gmat[i][j] = gmat[i][j] + (ft / rho4) * alpha[i] * alpha[j]
        # + (r2 + a2) s2 / Xi_a dphi^2 + (r2 + b2) c2 / Xi_b dpsi^2
        gmat[3][3] = gmat[3][3] + (r2 + a * a) * s2 / Xi_a
        gmat[4][4] = gmat[4][4] + (r2 + b * b) * c2 / Xi_b

        # Gauge potential A = sqrt(3) * q / rho2 * alpha (in Lorentzian t)
        A = [zero for _ in range(5)]
        coef_A = math.sqrt(3.0) * q / rho2
        for i in (0, 3, 4):
            A[i] = coef_A * alpha[i]

        if self.signature == "euclidean":
            # Wick rotate t = -i tau => dt = -i dtau
            # g_{00} -> (-i)^2 g_{00} = -g_{00}, g_{0j} -> -i g_{0j}, A_0 -> -i A_0
            gmat[0][0] = -gmat[0][0]
            for j in (3, 4):
                gmat[0][j] = -1.0j * gmat[0][j]
                gmat[j][0] = gmat[0][j]
            A[0] = -1.0j * A[0]

        return gmat, A, {
            "rho2": rho2,
            "Delta_r": Delta_r,
            "Delta_th": Delta_th,
            "Xi_a": Xi_a,
            "Xi_b": Xi_b,
            "s2": s2,
            "c2": c2,
        }

    def coframe_and_inverse(self, r, th):
        """
        Build exact Cholesky/ADM orthonormal 5-coframe e[a][mu] (e^a = e^a_mu dx^mu)
        satisfying eta_{ab} e^a_mu e^b_nu = g_{mu nu}, and exact inverse E[mu][a].

        Frame ordering (a = 0,1,2,3,4):
          e^0 = N dt
          e^1 = sqrt(g_rr) dr
          e^2 = sqrt(g_thth) dth
          e^3 = sqrt(B_phi) (dphi + v3 dt)
          e^4 = sqrt(B_psi) (dpsi + v1 dphi + v2 dt)
        Works on any ComplexJet2/ComplexDual/complex input at any non-singular point
        (0 < th < pi/2, Delta_r != 0).
        """
        gmat, A, aux = self.metric_and_potential(r, th)
        zero = r * 0.0

        B_psi = gmat[4][4]
        v1 = gmat[4][3] / B_psi
        v2 = gmat[4][0] / B_psi

        S_pp = gmat[3][3] - B_psi * v1 * v1
        S_pt = gmat[3][0] - B_psi * v1 * v2
        S_tt = gmat[0][0] - B_psi * v2 * v2

        B_phi = S_pp
        v3 = S_pt / B_phi
        if self.rp is not None:
            sgn_g00 = -1.0 if self.signature == "lorentzian" else 1.0
            g00_adm = (
                sgn_g00
                * (r * r * aux["Delta_r"] * aux["Delta_th"] * aux["s2"] * aux["c2"])
                / ((aux["Xi_a"] * aux["Xi_b"]) ** 2 * B_psi * B_phi)
            )
        else:
            g00_adm = S_tt - B_phi * v3 * v3  # equals det(G3)/(B_psi B_phi)

        if self.signature == "lorentzian":
            N = (-g00_adm).sqrt()
        else:
            N = g00_adm.sqrt()

        s_Bpsi = B_psi.sqrt()
        s_Bphi = B_phi.sqrt()
        s_grr = gmat[1][1].sqrt()
        s_gthth = gmat[2][2].sqrt()

        e = [[zero for _ in range(5)] for _ in range(5)]
        e[0][0] = N
        e[1][1] = s_grr
        e[2][2] = s_gthth
        e[3][3] = s_Bphi
        e[3][0] = s_Bphi * v3
        e[4][4] = s_Bpsi
        e[4][3] = s_Bpsi * v1
        e[4][0] = s_Bpsi * v2

        # Exact triangular inverse E[mu][a] such that e^a_mu E^mu_b = delta^a_b
        invN = 1.0 / N
        inv_sBphi = 1.0 / s_Bphi
        inv_sBpsi = 1.0 / s_Bpsi
        E = [[zero for _ in range(5)] for _ in range(5)]
        E[0][0] = invN
        E[1][1] = 1.0 / s_grr
        E[2][2] = 1.0 / s_gthth
        E[3][0] = -v3 * invN
        E[3][3] = inv_sBphi
        E[4][0] = (v1 * v3 - v2) * invN
        E[4][3] = -v1 * inv_sBphi
        E[4][4] = inv_sBpsi

        return e, E, gmat, A, aux

    def geometry_at(self, r_val: float, th_val: float):
        """
        Evaluate ALL geometric invariants at exact point (r_val, th_val) using ComplexJet2:
          - e[a,mu], E[mu,a], g_{mu nu}, A_mu
          - Frame partial derivatives de_frame[c, a, mu] = E_c^nu partial_nu e^a_mu
          - Exact spin connection omega_{c, a, b} (flat antisymmetric in a,b, LOWERED 1st/2nd/3rd!)
          - Exact frame Riemann tensor R_{a,b,c,d}, Ricci R_{ab}, scalar R
          - Exact Maxwell field F_{ab} (in frame), covariant div divF[b] = nabla_a F^{ab},
            and dF[a,b,c]
        Coordinate partial derivatives vanish for mu in {0,3,4}, leaving ONLY
          mu = 1 (r, jet index 0) and mu = 2 (th, jet index 1)!
        """
        rj = ComplexJet2.var0(r_val)
        tj = ComplexJet2.var1(th_val)
        ej, Ej, gj, Aj, auxj = self.coframe_and_inverse(rj, tj)

        e = np.array([[_jval(ej[a][mu]) for mu in range(5)] for a in range(5)], dtype=np.complex128)
        E = np.array([[_jval(Ej[mu][a]) for a in range(5)] for mu in range(5)], dtype=np.complex128)
        g = np.array([[_jval(gj[mu][nu]) for nu in range(5)] for mu in range(5)], dtype=np.complex128)
        A = np.array([_jval(Aj[mu]) for mu in range(5)], dtype=np.complex128)

        # Partial derivatives partial_mu of e[a, nu], E[nu, a], A[nu] stored as ComplexJet2 objects?
        # Even cleaner: store partial_1 = d/dr and partial_2 = d/dth AS ComplexJet2 values of degree 1
        # so we can compute exact frame derivatives of omega and F!
        # Let's extract explicit numpy arrays for value, d_r, d_th, d_rr, d_rt, d_tt for e, E, A!
        # Since all functions depend only on x1=r, x2=th:
        # Step 1: Build exact coordinate derivative of e and E as 1st-order jets (using grad/hess of ej, Ej)!
        # Let d_mu(f) for mu in {0,1,2,3,4} be represented as linear Jet1: (val, d_r, d_th).
        e_v = e
        E_v = E
        e_dr = np.zeros((5, 5), dtype=np.complex128)
        e_dt = np.zeros((5, 5), dtype=np.complex128)
        e_drr = np.zeros((5, 5), dtype=np.complex128)
        e_drt = np.zeros((5, 5), dtype=np.complex128)
        e_dtt = np.zeros((5, 5), dtype=np.complex128)
        for a in range(5):
            for mu in range(5):
                e_dr[a, mu], e_dt[a, mu] = _jgrad(ej[a][mu])
                e_drr[a, mu], e_drt[a, mu], e_dtt[a, mu] = _jhess(ej[a][mu])

        E_dr = np.zeros((5, 5), dtype=np.complex128)
        E_dt = np.zeros((5, 5), dtype=np.complex128)
        for mu in range(5):
            for a in range(5):
                E_dr[mu, a], E_dt[mu, a] = _jgrad(Ej[mu][a])

        # Helper: coordinate derivative D_mu of a ComplexDual field in (r, th)
        # Anholonomy coefficients: C^a_{bc} = E^mu_b E^nu_c (d_mu e^a_nu - d_nu e^a_mu)
        # Note de^a = -1/2 C^a_{bc} e^b ^ e^c, and torsion-free condition:
        #   omega^a{}_b(e_c) e^c -> omega_{abc} = -omega_{bac} where
        #   d e^a + omega^a{}_b ^ e^b = 0  =>  omega_{cab} = 1/2 (C_{cab} + C_{abc} - C_{bca}) ?
        # Wait: let's check index sign carefully using ComplexDual in r, th!
        # Let C_{a, b, c} = eta_{ad} E^mu_b E^nu_c (d_mu e^d_nu - d_nu e^d_mu).
        # Because d e^a = 1/2 (d_mu e^a_nu - d_nu e^a_mu) dx^mu ^ dx^nu
        #               = 1/2 C^a_{bc} e^b ^ e^c,
        # and Cartan's 1st structure eq is d e^a + omega^a{}_{b} ^ e^b = 0 with omega^a{}_b = omega_{c}{}^a{}_b e^c:
        #   (1/2 C^a_{bc} + omega_b{}^a{}_c) e^b ^ e^c = 0 => omega_{b a c} - omega_{c a b} = -C_{a b c}.
        # Check: omega_{c a b} = 1/2 (C_{a b c} + C_{b c a} - C_{c a b})?
        # Wait: test antisymmetry in (a,b) and Cartan torsion equation directly!
        # Let's substitute omega_{c a b} = 1/2 (C_{a c b} + C_{b c a} - C_{c a b})? Wait:
        # Swap a <-> b: C_{b c a} + C_{a c b} - C_{c b a} = C_{a c b} + C_{b c a} + C_{c a b} != -omega_{c a b}!
        # Let's take the standard cyclic Koszul formula:
        #   omega_{c, a, b} = 1/2 (C_{c, a, b} - C_{a, b, c} + C_{b, c, a})?
        # Swap a <-> b: C_{c,b,a} - C_{b,a,c} + C_{a,c,b} = -C_{c,a,b} + C_{b,c,a} - C_{a,b,c} -> NO!
        # Wait: C_{c,a,b} is antisymmetric in (a,b), NOT in first two indices!
        # So in (a,b), C_{c,a,b} is ALREADY antisymmetric in (a,b)!
        # What about C_{a,c,b} - C_{b,c,a}? Antisymmetric in (a,b)!
        # Wait: compute omega_{b,a,c} - omega_{c,a,b} for:
        #   omega_{c,a,b} = 1/2 ( C_{c,a,b} + C_{b,c,a} - C_{a,c,b} )?
        # Swap a <-> b: 1/2 ( C_{c,b,a} + C_{a,c,b} - C_{b,c,a} ) = -omega_{c,a,b}! Good, antisymmetric in (a,b)!
        # Now compute omega_{b,a,c} - omega_{c,a,b}:
        #   2(omega_{b,a,c} - omega_{c,a,b})
        #   = C_{b,a,c} + C_{c,b,a} - C_{a,b,c} - C_{c,a,b} - C_{b,c,a} + C_{a,c,b}
        #   = (-C_{b,c,a} - C_{b,c,a}) + (-C_{c,a,b} - C_{c,a,b}) + (C_{a,c,b} - C_{a,b,c})
        #   = -2 C_{b,c,a} - 2 C_{c,a,b} - 2 C_{a,b,c}  (NOT -2 C_{a,b,c}!).
        # Flip the sign of C_{c,a,b} -> -C_{c,a,b}? Wait:
        # Take omega_{c,a,b} = 1/2 ( -C_{c,a,b} + C_{b,c,a} - C_{a,c,b} ) = 1/2 ( C_{a,b,c} + C_{b,c,a} - C_{c,a,b} )? Wait:
        # C_{c,a,b}: antisymmetric in (a,b). C_{a,b,c}: antisymmetric in (b,c).
        # Let's take omega_{c,a,b} = 1/2 ( C_{a,b,c} - C_{b,a,c} - C_{c,a,b} ):
        # Antisymmetry in a<->b: C_{b,a,c} - C_{a,b,c} - C_{c,b,a} = -(C_{a,b,c} - C_{b,a,c} - C_{c,a,b})! YES!
        # Difference omega_{b,a,c} - omega_{c,a,b}:
        #   2(omega_{b,a,c} - omega_{c,a,b})
        #   = (C_{a,c,b} - C_{c,a,b} - C_{b,a,c}) - (C_{a,b,c} - C_{b,a,c} - C_{c,a,b})
        #   = C_{a,c,b} - C_{a,b,c} = -2 C_{a,b,c}!!
        # THEREFORE: omega_{b,a,c} - omega_{c,a,b} = -C_{a,b,c}, i.e. d e^a + omega^a{}_b ^ e^b = 0!
        # AND we will ALSO check torsion T^a_{bc} = 0 numerically in `geometry_at` right now!

        # To get derivatives d_r omega and d_th omega cleanly from e(r,th), E(r,th),
        # represent d_1 e and d_2 e on 1st-order Dual(r) and Dual(th)!
        def make_e_E_A_jet1(kind):
            # kind == "dr": value + eps * d_r
            # kind == "dt": value + eps * d_th
            pass

        # Actually, compute exact C_{a,b,c} directly as functions of (e, E, de) in Dual(r) and Dual(th)!
        # Wait: even simpler! Construct de_mu_a_nu as (val, d_r, d_th) tuples using the 2nd partials of ej!
        de = np.zeros((5, 5, 5), dtype=np.complex128)      # de[mu, a, nu] = d_mu e^a_nu
        de_dr = np.zeros((5, 5, 5), dtype=np.complex128)
        de_dt = np.zeros((5, 5, 5), dtype=np.complex128)
        de[1] = e_dr
        de[2] = e_dt
        de_dr[1] = e_drr
        de_dr[2] = e_drt
        de_dt[1] = e_drt
        de_dt[2] = e_dtt

        # Compute C_{a, b, c} and its d_r, d_th derivatives:
        # C_{a,b,c} = eta_{ad} E^mu_b E^nu_c (de_{mu, d, nu} - de_{nu, d, mu})
        eta = self.eta
        diff_e = np.einsum("ad,mdn->amn", eta, de) - np.einsum("ad,ndm->amn", eta, de)
        #Wait: de[mu, d, nu] - de[nu, d, mu] has index ordering (d, mu, nu):
        # Let T_{d, mu, nu} = de[mu, d, nu] - de[nu, d, mu]
        T_v = np.transpose(de, (1, 0, 2)) - np.transpose(de, (1, 2, 0))
        T_dr = np.transpose(de_dr, (1, 0, 2)) - np.transpose(de_dr, (1, 2, 0))
        T_dt = np.transpose(de_dt, (1, 0, 2)) - np.transpose(de_dt, (1, 2, 0))

        C_v = np.einsum("ad,dmn,mb,nc->abc", eta, T_v, E_v, E_v)
        # Product rule for d_r C_{a,b,c}:
        C_dr = (
            np.einsum("ad,dmn,mb,nc->abc", eta, T_dr, E_v, E_v)
            + np.einsum("ad,dmn,mb,nc->abc", eta, T_v, E_dr, E_v)
            + np.einsum("ad,dmn,mb,nc->abc", eta, T_v, E_v, E_dr)
        )
        C_dt = (
            np.einsum("ad,dmn,mb,nc->abc", eta, T_dt, E_v, E_v)
            + np.einsum("ad,dmn,mb,nc->abc", eta, T_v, E_dt, E_v)
            + np.einsum("ad,dmn,mb,nc->abc", eta, T_v, E_v, E_dt)
        )

        # Koszul spin connection omega_{c, a, b} = 0.5 * (C_{a,b,c} - C_{b,a,c} - C_{c,a,b})
        def koszul(C):
            return 0.5 * (
                np.transpose(C, (2, 0, 1))
                - np.transpose(C, (2, 1, 0))
                - C
            )

        om_v = koszul(C_v)
        om_dr = koszul(C_dr)
        om_dt = koszul(C_dt)

        # Verify torsion-free check: omega_{b,a,c} - omega_{c,a,b} + C_{a,b,c} == 0
        torsion = np.transpose(om_v, (1, 0, 2)) - np.transpose(om_v, (1, 2, 0)) + C_v
        torsion_err = float(np.max(np.abs(torsion)))

        # Frame derivatives of omega: D_d omega_{c,a,b} = E^1_d om_dr + E^2_d om_dt
        om_D = np.zeros((5, 5, 5, 5), dtype=np.complex128)  # om_D[d, c, a, b] = E_d(omega_{c,a,b})
        for d in range(5):
            om_D[d] = E_v[1, d] * om_dr + E_v[2, d] * om_dt

        # Cartan 2nd structure eq for Riemann tensor R^a{}_{b c d} e^c ^ e^d:
        # R_{a b c d} = E_c(omega_{d,a,b}) - E_d(omega_{c,a,b})
        #             + omega_{c,a}{}^f omega_{d,f,b} - omega_{d,a}{}^f omega_{c,f,b}
        #             - C^f{}_{c d} omega_{f,a,b}
        # Check sign of C^f{}_{cd} term:
        # d omega^a{}_b = E_c(omega_{d}{}^a{}_b) e^c ^ e^d + omega_f{}^a{}_b (-1/2 C^f{}_{cd} e^c ^ e^d),
        # so 1/2 R^a{}_{bcd} e^c^e^d = 1/2 [ E_c(om_{d,a,b}) - E_d(om_{c,a,b})
        #   + om_{c,a}^f om_{d,f,b} - om_{d,a}^f om_{c,f,b} - C^f{}_{cd} om_{f,a,b} ] e^c^e^d!
        om_up2 = np.einsum("ef,caf->cae", eta, om_v)  # eta^{ef} omega_{c,a,f} = omega_{c,a}{}^e
        C_up0 = np.einsum("fe,ecd->fcd", eta, C_v)    # C^f{}_{c d}

        Riem = (
            np.transpose(om_D, (2, 3, 0, 1))  # E_c(omega_{d,a,b})
            - np.transpose(om_D, (2, 3, 1, 0))
            + np.einsum("caf,dfb->abcd", om_up2, om_v)
            - np.einsum("daf,cfb->abcd", om_up2, om_v)
            + np.einsum("fcd,fab->abcd", C_up0, om_v)
        )
        # Note: wait! In om_D[c, d, a, b], transpose(2,3,0,1) puts index 2(a),3(b),0(c),1(d),
        # which is E_c(om_{d,a,b})! Let's check exact Ricci contraction and Bianchi!
        Ric = np.einsum("ce,acbe->ab", eta, Riem)
        R_scalar = float(np.real(np.einsum("ab,ab->", eta, Ric))) if self.signature == "lorentzian" else np.einsum("ab,ab->", eta, Ric)
        R_scalar_c = complex(np.einsum("ab,ab->", eta, Ric))

        # Gauge field F_{mu nu} = d_mu A_nu - d_nu A_mu and its d_r, d_th derivatives
        dA = np.zeros((5, 5), dtype=np.complex128)
        dA_dr = np.zeros((5, 5), dtype=np.complex128)
        dA_dt = np.zeros((5, 5), dtype=np.complex128)
        for nu in range(5):
            g0, g1 = _jgrad(Aj[nu])
            h00, h01, h11 = _jhess(Aj[nu])
            dA[1, nu] = g0
            dA[2, nu] = g1
            dA_dr[1, nu] = h00
            dA_dr[2, nu] = h01
            dA_dt[1, nu] = h01
            dA_dt[2, nu] = h11

        F_coord = dA - dA.T
        F_coord_dr = dA_dr - dA_dr.T
        F_coord_dt = dA_dt - dA_dt.T

        F = np.einsum("ma,nb,mn->ab", E_v, E_v, F_coord)
        F_dr = (
            np.einsum("ma,nb,mn->ab", E_dr, E_v, F_coord)
            + np.einsum("ma,nb,mn->ab", E_v, E_dr, F_coord)
            + np.einsum("ma,nb,mn->ab", E_v, E_v, F_coord_dr)
        )
        F_dt = (
            np.einsum("ma,nb,mn->ab", E_dt, E_v, F_coord)
            + np.einsum("ma,nb,mn->ab", E_v, E_dt, F_coord)
            + np.einsum("ma,nb,mn->ab", E_v, E_v, F_coord_dt)
        )
        F_D = np.zeros((5, 5, 5), dtype=np.complex128)  # F_D[c, a, b] = E_c(F_{ab})
        for c in range(5):
            F_D[c] = E_v[1, c] * F_dr + E_v[2, c] * F_dt

        # Covariant derivative nabla_c F_{a b} = E_c(F_{ab}) - omega_c{}^f{}_a F_{fb} - omega_c{}^f{}_b F_{af}
        # Note omega_{c, f, a} = -omega_{c, a, f} => omega_c{}^f{}_a = -eta^{fe} omega_{c,a,e} = -om_up2[c,a,f]
        nablaF = (
            F_D
            + np.einsum("caf,fb->cab", om_up2, F)
            + np.einsum("cbf,af->cab", om_up2, F)
        )

        # Maxwell divergence: (nabla_a F^{a b}) = eta^{ca} eta^{bd} nabla_c F_{ad}
        divF = np.einsum("ca,bd,cad->b", eta, eta, nablaF)
        # Bianchi dF_{abc} = nabla_a F_{bc} + nabla_b F_{ca} + nabla_c F_{ab}
        dF = nablaF + np.transpose(nablaF, (1, 2, 0)) + np.transpose(nablaF, (2, 0, 1))

        # Chern-Simons quadratic term:
        # In Lorentzian (-,+,+,+,+): eps^{bcdef} = -eps_{bcdef}, Max-CS is divF + J_CS = 0.
        # Under Wick rotation t = -i tau to Euclidean (+,+,+,+,+): the CS term picks up -i,
        # so the Euclidean Maxwell-CS equation is divF + (-i) * J_CS = 0 (with eps^{bcdef}_E = +eps_{bcdef}).
        if self.signature == "lorentzian":
            eps_up = -EPS5
            cs_factor = 0.25 / math.sqrt(3.0)
        else:
            eps_up = EPS5
            cs_factor = (-1.0j * 0.25) / math.sqrt(3.0)
        J_CS = cs_factor * np.einsum("bcdef,cd,ef->b", eps_up, F, F)

        # Maxwell-CS residuals for both orientation conventions (+ vs -):
        maxwell_cs_plus = float(np.max(np.abs(divF + J_CS)))
        maxwell_cs_minus = float(np.max(np.abs(divF - J_CS)))

        # Einstein tensor and stress tensor:
        # G_{ab} - 6 g^2 eta_{ab} = 1/2 (F_{ac} F_b{}^c - 1/4 eta_{ab} F_{cd} F^{cd})
        G_ab = Ric - 0.5 * R_scalar_c * eta
        F_up2 = np.einsum("cb,ac->ab", eta, F)  # F_a{}^b? Wait: eta^{cd} F_{bd} = F_b{}^c
        FF_ab = np.einsum("ac,dc,bd->ab", F, eta, F)  # F_{ac} eta^{cd} F_{bd} = F_{ac} F_b{}^c
        F2 = np.einsum("ac,bd,ab,cd->", eta, eta, F, F)
        T_ab = 0.5 * (FF_ab - 0.25 * eta * F2)
        einstein_res = G_ab - 6.0 * (self.g ** 2) * eta - T_ab

        # Frame A_a = E^mu_a A_mu
        A_frame = E_v.T @ A

        return {
            "e": e_v,
            "E": E_v,
            "g": g,
            "A_coord": A,
            "A_frame": A_frame,
            "C": C_v,
            "omega": om_v,
            "om_up2": om_up2,
            "Riem": Riem,
            "Ric": Ric,
            "R_scalar": R_scalar_c,
            "F": F,
            "nablaF": nablaF,
            "divF": divF,
            "J_CS": J_CS,
            "torsion_err": torsion_err,
            "bianchi_F_err": float(np.max(np.abs(dF))),
            "einstein_err": float(np.max(np.abs(einstein_res))),
            "maxwell_cs_plus_err": maxwell_cs_plus,
            "maxwell_cs_minus_err": maxwell_cs_minus,
            "Riem_sym_ab": float(np.max(np.abs(Riem + np.transpose(Riem, (1, 0, 2, 3))))),
            "Riem_sym_cd": float(np.max(np.abs(Riem + np.transpose(Riem, (0, 1, 3, 2))))),
            "Riem_pair": float(np.max(np.abs(Riem - np.transpose(Riem, (2, 3, 0, 1))))),
            "aux": {k: _jval(v) for k, v in auxj.items()},
        }

    def killing_spinor_integrability(self, geom, s_g=1, s_F=1, s_A=1, s_i=1.0):
        """
        Compute the 5D minimal gauged SUGRA supercovariant curvature [Dhat_a, Dhat_b]
        as a 4x4 matrix for every (a < b), and return the 40x4 integrability matrix
        M_int whose nullspace gives the parallel/Killing spinors at (r, th).

        In Lorentzian signature (-,+,+,+,+) with {Gamma_a, Gamma_b} = 2 eta_{ab}:
          Dhat_a = E_a + 1/4 omega_{a,cd} Gamma^{cd} + M_a,
          M_a = s_i * i * [ s_F/(4 sqrt(3)) (Gamma_a^{bc} - 4 delta_a^b Gamma^c) F_{bc}
                            - s_A (sqrt(3)/2) g A_a I_4 ] + s_g (g/2) Gamma_a.
        In Euclidean signature (+,+,+,+,+), Dhat_a has the Wick-rotated form:
          when signature == 'lorentzian': use i above;
          when signature == 'euclidean': F_{0j} -> -i F_{0j}, Gamma_0 -> -i Gamma_0^E
          so Gamma_a F_{bc} Gamma^{bc} terms match analytic continuation identically!
        """
        eta = self.eta
        G = self.gammas
        # Raise index on Gamma^a = eta^{ab} Gamma_b
        G_up = [sum(eta[a, b] * G[b] for b in range(5)) for a in range(5)]

        # Antisymmetric products Gamma_{cd} = 1/2 [Gamma_c, Gamma_d] and Gamma^{cd}
        G2 = [[0.5 * (G[c] @ G[d] - G[d] @ G[c]) for d in range(5)] for c in range(5)]
        G2_up = [[0.5 * (G_up[c] @ G_up[d] - G_up[d] @ G_up[c]) for d in range(5)] for c in range(5)]

        # 3-index antisymmetric Gamma_a{}^{bc}: totally antisymmetrize Gamma_a Gamma^b Gamma^c
        G3_a_bc = np.zeros((5, 5, 5, 4, 4), dtype=np.complex128)
        for a in range(5):
            for b in range(5):
                for c in range(5):
                    G3_a_bc[a, b, c] = (1.0 / 6.0) * (
                        G[a] @ G_up[b] @ G_up[c]
                        + G_up[b] @ G_up[c] @ G[a]
                        + G_up[c] @ G[a] @ G_up[b]
                        - G_up[b] @ G[a] @ G_up[c]
                        - G[a] @ G_up[c] @ G_up[b]
                        - G_up[c] @ G_up[b] @ G[a]
                    )

        F = geom["F"]
        nablaF = geom["nablaF"]
        Riem = geom["Riem"]  # R_{a b c d}
        I4 = np.eye(4, dtype=np.complex128)

        # Raise last two indices of Riem: R_{a b}{}^{c d}
        R_ab_cd_up = np.einsum("ce,df,abef->abcd", eta, eta, Riem)

        # Build K_a{}^{bc} = Gamma_a{}^{bc} - 4 delta_a^b Gamma^c -> tensor T[a, b, c] (4x4 matrix)
        K_tens = np.zeros((5, 5, 5, 4, 4), dtype=np.complex128)
        for a in range(5):
            for b in range(5):
                for c in range(5):
                    mat = G3_a_bc[a, b, c].copy()
                    if a == b:
                        mat = mat - 4.0 * G_up[c]
                    K_tens[a, b, c] = mat

        cF = (1.0j * s_i * s_F) / (8.0 * math.sqrt(3.0))
        cA = -(1.0j * s_i * s_A) * (math.sqrt(3.0) / 2.0) * self.g
        cg = 0.5 * s_g * self.g

        # M_a = cF * sum_{b,c} K_tens[a,b,c] F_{bc} + cA * A_a I4 + cg * G[a]
        M = [np.zeros((4, 4), dtype=np.complex128) for _ in range(5)]
        for a in range(5):
            mat = cg * G[a] + cA * geom["A_frame"][a] * I4
            for b in range(5):
                for c in range(5):
                    mat = mat + cF * F[b, c] * K_tens[a, b, c]
            M[a] = mat

        # Covariant derivative (nabla_a M_b - nabla_b M_a):
        # nabla_a G_b = 0, nabla_a K_tens[b,c,d] = 0, and nabla_a A_b - nabla_b A_a = F_{ab}!
        curv_blocks = []
        for a in range(5):
            for b in range(a + 1, 5):
                # 1/4 R_{a b}{}^{c d} Gamma_{cd}  (note: in Riem we stored R^p{}_{q a b} or R_{p q a b})
                # Wait: Riem[p, q, a, b] = R_{p q a b}! Let's check index order: [D_a, D_b] gives R_{c d a b}!
                # Since Riem_pair == 0, R_{c d a b} == R_{a b c d}. Let's check BOTH with empty AdS5!
                R_spin = np.zeros((4, 4), dtype=np.complex128)
                for c in range(5):
                    for d in range(5):
                        R_spin = R_spin + 0.25 * R_ab_cd_up[c, d, a, b] * G2[c][d]
                # Wait: wait! Earlier R_ab_cd_up was Riem with last two indices raised: Riem[c,d,e,f] eta^{ea} eta^{fb}.
                # Instead we need R_{c d a b} with (c,d) raised!
                R_spin = np.zeros((4, 4), dtype=np.complex128)
                for c in range(5):
                    for d in range(5):
                        R_cd_ab = sum(
                            eta[c, p] * eta[d, q] * Riem[p, q, a, b]
                            for p in range(5)
                            for q in range(5)
                        )
                        R_spin = R_spin + 0.25 * R_cd_ab * G2[c][d]

                dM = np.zeros((4, 4), dtype=np.complex128)
                for p in range(5):
                    for q in range(5):
                        dM = dM + cF * (nablaF[a, p, q] * K_tens[b, p, q] - nablaF[b, p, q] * K_tens[a, p, q])
                dM = dM + cA * F[a, b] * I4
                commM = M[a] @ M[b] - M[b] @ M[a]
                curv_blocks.append(R_spin + dM + commM)

        M_int = np.vstack(curv_blocks)  # 40 x 4 complex matrix
        sv = np.linalg.svd(M_int, compute_uv=False)
        return M_int, sv, M
