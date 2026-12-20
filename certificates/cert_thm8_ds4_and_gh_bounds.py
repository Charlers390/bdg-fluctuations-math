#!/usr/bin/env python3
"""
Certified Curved-Spacetime Variance Lower Bounds:
  1. Lemma (Polynomial Strict Monotonicity & Exact Moments on [9.5, inf)) [exact]
  2. 4D de Sitter (dS_4) Past Lightcone (z_in = 10, 12 disjoint conformal slabs) [bound]
  3. General 4D Globally Hyperbolic Normal Alexandrov Diamond U = I_g(q_0, p_0) [bound]
     - Jacobi-Gauss bivector representation (zero Gibbons-Solodukhin Taylor expansions)
     - Boost-uniform volume & proper-time comparison across all chi in [0, inf)
     - Corrected Delta_lam_shift = ((1+delta_I)/(1-delta_I) - (1-delta_R)^2) * lam_b
     - Corrected Cauchy-Schwarz + Christoffel ODE interior containment bound
     - Explicit distinction between intrinsic local count Lambda_U and global count L
"""

import time
import sympy as sp
import mpmath as mp


mp.mp.dps = 55
iv = mp.iv
iv.dps = 45


from decimal import Decimal, localcontext, ROUND_CEILING, ROUND_FLOOR


def _fmt_directed(x, sig, rounding):
    """Format a positive mpmath mpf with directed outward rounding to `sig` significant digits."""
    d = Decimal(mp.nstr(x, 50))
    with localcontext() as ctx:
        ctx.prec = sig
        ctx.rounding = rounding
        q = +d
    return format(q, "g")


def fmt_up(x, sig):
    return _fmt_directed(x, sig, ROUND_CEILING)


def fmt_down(x, sig):
    return _fmt_directed(x, sig, ROUND_FLOOR)


def iv_lo(x):
    return mp.mpf(x.a)


def iv_hi(x):
    return mp.mpf(x.b)


def P0_iv(x):
    return iv.mpf(-1) + iv.mpf(9) * x - iv.mpf(8) * (x**2) + (iv.mpf(4) / iv.mpf(3)) * (x**3)


def J1_iv(x):
    return iv.mpf(8) * (x**3) + iv.mpf(24) * (x**2) + iv.mpf(54) * x + iv.mpf(60)


def J2_iv(x):
    return iv.mpf(48) * (x**3) + iv.mpf(576) * (x**2) + iv.mpf(2916) * x + iv.mpf(5940)


def certify_monotone_lemma():
    w, x, s, s1, s2, u = sp.symbols("w x s s1 s2 u", positive=True)
    P0 = -1 + 9 * w - 8 * w**2 + sp.Rational(4, 3) * w**3
    P1 = sp.expand(sp.diff(P0, w) - P0)
    P2 = sp.expand(sp.diff(P1, w) - P1)
    P3 = sp.expand(sp.diff(P2, w) - P2)

    assert P1 == 10 - 25 * w + 12 * w**2 - sp.Rational(4, 3) * w**3
    assert P2 == -35 + 49 * w - 16 * w**2 + sp.Rational(4, 3) * w**3
    assert P3 == 84 - 81 * w + 20 * w**2 - sp.Rational(4, 3) * w**3

    J1_sym = sp.expand(sp.integrate(s**3 * (-P1.subs(w, x + s)) * sp.exp(-s), (s, 0, sp.oo)))
    J2_sym = sp.expand(
        sp.integrate(
            sp.integrate(s1**3 * s2**3 * P2.subs(w, x + s1 + s2) * sp.exp(-(s1 + s2)), (s1, 0, sp.oo)),
            (s2, 0, sp.oo),
        )
    )
    assert J1_sym == 8 * x**3 + 24 * x**2 + 54 * x + 60
    assert J2_sym == 48 * x**3 + 576 * x**2 + 2916 * x + 5940

    w0 = sp.Rational(19, 2)
    for name, poly in [("P0", P0), ("-P1", -P1), ("P2", P2), ("-P3", -P3)]:
        shifted = sp.Poly(sp.expand(poly.subs(w, w0 + u)), u)
        assert all(c > 0 for c in shifted.all_coeffs()), f"{name} failed positivity at w>=9.5"

    assert sp.simplify(sp.diff(sp.exp(-u) * (-P1.subs(w, x + u)), u) + sp.exp(-u) * P2.subs(w, x + u)) == 0
    assert sp.simplify(sp.diff(sp.exp(-u) * (P2.subs(w, x + u)), u) - sp.exp(-u) * P3.subs(w, x + u)) == 0

    chi0 = iv.mpf(2)
    f_chi0 = (iv.exp(2 * chi0) - iv.exp(-2 * chi0)) / 2 - 2 * chi0 - iv.exp(2 * chi0) / 4
    df_chi0 = iv.mpf("0.5") * iv.exp(2 * chi0) + iv.exp(-2 * chi0) - 2
    assert iv_lo(f_chi0) > 0 and iv_lo(df_chi0) > 0
    print("[exact] Verified P0, -P1, P2, -P3 > 0 on [9.5, inf), J1^ex, J2^ex, and boost-volume bound.")


def certify_ds4_past_lightcone():
    u_in = iv.mpf(11)
    I_ds = (
        iv.log(u_in)
        + iv.mpf(3) / u_in
        - iv.mpf(3) / (iv.mpf(2) * (u_in**2))
        + iv.mpf(1) / (iv.mpf(3) * (u_in**3))
        - iv.mpf(11) / iv.mpf(6)
    )
    V_ds = (iv.mpf(4) * iv.pi / iv.mpf(3)) * I_ds

    slabs_ds = [
        ("1.40", "1.50", "1.90", "9.5", "12.6", "1.0", "0.05"),
        ("1.50", "1.60", "2.00", "9.5", "12.4", "1.0", "0.05"),
        ("1.60", "1.70", "2.10", "9.5", "12.2", "1.0", "0.05"),
        ("1.70", "1.80", "2.20", "9.5", "12.1", "1.0", "0.05"),
        ("1.80", "1.90", "2.30", "9.5", "12.0", "1.0", "0.05"),
        ("1.90", "2.00", "2.40", "9.5", "11.9", "1.0", "0.05"),
        ("2.00", "2.10", "2.55", "9.5", "11.8", "1.0", "0.05"),
        ("2.10", "2.20", "2.65", "9.5", "11.7", "1.0", "0.05"),
        ("2.20", "2.30", "2.75", "9.5", "11.6", "1.0", "0.05"),
        ("2.30", "2.40", "2.85", "9.5", "11.6", "1.0", "0.05"),
        ("2.40", "2.50", "2.95", "9.5", "11.5", "1.0", "0.05"),
        ("2.50", "2.60", "3.05", "9.5", "11.5", "1.0", "0.05"),
    ]

    c_ds_total = iv.mpf(0)
    Lam0_ds_max = mp.mpf(0)
    prev_u1_r = sp.Integer(1)

    for idx, (u2_s, u1_s, u3_s, la_s, lb_s, c0_s, th_s) in enumerate(slabs_ds, start=1):
        u2_r, u1_r, u3_r = sp.Rational(u2_s), sp.Rational(u1_s), sp.Rational(u3_s)
        assert u2_r >= prev_u1_r and u2_r > 1 and u2_r < u1_r < u3_r < sp.Integer(11)
        prev_u1_r = u1_r
        u2 = iv.mpf(int(u2_r.p)) / iv.mpf(int(u2_r.q))
        u1 = iv.mpf(int(u1_r.p)) / iv.mpf(int(u1_r.q))
        u3 = iv.mpf(int(u3_r.p)) / iv.mpf(int(u3_r.q))
        la, lb, c0, th = iv.mpf(la_s), iv.mpf(lb_s), iv.mpf(c0_s), iv.mpf(th_s)
        assert iv_lo(la) >= mp.mpf("9.5")

        a_min = iv.mpf(1) / u1
        a_max = iv.mpf(1) / u2
        a_3 = iv.mpf(1) / u3
        k4 = (a_max / a_min) ** 4
        kA4 = (iv.mpf(1) / a_min) ** 4
        r3 = a_min / a_3
        r_in = u_in / u1
        Deta = u1 - u2
        R0 = (u2 - iv.mpf(1)) - Deta / iv.mpf(2)
        D3 = u3 - u1

        assert iv_lo(R0) > 0
        assert iv_lo(lb - k4 * la) > 0

        Delta_deep = (iv.mpf(1) - th) * iv.mpf(8) * (r3 ** (-4)) * (D3 / (c0 * Deta)) * (la / k4)
        dfac = (r3 ** (-4)) * (r_in ** 16) / (th ** 4)

        para = (
            kA4 * (k4**3) * J1_iv(la) / (iv.mpf(8) * (la**3))
            + (k4**4) * J1_iv(la) / (iv.mpf(8) * (la**3))
            + (k4**3) * (r3**16) * J1_iv(la) / (iv.mpf(8) * (la**3))
            + dfac * (k4**3) * (J1_iv(lb + Delta_deep) / (iv.mpf(8) * (la**3))) * iv.exp(-Delta_deep)
            + kA4 * (k4**7) * J2_iv(la) / (iv.mpf(64) * (la**6))
            + kA4 * (k4**6) * (r3**16) * J2_iv(la) / (iv.mpf(64) * (la**6))
            + kA4 * dfac * (k4**6) * (J2_iv(lb + Delta_deep) / (iv.mpf(64) * (la**6))) * iv.exp(-Delta_deep)
        )
        marg = P0_iv(la) - para
        assert iv_lo(marg) > 0

        c_k = (
            (iv.mpf(16) / iv.mpf(6)) * (marg**2) * iv.exp(iv.mpf(-2) * lb)
            * (iv.mpf(2) * iv.pi / iv.mpf(3)) * (a_min**4) * Deta * (R0**3)
            * (iv.sqrt(iv.mpf(6) * iv.pi) * (c0**2) * (a_min**2) * (Deta**2) / iv.mpf(16))
            * (iv.sqrt(lb / k4) - iv.sqrt(la))
            / (V_ds * iv.sqrt(V_ds))
        )
        Lam0_k = (
            (iv.mpf(24) * lb / (iv.pi * (a_min**4) * k4))
            * V_ds
            * ((iv.mpf(2) * iv.exp(iv.mpf(2)) / (c0 * Deta)) ** 4)
        )
        c_ds_total += c_k
        Lam0_ds_max = max(Lam0_ds_max, iv_hi(Lam0_k))

    c_ds_lb = iv_lo(c_ds_total)
    assert c_ds_lb > mp.mpf("8.4269e-12")
    assert Lam0_ds_max < mp.mpf("5.66e12")
    print(f"[bound] dS_4 past lightcone (12 slabs, z_in=10, lam_a=9.5):")
    print(f"        H^4 V_dS4 in [{fmt_down(iv_lo(V_ds), 13)}, {fmt_up(iv_hi(V_ds), 13)}]")
    print(f"        c_cone^(dS4) >= {fmt_down(c_ds_lb, 12)}, Lambda_0^(dS4) <= {fmt_up(Lam0_ds_max, 9)}")
    return {"c_ds_lb": c_ds_lb, "Lam0_ds_ub": Lam0_ds_max, "V_ds": V_ds}


def certify_general_gh_diamond():
    # Curvature-size and Christoffel thresholds on compact neighborhood K:
    #   M_R * tau_0^2 <= 1e-5,   sup_{B_{2*tau_0}(0)} ||Gamma(q)||_op * tau_0 <= 1e-3.
    kappa_R = iv.mpf("1e-5")
    eps_Gamma = iv.mpf("1e-3")
    A_iv = iv.mpf(64) * kappa_R
    assert iv_hi(A_iv) < mp.mpf("0.01")
    KF_tau0_sq = (
        (iv.mpf(16) / iv.mpf(3)) * kappa_R
        + ((iv.mpf(7) - iv.mpf(3) * A_iv) / ((iv.mpf(6) - iv.mpf(3) * A_iv) ** 2))
        * iv.mpf(1024) * (kappa_R**2)
    )

    eps_boost = iv.mpf(32) * KF_tau0_sq
    c_m_b = iv.sqrt((iv.mpf(1) - eps_boost) / (iv.mpf(1) + eps_boost))
    c_p_b = iv.sqrt((iv.mpf(1) + eps_boost) / (iv.mpf(1) - eps_boost))
    vol_hi_b = ((iv.mpf(1) + eps_boost) ** 2) * (c_p_b ** 3)
    vol_lo_b = ((iv.mpf(1) - eps_boost) ** 2) * (c_m_b ** 3)
    delta_I_derived = iv.mpf([min((vol_hi_b - 1).a, (1 - vol_lo_b).a), max((vol_hi_b - 1).b, (1 - vol_lo_b).b)])
    delta_R_derived = iv.mpf(64) * KF_tau0_sq

    eps_g = iv.mpf("0.005")
    delta_I = iv.mpf("0.02")
    delta_R = iv.mpf("0.01")
    assert iv_hi(eps_boost) <= iv_lo(eps_g)
    assert iv_hi(delta_I_derived) <= iv_lo(delta_I)
    assert iv_hi(delta_R_derived) <= iv_lo(delta_R)

    c_m = iv.sqrt((iv.mpf(1) - eps_g) / (iv.mpf(1) + eps_g))
    c_p = iv.sqrt((iv.mpf(1) + eps_g) / (iv.mpf(1) - eps_g))
    dV_m = (iv.mpf(1) - eps_g) ** 2
    dV_p = (iv.mpf(1) + eps_g) ** 2

    # Rigorous Theorem 5.8 Step 1 containment via Cauchy-Schwarz + Christoffel ODE:
    #   ||v_0||_E <= v_max = (1/sqrt(1-eps_g)) * sqrt(2) * (tau_0 / 10)
    #   ||x - y||_E <= v_max / (1 - eps_Gamma * (v_max / tau_0))
    #   |t_x| + |x_x|/c_- <= 0.25*tau_0 + sqrt(1 + 1/c_-^2) * ||x - y||_E < 0.46*tau_0 < 0.5*tau_0
    L_y_norm = iv.mpf(1) / iv.sqrt(iv.mpf(1) - eps_g)
    v_max_norm = L_y_norm * iv.sqrt(iv.mpf(2)) / iv.mpf(10)
    disp_norm = v_max_norm / (iv.mpf(1) - eps_Gamma * v_max_norm)
    diamond_radius_ub = iv.mpf("0.25") + iv.sqrt(iv.mpf(1) + iv.mpf(1) / (c_m**2)) * disp_norm
    assert iv_hi(diamond_radius_ub) < mp.mpf("0.46")

    # Verify any a, b in U have ||q(b)||_E <= 1.5*tau_0 in a-RNC, so I_{eta_+}(0, q(b)) subset B_{2*tau_0}(0):
    ab_euclid = iv.sqrt(iv.mpf(1) + c_p**2)
    qb_norm_ub = iv.sqrt(iv.mpf(1) + eps_g) * ab_euclid / (iv.mpf(1) - eps_Gamma * ab_euclid)
    assert iv_hi(qb_norm_ub) < mp.mpf("1.5")
    assert iv_hi(((iv.mpf(1) + c_p) / iv.mpf(2)) * qb_norm_ub) < mp.mpf("2.0")

    # Step 3 parasitic bounds with EXACT corrected Delta_lam_shift and EXACT Jacobian F_V:
    #   lambda_g(x, v) >= (1-delta_I)(1-delta_R)^2 * (pi/24)*eps*rho*(tau^4 + 4*tau^3*t_2)
    #   lambda_g(x, y) <= (1+delta_I) * (pi/24)*eps*rho*tau^4
    #   => Delta_lam_+(v) >= max(0, s_2 - Delta_lam_shift), where:
    #        s_2 = (1-delta_R)^2 * 4*(lam_g^min / tau) * t_2
    #        Delta_lam_shift = ((1+delta_I)/(1-delta_I) - (1-delta_R)^2) * lb_gh
    #        F_V = dV_p / ((1 - delta_I) * (1 - delta_R)^8)
    la_gh = iv.mpf("9.5")
    lb_gh = iv.mpf("11.5")
    k4_rnc = (iv.mpf(1) + delta_I) / (iv.mpf(1) - delta_I)
    assert iv_lo(lb_gh - k4_rnc * la_gh) > 0

    Delta_lam_shift = (k4_rnc - (iv.mpf(1) - delta_R) ** 2) * lb_gh
    shift_exp = iv.exp(Delta_lam_shift)
    F_V = dV_p / ((iv.mpf(1) - delta_I) * ((iv.mpf(1) - delta_R) ** 8))

    B1_gh = shift_exp * F_V * (k4_rnc ** 3) * J1_iv(la_gh) / (iv.mpf(8) * (la_gh ** 3))
    B2_gh = (shift_exp ** 2) * (F_V ** 2) * (k4_rnc ** 6) * J2_iv(la_gh) / (iv.mpf(64) * (la_gh ** 6))
    marg_gh = P0_iv(la_gh) - (iv.mpf(2) * B1_gh + B2_gh)
    assert iv_lo(marg_gh) > 498

    psi2_sq_gh = (iv.mpf(16) / iv.mpf(6)) * (marg_gh ** 2) * iv.exp(iv.mpf(-2) * lb_gh)
    vol_Y_norm = dV_m * (iv.pi / iv.mpf(3)) * ((c_m / iv.mpf(8)) ** 3)
    vol_x_norm = (
        dV_m
        * (iv.pi / iv.mpf(800))
        * iv.sqrt(iv.mpf(24) / (iv.pi * (iv.mpf(1) - delta_I)))
        * (iv.sqrt(lb_gh / k4_rnc) - iv.sqrt(la_gh))
    )
    V_U_ub_norm = dV_p * (c_p ** 3) * (iv.pi / iv.mpf(24))
    c_GH_iv = psi2_sq_gh * vol_Y_norm * vol_x_norm / (V_U_ub_norm * iv.sqrt(V_U_ub_norm))
    c_GH_lb = iv_lo(c_GH_iv)

    Lam0_GH_iv = (iv.mpf(24) * lb_gh / (iv.pi * (iv.mpf(1) + delta_I))) * V_U_ub_norm * ((iv.mpf(10) * iv.exp(iv.mpf(2))) ** 4)
    Lam0_GH_ub = iv_hi(Lam0_GH_iv)

    assert c_GH_lb > mp.mpf("7.243e-9")
    assert Lam0_GH_ub < mp.mpf("3.45e8")
    print(f"[bound] General 4D GH diamond U = I_g(q_0, p_0) (lam_a=9.5, lam_b=11.5):")
    print(f"        K_F*tau_0^2 <= {fmt_up(iv_hi(KF_tau0_sq), 6)}, eps_boost <= {fmt_up(iv_hi(eps_boost), 6)}")
    print(f"        delta_I <= {fmt_up(iv_hi(delta_I_derived), 6)}, delta_R <= {fmt_up(iv_hi(delta_R_derived), 6)}")
    print(f"        containment <= {fmt_up(iv_hi(diamond_radius_ub), 6)} * tau_0 < 0.5 * tau_0")
    print(f"        Delta_lam_shift <= {fmt_up(iv_hi(Delta_lam_shift), 6)}, F_V <= {fmt_up(iv_hi(F_V), 6)}")
    print(f"        2*B1+B2 <= {fmt_up(iv_hi(2*B1_gh+B2_gh), 6)}, margin >= {fmt_down(iv_lo(marg_gh), 8)}")
    print(f"        c_GH >= {fmt_down(c_GH_lb, 12)}, Lambda_0^GH <= {fmt_up(Lam0_GH_ub, 9)}")
    return {"c_GH_lb": c_GH_lb, "Lam0_GH_ub": Lam0_GH_ub, "KF_tau0_sq_ub": iv_hi(KF_tau0_sq)}


def main():
    t0 = time.time()
    certify_monotone_lemma()
    r_ds = certify_ds4_past_lightcone()
    r_gh = certify_general_gh_diamond()
    print(f"\nALL CURVED-SPACETIME CERTIFICATES PASSED in {time.time() - t0:.2f}s.")
    return r_ds, r_gh


if __name__ == "__main__":
    main()


def diagnostic_anisotropic_weyl_boost():
    """Diagnostic cross-check of Lemma 5.6 on an anisotropic (non-Lorentz-invariant)
    Weyl curvature tensor (Schwarzschild tidal tensor in RNC):
      R_{0303} = -2K, R_{0101} = R_{0202} = +K, R_{1212} = +2K, R_{1313} = R_{2323} = -K
    Explicitly evaluates the matrix operator norm ||g_hat(q_hat) - eta||_op of the
    leading RNC metric perturbation h_{mu nu}(q) = -(1/3) R_{mu alpha nu beta} q^alpha q^beta
    boosted to the rest frame across chi in {0, 2, 5, 10} at K * tau_0^2 = 1e-5.
    """
    import numpy as np
    K = 1e-5
    tau0 = 1.0
    # Build Riemann tensor R_{mu alpha nu beta} with standard symmetries
    R = np.zeros((4, 4, 4, 4))
    pairs = [
        ((0, 3), (0, 3), -2 * K),
        ((0, 1), (0, 1), +K),
        ((0, 2), (0, 2), +K),
        ((1, 2), (1, 2), +2 * K),
        ((1, 3), (1, 3), -K),
        ((2, 3), (2, 3), -K),
    ]
    for (a, b), (c, d), val in pairs:
        for (i, j), s1 in [((a, b), 1), ((b, a), -1)]:
            for (k, l), s2 in [((c, d), 1), ((d, c), -1)]:
                R[i, j, k, l] = s1 * s2 * val
                R[k, l, i, j] = s1 * s2 * val

    max_op = 0.0
    for chi in [0.0, 2.0, 5.0, 10.0]:
        tau = tau0 / np.cosh(chi)
        L_inv = np.array([
            [np.cosh(chi), 0, 0, np.sinh(chi)],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [np.sinh(chi), 0, 0, np.cosh(chi)],
        ])
        qh = np.array([0.5 * tau, 0.25 * tau, 0.15 * tau, 0.2 * tau])
        q = L_inv @ qh
        h_lab = -(1.0 / 3.0) * np.einsum("manb,a,b->mn", R, q, q)
        h_hat = L_inv.T @ h_lab @ L_inv
        op_norm = float(np.linalg.norm(h_hat, ord=2))
        max_op = max(max_op, op_norm)
    assert max_op < 1e-4, f"Anisotropic Weyl boost norm exceeded 1e-4: {max_op}"
    print(f"[diagnostic] Anisotropic Weyl (Schwarzschild tidal) boost check (chi in {{0,2,5,10}}): max ||h_hat||_op = {max_op:.3e} < 1e-4 [PASS]")
    return max_op
