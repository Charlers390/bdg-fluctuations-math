"""Unit tests for Paper A analytical kernels, boost factors, and MYZ asymptotic identities.

Compatible with both `unittest` (`python -m unittest discover -s tests -v`) and `pytest` (`python -m pytest -v`).
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import integrate

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bdg_fluctuations.kernels import (
    C2_STRONG_SMEARING,
    C4_STRONG_SMEARING,
    C_4,
    W1_poisson_kernel,
    W2_poisson_kernel,
    _certify_ic_decimal_interval_4d,
    antipodal_4d_overlap_volume,
    b2_exact,
    b_j3_regions_2d_quadrature,
    b_j6c_2d_quadrature,
    boost_factor_4d_exact,
    check_mean_cancellation,
    cov_n_f_2d_exact,
    dc_km1m2_at_zero_4d,
    f_smeared,
    f_smeared_uniform_abs_bound,
    analytic_endpt_uniform_bound_4d,
    certified_continuum_shared_endpoint_positivity_4d,
    certified_gap3_uniform_positivity_4d,
    certify_last_penrose_k2_timelike_positivity_4d,
    analyze_j6c_bulk_all_k_asymptotics_4d,
    joint_connected_overlap_kernel,
    p_diamond_4d_volume_density,
    phi4_exact,
    gamma_half_over_factorial,
    get_bdg_coefficients,
    i_tilde_half_moment_4d,
    j1_asymptotic_2d,
    j1_exact_quadrature_2d,
    j4_causal_chain_asymptotic,
    j4_causal_chain_coef_quadrature,
    j6c_two_inside_a_sobol_4d,
    j6c_two_inside_c_closed_kernel_4d,
    j6c_two_inside_c_coeff_4d,
    j6c_two_inside_c_second_order_kernel_4d,
    joint_connected_overlap_kernel,
    joint_overlap_kernel,
    mean_bdg_action_2d_exact,
    myz_log_coefficients_2d_exact,
    myz_to_bdg_dictionary,
    p4_subinterval_density,
    p_diamond_4d_volume_density,
    phi4_exact,
    phi4_j3_nested_exact_local,
    phi4_j3_nested_quadrature,
    q_tilde_overlap_poly_4d,
    shared_endpoint_lightcone_overlap_4d,
    truncated_mellin_half_moment_4d,
    verify_10_strata_fubini_direct_4d,
    verify_cone_stratum_recombination_4d,
    diagnose_j6c_cross_strata_4d,
    verify_theorem_3_5_angular_and_kernel_bounds_4d,
)


class TestStep1Asymptotics(unittest.TestCase):
    """Test suite for Paper A analytical derivations and independent numerical quadratures."""

    def test_rapidity_rectangle_integral_closed_form_against_split_quadrature(self) -> None:
        """Regression-test the exact integral of exp(2 min(x,y)) on unequal/equal rectangles.

        The numerical quadrature is split along the diagonal x=y to keep each integrand smooth.
        """
        def split_quad(A: float, B: float) -> float:
            if A <= B:
                lower, _ = integrate.dblquad(
                    lambda y, x: math.exp(2.0 * y), 0.0, A, lambda x: 0.0, lambda x: x,
                    epsabs=1e-11, epsrel=1e-11,
                )
                upper, _ = integrate.dblquad(
                    lambda y, x: math.exp(2.0 * x), 0.0, A, lambda x: x, lambda x: B,
                    epsabs=1e-11, epsrel=1e-11,
                )
            else:
                lower, _ = integrate.dblquad(
                    lambda x, y: math.exp(2.0 * x), 0.0, B, lambda y: 0.0, lambda y: y,
                    epsabs=1e-11, epsrel=1e-11,
                )
                upper, _ = integrate.dblquad(
                    lambda x, y: math.exp(2.0 * y), 0.0, B, lambda y: y, lambda y: A,
                    epsabs=1e-11, epsrel=1e-11,
                )
            return lower + upper

        for A, B in ((0.0, 1.3), (0.2, 1.3), (1.3, 0.2), (0.7, 0.7), (2.0, 0.05)):
            a, d = min(A, B), abs(A - B)
            exact = 0.5 * math.exp(2.0 * a) * (1.0 + d) - 0.5 * (1.0 + A + B)
            self.assertAlmostEqual(split_quad(A, B), exact, delta=2e-10 * max(1.0, abs(exact)))


    def test_myz_dictionary_and_mean_cancellation(self) -> None:
        """Verify MYZ <-> BDG coefficient dictionary, dual mean cancellation, and 2D 0th/1st/log moments."""
        for d in (2, 4):
            d_info = myz_to_bdg_dictionary(d)
            self.assertLess(d_info["max_abs_diff"], 5e-15)
            cancel = check_mean_cancellation(d)
            self.assertLess(abs(cancel["bulk_cancellation_sum"]), 1e-14)
            self.assertLess(abs(cancel["zeroth_order_sum"]), 1e-14)

            for eps in (1.0, 0.5, 0.2):
                if d == 2:
                    m0_int, _ = integrate.quad(
                        lambda mu: float(W1_poisson_kernel(mu, d=2, eps=eps)),
                        0.0,
                        np.inf,
                        epsabs=1e-13,
                        epsrel=1e-13,
                    )
                    m1_int, _ = integrate.quad(
                        lambda mu: mu * float(W1_poisson_kernel(mu, d=2, eps=eps)),
                        0.0,
                        np.inf,
                        epsabs=1e-13,
                        epsrel=1e-13,
                    )
                    self.assertLess(abs(m0_int), 1e-13)
                    self.assertLess(abs(m1_int), 1e-13)
                else:
                    val_int, _ = integrate.quad(
                        lambda s: 2.0 * float(W1_poisson_kernel(s * s, d=4, eps=eps)),
                        0.0,
                        np.inf,
                        epsabs=1e-13,
                        epsrel=1e-13,
                    )
                    self.assertLess(abs(val_int), 1e-13)

    def test_smeared_normalization_and_2d_diamond_expectation(self) -> None:
        """Verify that W_1^{(2)}(mu; eps) integrates directly to <tilde{F}_eps^{(2)}> = -eps*N_bar + 1 - e^{-eps*N_bar}."""
        for eps in (1.0, 0.6, 0.25):
            a_n, _ = get_bdg_coefficients(2, eps=eps)
            self.assertAlmostEqual(a_n, eps, places=15)
            for n_bar in (5.0, 20.0):
                def integrand(mu: float) -> float:
                    u = mu / n_bar
                    return float(W1_poisson_kernel(mu, d=2, eps=eps)) * ((1.0 + u) * math.log(1.0 / u) - 2.0 * (1.0 - u))

                f_mean_quad, _ = integrate.quad(integrand, 0.0, n_bar, epsabs=1e-13, epsrel=1e-13)
                f_mean_quad *= n_bar
                f_mean_exact = -eps * n_bar + 1.0 - math.exp(-eps * n_bar)
                self.assertAlmostEqual(f_mean_quad, f_mean_exact, places=11)

                s_mean_exact = float(mean_bdg_action_2d_exact(n_bar, eps=eps))
                self.assertAlmostEqual(a_n * n_bar + f_mean_quad, s_mean_exact, places=11)

    def test_fixed_eps_vs_fixed_lk_covariance_derivative(self) -> None:
        """Verify Campbell-Mecke covariance at fixed eps vs chain-rule shift at fixed physical scale l_k."""
        n_bar = 12.0
        eps = 0.4
        h = 1e-6

        def f_mean(nb: float, ep: float) -> float:
            return -ep * nb + 1.0 - math.exp(-ep * nb)

        d_f_d_nb_fixed_eps = (f_mean(n_bar + h, eps) - f_mean(n_bar - h, eps)) / (2.0 * h)
        cov_fd = n_bar * d_f_d_nb_fixed_eps
        cov_ex = float(cov_n_f_2d_exact(n_bar, eps=eps))
        self.assertAlmostEqual(cov_fd, cov_ex, places=8)

        n_k_bar = eps * n_bar
        d_f_total_fixed_lk = (
            f_mean(n_bar + h, n_k_bar / (n_bar + h)) - f_mean(n_bar - h, n_k_bar / (n_bar - h))
        ) / (2.0 * h)
        d_f_d_eps_fixed_nb = (f_mean(n_bar, eps + h) - f_mean(n_bar, eps - h)) / (2.0 * h)
        self.assertAlmostEqual(n_bar * d_f_total_fixed_lk, 0.0, places=10)
        self.assertAlmostEqual(cov_ex - eps * d_f_d_eps_fixed_nb, n_bar * d_f_total_fixed_lk, places=8)

    def test_4d_boost_factors_diamond_and_cone(self) -> None:
        """Verify closed-form 4D boost factors G_4 / V^{3/2} for causal diamond and past light cone."""
        d_res = boost_factor_4d_exact("diamond", T=2.5)
        c_res = boost_factor_4d_exact("cone", T=2.5)
        self.assertAlmostEqual(d_res["G4_over_V32"], math.sqrt(6.0 * math.pi) / 3.0, places=15)
        self.assertAlmostEqual(c_res["G4_over_V32"], 4.0 * math.sqrt(3.0 * math.pi) / 15.0, places=15)
        self.assertAlmostEqual(
            c_res["G4_over_V32"] / d_res["G4_over_V32"],
            2.0 * math.sqrt(2.0) / 5.0,
            places=15,
        )

    def test_b2_exact_and_strong_smearing_limit(self) -> None:
        """Verify b_2(eps) = 24*eps^3/(2-eps)^5 against discrete series sum and strong-smearing limit."""
        for eps in (1.0, 0.6, 0.25, 0.1):
            n_max = int(max(300, math.ceil(100.0 / eps)))
            n_vals = np.arange(n_max + 1)
            f2 = f_smeared(n_vals, d=2, eps=eps)
            b2_sum = float(np.sum(f2 ** 2))
            b2_ex = float(b2_exact(eps))
            self.assertAlmostEqual(b2_sum / b2_ex, 1.0, places=12)

        eps_small = 1e-6
        ratio = float(b2_exact(eps_small)) / (eps_small ** 3)
        self.assertAlmostEqual(ratio, C2_STRONG_SMEARING, places=5)
        self.assertAlmostEqual(ratio, C2_STRONG_SMEARING + (15.0 / 8.0) * eps_small, places=10)

    def test_phi4_exact_and_strong_smearing_limit(self) -> None:
        """Verify Phi_4(eps) = 70*sqrt(pi)*eps^{5/2}(eps^2+2eps+3)/(2-eps)^{13/2} against series and quadrature."""
        self.assertAlmostEqual(C4_STRONG_SMEARING, 4.112437013066485, places=14)
        for eps in (1.0, 0.7, 0.3, 0.1):
            n_max = int(max(350, math.ceil(110.0 / eps)))
            n_vals = np.arange(n_max + 1)
            f4 = f_smeared(n_vals, d=4, eps=eps)
            weights = gamma_half_over_factorial(n_vals)
            phi4_sum = float(np.sum((f4 ** 2) * weights))
            phi4_ex = float(phi4_exact(eps))
            self.assertAlmostEqual(phi4_sum / phi4_ex, 1.0, places=11)

        self.assertAlmostEqual(float(phi4_exact(1.0)), 420.0 * math.sqrt(math.pi), places=12)

        eps_small = 1e-6
        ratio = float(phi4_exact(eps_small)) / (eps_small ** 2.5)
        self.assertAlmostEqual(ratio, C4_STRONG_SMEARING, places=4)
        c4_sub = 1645.0 * math.sqrt(2.0 * math.pi) / 256.0
        self.assertAlmostEqual(ratio, C4_STRONG_SMEARING + c4_sub * eps_small, places=10)

    def test_j1_2d_quadrature_convergence(self) -> None:
        """Verify that exact 1+1D diamond quadrature for J^1 matches the asymptotic expansion."""
        for eps in (1.0, 0.5):
            n_bar = 1.0e5
            q_val = j1_exact_quadrature_2d(n_bar, eps=eps)
            a_val = float(j1_asymptotic_2d(n_bar, eps=eps, include_finite_const=True))
            rel_err = abs(q_val - a_val) / q_val
            self.assertLess(rel_err, 5.0e-4)

    def test_joint_overlap_kernel_limits_and_shift_operator(self) -> None:
        """Verify disjoint limit, complete-overlap limit, and differential shift operator of K_{m1, m2}."""
        for d in (2, 4):
            eps = 0.55
            mu1, mu2 = 1.4, 2.1
            k_disjoint = float(joint_overlap_kernel(mu1, mu2, 0.0, 0, 0, d=d, eps=eps))
            w1_prod = float(W1_poisson_kernel(mu1, d=d, eps=eps)) * float(W1_poisson_kernel(mu2, d=d, eps=eps))
            self.assertAlmostEqual(k_disjoint, w1_prod, places=14)
            self.assertAlmostEqual(float(joint_connected_overlap_kernel(mu1, mu2, 0.0, 0, 0, d=d, eps=eps)), 0.0, places=14)

            k_same = float(joint_overlap_kernel(mu1, mu1, mu1, 0, 0, d=d, eps=eps))
            w2_val = float(W2_poisson_kernel(mu1, d=d, eps=eps))
            self.assertAlmostEqual(k_same, w2_val, places=14)

        eps = 0.5
        mu1, mu2, c = 1.7, 2.2, 0.8
        h = 1e-3
        k00 = lambda x1, x2: float(joint_overlap_kernel(x1, x2, c, 0, 0, d=4, eps=eps))
        d1_fd = (-k00(mu1 + 2 * h, mu2) + 8.0 * k00(mu1 + h, mu2) - 8.0 * k00(mu1 - h, mu2) + k00(mu1 - 2 * h, mu2)) / (12.0 * h)
        d2_fd = (-k00(mu1 + 2 * h, mu2) + 16.0 * k00(mu1 + h, mu2) - 30.0 * k00(mu1, mu2) + 16.0 * k00(mu1 - h, mu2) - k00(mu1 - 2 * h, mu2)) / (12.0 * h * h)
        k20_fd = k00(mu1, mu2) + 2.0 * d1_fd + d2_fd
        k20_ex = float(joint_overlap_kernel(mu1, mu2, c, 2, 0, d=4, eps=eps))
        self.assertAlmostEqual(k20_ex, k20_fd, places=8)

    def test_2d_myz_log_coefficients_independent_quadrature(self) -> None:
        """Verify b_{J^3, spacelike}(eps), b_{J^3, nested}(eps), Taylor coefficients, and 16-state b_{J^6_c}(eps)."""
        for eps in (1.0, 0.5, 0.25):
            exact = myz_log_coefficients_2d_exact(eps)
            j3_quad = b_j3_regions_2d_quadrature(eps)

            self.assertAlmostEqual(j3_quad["b_J3_spacelike_quad"] / exact["b_J3_spacelike"], 1.0, places=10)
            self.assertAlmostEqual(j3_quad["b_J3_nested_quad"] / exact["b_J3_nested"], 1.0, places=10)
            self.assertLess(abs(j3_quad["b_J3_total_quad"]), 1e-11)

            self.assertAlmostEqual(j3_quad["b_J3_spacelike_conn_quad"] / exact["b_J3_spacelike_conn"], 1.0, places=10)
            self.assertAlmostEqual(j3_quad["b_J3_nested_conn_quad"] / exact["b_J3_nested_conn"], 1.0, places=10)
            self.assertLess(abs(j3_quad["b_J3_conn_total_quad"]), 1e-11)

            b_j6c_num = b_j6c_2d_quadrature(eps)
            self.assertAlmostEqual(b_j6c_num / exact["b_J6_c"], 1.0, places=11)

        eps_s = 1e-3
        b_conn_ex = myz_log_coefficients_2d_exact(eps_s)["b_J3_spacelike_conn"]
        taylor_3 = 1.5 * (eps_s ** 3)
        taylor_4 = taylor_3 + (15.0 / 8.0) * (eps_s ** 4)
        taylor_5 = taylor_4 + (15.0 / 8.0) * (eps_s ** 5)
        self.assertAlmostEqual((b_conn_ex - taylor_3) / (eps_s ** 4), 15.0 / 8.0, places=2)
        self.assertAlmostEqual(b_conn_ex / taylor_5, 1.0, places=8)

    def test_4d_nested_shared_endpoint_and_causal_chain(self) -> None:
        """Verify 3+1D Alexandrov sub-interval density p_4(xi), nested integral Phi_{4, J3, nested},
        independent quadrature of J^4 in d=2 and d=4, and exact closed-form antipodal 4D intersection.
        """
        norm_p4, _ = integrate.quad(lambda xi: float(p4_subinterval_density(xi)), 0.0, 1.0, epsabs=1e-13, epsrel=1e-13)
        mean_xi, _ = integrate.quad(lambda xi: xi * float(p4_subinterval_density(xi)), 0.0, 1.0, epsabs=1e-13, epsrel=1e-13)
        self.assertAlmostEqual(norm_p4, 1.0, places=13)
        self.assertAlmostEqual(mean_xi, 0.05, places=13)

        phi4_ne_ex = phi4_j3_nested_exact_local()
        phi4_ne_quad = phi4_j3_nested_quadrature(1.0, connected=False)
        self.assertAlmostEqual(phi4_ne_quad / phi4_ne_ex, 1.0, places=11)
        self.assertAlmostEqual(phi4_ne_ex / float(phi4_exact(1.0)), -4.0 / 315.0, places=14)

        c_01 = phi4_j3_nested_quadrature(0.1, connected=True) / (0.1 ** 2.5)
        c_005 = phi4_j3_nested_quadrature(0.05, connected=True) / (0.05 ** 2.5)
        self.assertTrue(-1.0 < c_01 < -0.4)
        self.assertTrue(-1.0 < c_005 < -0.4)

        for eps in (1.0, 0.5, 0.25):
            j4_2d_quad = j4_causal_chain_coef_quadrature(d=2, eps=eps)
            j4_2d_ex = float(j4_causal_chain_asymptotic(1.0, d=2, eps=eps))
            self.assertAlmostEqual(j4_2d_quad, j4_2d_ex, places=11)

            j4_4d_quad = j4_causal_chain_coef_quadrature(d=4, eps=eps)
            j4_4d_ex = float(j4_causal_chain_asymptotic(1.0, d=4, eps=eps))
            self.assertAlmostEqual(j4_4d_quad, j4_4d_ex, places=11)

        anti = antipodal_4d_overlap_volume(t0=1.0, r0=0.99)
        expected_closed = math.pi * (0.01 ** 4) * (3.0 - 0.02) / 24.0
        self.assertAlmostEqual(anti["V_cap_closed_form"], expected_closed, places=20)
        rel_err_anti = abs(anti["V_cap_quad"] - anti["V_cap_closed_form"]) / anti["V_cap_closed_form"]
        self.assertLess(rel_err_anti, 1.0e-13)
        self.assertLess(anti["V_cap_quad_err"], 1.0e-18)
        self.assertGreater(anti["V_cap_closed_form"], 3.8e-9)
        self.assertAlmostEqual(anti["V_cap_closed_form"] / anti["V_cap_asymptotic_pi_over_8_d0_4"], 1.0, delta=1e-2)
        anti_boosted = antipodal_4d_overlap_volume(t0=1.0, r0=0.9999)
        self.assertAlmostEqual(
            anti_boosted["V_cap_closed_form"] / anti_boosted["V_cap_asymptotic_pi_over_8_d0_4"],
            1.0 - (2.0 * 1.0e-4) / 3.0,
            places=14,
        )
        self.assertAlmostEqual(anti_boosted["V_cap_closed_form"] / anti_boosted["V_cap_asymptotic_pi_over_8_d0_4"], 1.0, delta=1e-4)

    def test_4d_first_order_overlap_derivative_and_moments(self) -> None:
        """Verify corrected tilde{Q}_m(t; eps), d/dc K_{m1, m2}|_{c=0}, and half-integer moments tilde{I}_m(eps)."""
        for t in (0.5, 1.3, 2.7):
            q1_local = float(q_tilde_overlap_poly_4d(t, 1, eps=1.0))
            q2_local = float(q_tilde_overlap_poly_4d(t, 2, eps=1.0))
            self.assertAlmostEqual(q1_local, 12.0 * t * t - 72.0 * t + 75.0, places=12)
            self.assertAlmostEqual(q2_local, 24.0 * t - 72.0, places=12)

        eps = 0.42
        mu1, mu2 = 1.5, 2.3
        h = 1.0e-4
        for m1 in (0, 1, 2):
            for m2 in (0, 1, 2):
                kc = lambda c_val: float(joint_overlap_kernel(mu1, mu2, c_val, m1, m2, d=4, eps=eps))
                dc_fd = (-25.0 * kc(0.0) + 48.0 * kc(h) - 36.0 * kc(2.0 * h) + 16.0 * kc(3.0 * h) - 3.0 * kc(4.0 * h)) / (12.0 * h)
                dc_ex = float(dc_km1m2_at_zero_4d(mu1, mu2, m1, m2, eps=eps))
                self.assertAlmostEqual(dc_fd / dc_ex, 1.0, places=8)

        for m in (0, 1, 2):
            for ep in (1.0, 0.6, 0.25):
                quad_val, _ = integrate.quad(
                    lambda s: 2.0 * math.exp(-ep * s * s) * float(q_tilde_overlap_poly_4d(ep * s * s, m, eps=ep)),
                    0.0,
                    15.0 / math.sqrt(ep),
                    epsabs=1e-12,
                    epsrel=1e-12,
                )
                exact_val = (ep ** -0.5) * i_tilde_half_moment_4d(m, eps=ep)
                self.assertAlmostEqual(quad_val / exact_val, 1.0, places=11)

    def test_4d_lightcone_paraboloid_intersection_and_bounds(self) -> None:
        """Verify Theorem 3.5: all-angle bisector lightcone paraboloid intersection, S^2 spherical integral bound,
        uniform K_{0,0}^{conn} envelope, and eps^{5/2} radial-rapidity-angle scaling.
        """
        # 1. Identical intervals (delta_v = 0, L1 = L2, tau1 = tau2): V_cap_quad = c_4 * tau^4
        for tau, L in ((0.7, 2.0), (1.2, 4.5)):
            res_same = shared_endpoint_lightcone_overlap_4d(tau, tau, L, L, 0.0)
            self.assertAlmostEqual(res_same["V_cap_quad"], C_4 * (tau ** 4), places=13)
            self.assertEqual(res_same["V_cap_quad_err"], 0.0)
            self.assertLessEqual(res_same["V_cap_quad"], res_same["V_cap_bound"] * (1.0 + 1e-12))

        # 2. Collinear nested intervals (delta_v = 0, L2 < L1, delta2 < delta1): I(y2, 0) subset I(y1, 0), so V_cap = c_4 * tau2^4
        tau1, L1 = 1.0, 3.0
        L2 = 1.8
        delta2 = 0.2
        tau2 = math.sqrt(L2 * delta2)
        res_nested = shared_endpoint_lightcone_overlap_4d(tau1, tau2, L1, L2, 0.0)
        self.assertAlmostEqual(res_nested["V_cap_quad"] / (C_4 * (tau2 ** 4)), 1.0, places=9)

        # 3. Non-collinear intervals (delta_v > 0): strictly positive V_cap_quad bounded by V_cap_bound
        for dv in (0.05, 0.2, 0.8, 2.5):
            res_dv = shared_endpoint_lightcone_overlap_4d(0.6, 0.7, 3.0, 3.5, dv)
            self.assertGreater(res_dv["V_cap_quad"], 0.0)
            self.assertLess(res_dv["V_cap_quad_err"], 1e-7)
            self.assertLessEqual(res_dv["V_cap_quad"], res_dv["V_cap_bound"] * (1.0 + 1e-9))

        # 4. Theorem 3.5 finite-grid angular/kernel diagnostics and radial scaling check
        thm35 = verify_theorem_3_5_angular_and_kernel_bounds_4d()
        self.assertLess(thm35["antipodal_bisector_rel_err"], 1.0e-4)

        for item in thm35["angular_s2_checks"]:
            self.assertLessEqual(item["int_V_cap_s2"], item["int_V_bound_s2"] * (1.0 + 1e-12))
            self.assertLess(item["normalized_cap_over_scale"], 5.0)

        self.assertEqual(len(thm35["angular_s2_checks"]), 7)
        self.assertEqual(thm35["C_00_analytic_fraction"], "11660/9")
        self.assertAlmostEqual(thm35["C_00_analytic"], 11660.0 / 9.0, places=12)
        self.assertLess(thm35["single_vertex_diamond_functional"]["max_abs_err_vs_quad"], 1.0e-13)
        self.assertLess(thm35["sampled_max_k00_envelope_ratio"], 250.0)
        scaled_vals = [row["scaled_over_eps_5_2"] for row in thm35["eps_5_2_envelope_scaling_checks"]]
        self.assertLess((max(scaled_vals) - min(scaled_vals)) / min(scaled_vals), 1.0e-12)

    def test_4d_j6c_two_inside_c_and_cross_strata_diagnostics(self) -> None:
        """Verify 4D diamond pair-volume density, selected Two-Inside kernels and quadrature diagnostics, truncated
        Mellin moments, and finite-grid remainder checks (not a global remainder certificate).
        """
        # 1. P_{diamond, 4}(u) integrates to 1/20 on (0, 1)
        p_int, _ = integrate.quad(lambda u: float(p_diamond_4d_volume_density(u)), 0.0, 1.0, epsabs=1e-13, epsrel=1e-13)
        self.assertAlmostEqual(20.0 * p_int, 1.0, places=12)

        # 2. Verify closed-form T(xi) (1st chaos) and T_2(xi) (2nd chaos) against direct t-integrals at xi = 0.35
        xi_test = 0.35
        def p_poly(t: float) -> float:
            return (-4.0 + 36.0 * t - 32.0 * t * t + (16.0 / 3.0) * (t ** 3)) / math.sqrt(6.0)

        def r_poly(t: float) -> float:
            return (40.0 - 100.0 * t + 48.0 * t * t - (16.0 / 3.0) * (t ** 3)) / math.sqrt(6.0)

        def s_poly(t: float) -> float:
            return (-140.0 + 196.0 * t - 64.0 * t * t + (16.0 / 3.0) * (t ** 3)) / math.sqrt(6.0)

        t_quad, _ = integrate.quad(
            lambda t: (t ** 1.5) * math.exp(-(1.0 + xi_test) * t) * r_poly(t) * (
                2.0 * p_poly(xi_test * t) + xi_test * t * r_poly(xi_test * t)
            ),
            0.0,
            np.inf,
            epsabs=1e-13,
            epsrel=1e-13,
        )
        t_closed = float(j6c_two_inside_c_closed_kernel_4d(xi_test))
        self.assertAlmostEqual(t_quad / t_closed, 1.0, places=11)

        t2_quad, _ = integrate.quad(
            lambda t: (t ** 1.5) * math.exp(-(1.0 + xi_test) * t) * s_poly(t) * (
                p_poly(xi_test * t)
                + 2.0 * xi_test * t * r_poly(xi_test * t)
                + 0.5 * (xi_test * t) ** 2 * s_poly(xi_test * t)
            ),
            0.0,
            np.inf,
            epsabs=1e-13,
            epsrel=1e-13,
        )
        t2_closed = float(j6c_two_inside_c_second_order_kernel_4d(xi_test))
        self.assertAlmostEqual(t2_quad / t2_closed, 1.0, places=11)

        # 3. Verify I_C quadrature, reported float64 interval estimate, Decimal-certified outward float64 enclosure, and 2nd-order I_C^{(2)}
        ic_res = j6c_two_inside_c_coeff_4d()
        self.assertAlmostEqual(ic_res["I_C_quadrature"], -0.07956220048097, places=10)
        self.assertAlmostEqual(ic_res["I_C_second_order_quadrature"], -0.01226312787574, places=10)
        self.assertIn("subdivision_nextafter", ic_res["I_C_interval_method"])
        self.assertLess(ic_res["I_C_estimate_lower"], ic_res["I_C_quadrature"])
        self.assertLess(ic_res["I_C_quadrature"], ic_res["I_C_estimate_upper"])
        self.assertLess(ic_res["I_C_estimate_upper"], -0.0675)
        self.assertIsInstance(ic_res["I_C_decimal_certified_lower"], float)
        self.assertIsInstance(ic_res["I_C_decimal_certified_upper"], float)
        self.assertEqual(ic_res["I_C_decimal_subintervals"], 1250)
        self.assertEqual(ic_res["I_C_decimal_endpoint_type"], "float64_outward_expanded_from_decimal36")
        self.assertAlmostEqual(ic_res["I_C_decimal_certified_lower"], -0.0831497927407682, places=15)
        self.assertAlmostEqual(ic_res["I_C_decimal_certified_upper"], -0.0759889787054887, places=15)
        self.assertLess(ic_res["I_C_decimal_certified_lower"], ic_res["I_C_quadrature"])
        self.assertLess(ic_res["I_C_quadrature"], ic_res["I_C_decimal_certified_upper"])
        width_1250 = ic_res["I_C_decimal_certified_upper"] - ic_res["I_C_decimal_certified_lower"]
        self.assertGreater(width_1250, 0.0071)
        self.assertLess(width_1250, 0.0072)

        # Verify rational-endpoint outward Decimal enclosure for non-terminating decimal n_sub and invalid input rejection
        lo_300, hi_300 = _certify_ic_decimal_interval_4d(300)
        self.assertIsInstance(lo_300, float)
        self.assertIsInstance(hi_300, float)
        self.assertLess(lo_300, ic_res["I_C_quadrature"])
        self.assertLess(ic_res["I_C_quadrature"], hi_300)
        ic_700 = j6c_two_inside_c_coeff_4d(n_subintervals=20000, n_decimal_subintervals=700)
        self.assertEqual(ic_700["I_C_decimal_subintervals"], 700)
        self.assertLess(ic_700["I_C_decimal_certified_lower"], ic_res["I_C_quadrature"])
        self.assertLess(ic_res["I_C_quadrature"], ic_700["I_C_decimal_certified_upper"])
        self.assertLess(ic_700["I_C_decimal_certified_upper"], -0.07)
        width_700 = ic_700["I_C_decimal_certified_upper"] - ic_700["I_C_decimal_certified_lower"]
        self.assertLess(width_1250, width_700)
        self.assertLess(width_700, hi_300 - lo_300)
        for bad_n in (0, -5, True, 12.5):
            with self.assertRaises(ValueError):
                _certify_ic_decimal_interval_4d(bad_n)
            with self.assertRaises(ValueError):
                j6c_two_inside_c_coeff_4d(n_decimal_subintervals=bad_n)

        # 4. Verify truncated Mellin moment M_0(B) vs quadrature and M_0(2) = 8*e^{-2}/sqrt(3)
        for B in (0.7, 2.0, 4.5):
            m0_quad, _ = integrate.quad(
                lambda s: 2.0 * math.exp(-s * s) * p_poly(s * s),
                0.0,
                math.sqrt(B),
                epsabs=1e-13,
                epsrel=1e-13,
            )
            m0_ex = float(truncated_mellin_half_moment_4d(B))
            self.assertAlmostEqual(m0_quad, m0_ex, places=12)
        self.assertAlmostEqual(
            float(truncated_mellin_half_moment_4d(2.0)),
            8.0 * math.exp(-2.0) / math.sqrt(3.0),
            places=14,
        )

        # 5. Check the eps^6 remainder expansion on a finite grid and verify the piercing Mellin moments
        cross_res = diagnose_j6c_cross_strata_4d()
        self.assertLess(cross_res["max_rem_over_eps6"], 50.0)
        self.assertLess(cross_res["sampled_remainder_envelope_max"], 50.0)
        self.assertEqual(
            cross_res["analytic_remainder_envelope_bound"]["C_rem_analytic_fraction"],
            "741941004629/29160000",
        )
        self.assertGreater(
            cross_res["analytic_remainder_envelope_bound"]["C_rem_analytic"],
            cross_res["sampled_remainder_envelope_max"],
        )
        for key, item in cross_res["chaos_expansion_checks"].items():
            self.assertLess(item["rel_err_order_5"], 1.0e-5, msg=f"Failed expansion check for m1_m2={key}")
        self.assertLess(abs(cross_res["piercing_moment_t_half_gp"]), 1.0e-13)
        self.assertLess(abs(cross_res["piercing_moment_t_one_gp"]), 1.0e-13)
        self.assertAlmostEqual(
            cross_res["piercing_moment_t_log_t_gp"],
            cross_res["piercing_moment_t_log_t_gp_exact"],
            places=11,
        )

    def test_4d_j6c_sobol_ia_and_direct_fubini_recombination(self) -> None:
        """Verify reproducible Sobol QMC for I_A, explicit 3-stratum past-cone recombination, and direct 10-strata Fubini."""
        # 1. Reproducible Sobol QMC for Two-Inside A (I_A)
        ia_1 = j6c_two_inside_a_sobol_4d(n_phi=16, n_points_pow2=13, n_streams=4, seed=20261029)
        ia_2 = j6c_two_inside_a_sobol_4d(n_phi=16, n_points_pow2=13, n_streams=4, seed=20261029)
        self.assertEqual(ia_1["I_A_mean"], ia_2["I_A_mean"])
        self.assertEqual(ia_1["I_A_std_err"], ia_2["I_A_std_err"])
        self.assertTrue(0.61 < ia_1["I_A_over_20_mean"] < 0.67)
        self.assertLess(ia_1["I_A_over_20_std_err"], 0.02)

        # 2. Explicit 3-stratum past-cone recombination (Sigma_2D + Sigma_1A + Sigma_2A = full past cone)
        cone_rec = verify_cone_stratum_recombination_4d(V_diamond=6400.0, lambda_y2=2.0)
        self.assertGreater(cone_rec["leading_boost_1A_positive"], 37.0)
        self.assertGreater(cone_rec["I_OneInside_A_truncated"], 19.0)
        self.assertLess(cone_rec["I_TwoInside_A_truncated"], -17.0)
        self.assertAlmostEqual(
            cone_rec["I_OneInside_A_truncated"],
            cone_rec["net_boost_1A_positive"],
            delta=6.0,
        )
        self.assertLess(cone_rec["abs_diff_recombined_vs_full"], 1.0e-12)
        self.assertAlmostEqual(
            cone_rec["I_recombined_3_strata_sum"],
            cone_rec["asymptotic_neg_2_sqrt6_over_3"],
            delta=0.25,
        )

        # 3. Direct 10-strata Fubini verification without assuming the sum rule
        fubini_res = verify_10_strata_fubini_direct_4d(n_g=60, n_z=128, rho_eff=8.0, seed=20261029)
        self.assertTrue(fubini_res["partition_of_unity_exact"])
        self.assertTrue(fubini_res["endpoint_shifts_match_exact"])
        self.assertEqual(len(fubini_res["pair_counts_by_stratum"]), 10)
        self.assertLess(fubini_res["abs_diff_10_strata_vs_Fubini_RHS"], 1.0e-11)
        self.assertLess(fubini_res["abs_diff_OneInside_plus_ZeroB_direct_vs_Fubini"], 1.0e-11)
        self.assertGreater(abs(fubini_res["J2_10_strata_sum_direct"]), 1.0e-4)


class TestStep1Closure4D(unittest.TestCase):
    def test_theorem_3_7_psi_int_uniform_bound(self) -> None:
        from scipy import integrate
        from bdg_fluctuations.kernels import analytic_psi_int_l2_bound_4d

        res = analytic_psi_int_l2_bound_4d()
        self.assertTrue(res["certified"])
        self.assertLess(res["C_Bminus_uniform"], 220.0)
        self.assertLess(res["C_Psi_int_uniform"], 440.0)
        self.assertAlmostEqual(res["C_Psi_int_uniform"], 2.0 * res["C_Bminus_uniform"], places=9)
        self.assertLess(res["L2_Lambda_prefactor_upper_bound"], 193600.0)
        self.assertAlmostEqual(res["origin_asymptotic_limit"], math.sqrt(8.0 / 3.0), places=9)

        # Regression test for the corrected I_shift^const integration-by-parts identity (no false [..]'' identity)
        sqrt6 = math.sqrt(6.0)
        g = lambda t: (2.0 * sqrt6 / 9.0) * (4.0 * (t ** 3) - 24.0 * (t ** 2) + 27.0 * t - 3.0) * math.exp(-t)
        gp = lambda t: (2.0 * sqrt6 / 9.0) * (-4.0 * (t ** 3) + 36.0 * (t ** 2) - 75.0 * t + 30.0) * math.exp(-t)
        p4 = lambda xi: 3.0 * (xi ** (-0.5) - xi ** 0.5) + 3.0 * math.log(xi)
        for lam in (0.5, 5.0, 40.0):
            lhs, _ = integrate.quad(lambda t: p4(t / lam) * t * gp(t), 0.0, lam, points=[min(lam, 1.0)], epsabs=1e-11)
            t1, _ = integrate.quad(lambda t: (t ** (-0.5)) * g(t), lam, np.inf, epsabs=1e-11)
            t2, _ = integrate.quad(lambda t: (t ** 0.5) * g(t), 0.0, lam, epsabs=1e-11)
            t3, _ = integrate.quad(lambda t: g(t), lam, np.inf, epsabs=1e-11)
            rhs = -1.5 * math.sqrt(lam) * t1 + (1.5 / math.sqrt(lam)) * t2 + 3.0 * t3 + (2.0 * sqrt6 / 3.0) * (1.0 - math.exp(-lam))
            self.assertAlmostEqual(lhs, rhs, places=9)

    def test_theorem_3_8_j6c_chaos_and_spacelike_lower_bound(self) -> None:
        from bdg_fluctuations.kernels import j6c_exact_chaos_and_spacelike_lower_bound_4d

        res = j6c_exact_chaos_and_spacelike_lower_bound_4d()
        self.assertTrue(res["gpp_strictly_positive_ge_8"])
        self.assertTrue(res["certified_lower_bound"])
        self.assertLess(res["max_gpp_root"], 8.0)
        self.assertEqual(res["analytic_inf_tau2_on_B_sub"], 1.0)
        self.assertGreaterEqual(res["min_tau2_on_B_sub"], 1.0)
        self.assertGreater(res["min_gpp_on_B_sub"], 0.0)
        self.assertEqual(res["chaos_series_kernels_checked"], 9)
        self.assertEqual(res["chaos_series_num_cases_checked"], 36)
        self.assertLess(res["chaos_series_max_abs_diff"], 1e-12)
        self.assertGreater(res["c_SL_J6c_coeff"], 1e-14)
        self.assertAlmostEqual(res["c_SL_J6c_coeff"], res["c_SL_J6c_certified_lower_bound"], places=18)

    def test_phi4_j3_spacelike_dominates_nested_48x_norm(self) -> None:
        from bdg_fluctuations.kernels import phi4_j3_nested_quadrature, phi4_j3_spacelike_quadrature

        for eps in (0.05, 0.3, 1.0):
            nest = phi4_j3_nested_quadrature(eps, connected=True)
            space = phi4_j3_spacelike_quadrature(eps, connected=True)
            self.assertLess(nest, 0.0)
            self.assertGreater(space, abs(nest))

    def test_theorem_3_9_continuum_variance_regime(self) -> None:
        from bdg_fluctuations.kernels import evaluate_continuum_variance_regime_4d

        # Ensure closely spaced eps values do not collide in per_eps_J2_J3_ratios dictionary keys
        res_close = evaluate_continuum_variance_regime_4d(eps_list=(0.1001, 0.1002))
        self.assertEqual(len(res_close["per_eps_J2_J3_ratios"]), 2)
        self.assertIn(repr(0.1001), res_close["per_eps_J2_J3_ratios"])
        self.assertIn(repr(0.1002), res_close["per_eps_J2_J3_ratios"])

        res = evaluate_continuum_variance_regime_4d(eps_list=(0.01, 0.1, 1.0))
        self.assertTrue(res["J23_is_shared_endpoint_only"])
        self.assertFalse(res["Phi2_TL_is_certified"])
        self.assertGreater(res["min_J23_ratio_sampled_eps"], 0.3)
        for row in res["per_eps_J2_J3_ratios"].values():
            self.assertGreater(row["ratio_J2_plus_J3_over_J1"], 0.3)
            self.assertGreater(row["baseline_1_plus_r_J123_only"], 1.3)
        for s_val in (0.05, 0.1, 0.3, 1.0):
            key = f"s={s_val}"
            self.assertIn(key, res["Phi2_TL_deterministic_diag"])
            self.assertTrue(math.isfinite(res["Phi2_TL_deterministic_diag"][key]))
            self.assertLess(res["Phi2_TL_quad_convergence"][key]["rel_diff_16_vs_20"], 5e-3)

    def test_f_smeared_uniform_binomial_bound_4d(self) -> None:
        n_grid = np.arange(0, 120)
        for eps in (0.05, 0.25, 0.50, 0.99, 1.0):
            bound = f_smeared_uniform_abs_bound(4, eps)
            empirical_max = float(np.max(np.abs(f_smeared(n_grid, 4, eps))))
            self.assertLessEqual(empirical_max, bound + 1e-12)
            self.assertLessEqual(bound, (64.0 / math.sqrt(6.0)) * (eps ** 1.5) + 1e-12)
        self.assertLess(f_smeared_uniform_abs_bound(4, 0.99), 26.0)

    def test_theorem_3_10_log_free_endpt_and_p4_envelope(self) -> None:
        # 1. Independent check of 0 <= P_{diamond,4}(u) <= 0.5 * u^{-1/2} and exact moments
        u_grid = np.logspace(-12, 0.0, 500)
        p4_vals = np.array([p_diamond_4d_volume_density(float(u)) for u in u_grid])
        self.assertTrue(np.all(p4_vals >= -1e-15))
        self.assertTrue(np.all(p4_vals <= 0.5 / np.sqrt(u_grid) + 1e-12))
        for k_pow, exact_mom in ((0, 1.0 / 20.0), (1, 1.0 / 2100.0), (2, 1.0 / 35280.0)):
            num_mom, _ = integrate.quad(
                lambda u: (u ** k_pow) * p_diamond_4d_volume_density(u), 0.0, 1.0, epsabs=1e-12, epsrel=1e-12
            )
            self.assertLess(abs(num_mom - exact_mom), 1e-11)

        # 2. Theorem 3.10 API invariants + log-free N_bar^{3/2} scaling
        g1_small = analytic_endpt_uniform_bound_4d(n_bar=100.0, eps=0.5)
        g1_large = analytic_endpt_uniform_bound_4d(n_bar=1.0e6, eps=0.5)
        self.assertEqual(g1_small["C10_nl_fraction"], "16526/9")
        self.assertEqual(g1_small["C11_nl_fraction"], "77890/9")
        self.assertEqual(g1_small["C20_nl_fraction"], "7370")
        self.assertLess(g1_small["tc0_exact_identity_max_err"], 1e-13)
        self.assertTrue(g1_small["diamond_p4_envelope_proved"])
        self.assertFalse(g1_small["has_log_nbar_in_endpt"])
        self.assertFalse(g1_small["has_log_nbar_in_oneinside_nl"])
        self.assertFalse(g1_small["two_inside_has_log_divergence"])
        self.assertFalse(g1_small["lin4_has_log_divergence"])
        self.assertTrue(g1_small["endpt_strictly_subleading_to_j6c_sl_as_nbar_to_inf"])
        expected_scale = (1.0e6 / 100.0) ** 1.5
        actual_scale = g1_large["endpt_subleading_bound"] / g1_small["endpt_subleading_bound"]
        self.assertAlmostEqual(actual_scale, expected_scale, delta=1e-9 * expected_scale)

        # 3. Independent adversarial nonlinear kernel bound verification
        sqrt6 = math.sqrt(6.0)
        cg = 2.0 * sqrt6 / 9.0
        g0 = lambda t: cg * (4.0 * t ** 3 - 24.0 * t ** 2 + 27.0 * t - 3.0) * np.exp(-t)
        g1 = lambda t: cg * (-4.0 * t ** 3 + 36.0 * t ** 2 - 75.0 * t + 30.0) * np.exp(-t)
        g2 = lambda t: cg * (4.0 * t ** 3 - 48.0 * t ** 2 + 147.0 * t - 105.0) * np.exp(-t)
        rng = np.random.default_rng(20261118)
        t1 = rng.exponential(2.0, 1500) + 1e-4
        t2 = rng.exponential(2.0, 1500) + 1e-4
        tc = rng.uniform(0.01, 1.0, 1500) * np.minimum(t1, t2)
        env = tc * ((1.0 + t1 + t2) ** 6) * np.exp(-0.5 * (t1 + t2))
        for ep in (0.1, 0.5, 1.0):
            k00 = np.asarray(joint_connected_overlap_kernel(t1 / ep, t2 / ep, tc / ep, 0, 0, 4, ep))
            k10 = np.asarray(joint_connected_overlap_kernel(t1 / ep, t2 / ep, tc / ep, 1, 0, 4, ep))
            k11 = np.asarray(joint_connected_overlap_kernel(t1 / ep, t2 / ep, tc / ep, 1, 1, 4, ep))
            k20 = np.asarray(joint_connected_overlap_kernel(t1 / ep, t2 / ep, tc / ep, 2, 0, 4, ep))
            r10 = float(np.max(np.abs(k10 - k00 - (ep ** 4) * g1(t1) * g0(t2)) / ((ep ** 5) * env)))
            r11 = float(
                np.max(
                    np.abs(
                        k11 - k00 - (ep ** 4) * (g1(t1) * g0(t2) + g0(t1) * g1(t2)) - (ep ** 5) * g1(t1) * g1(t2)
                    )
                    / ((ep ** 5) * env)
                )
            )
            r20 = float(
                np.max(
                    np.abs(k20 - k00 - 2.0 * (ep ** 4) * g1(t1) * g0(t2) - (ep ** 5) * g2(t1) * g0(t2))
                    / ((ep ** 5) * env)
                )
            )
            self.assertLessEqual(r10, g1_small["C10_nl"])
            self.assertLessEqual(r11, g1_small["C11_nl"])
            self.assertLessEqual(r20, g1_small["C20_nl"])

    def test_theorem_3_11_continuum_all_eps_positivity_4d(self) -> None:
        # Independent check of closed-form rescaled Phi4_hat(eps) identity
        for eps in (0.01, 0.21, 0.57, 0.89, 1.0):
            phi4_hat_closed = 70.0 * math.sqrt(math.pi) * (6.0 + eps - eps ** 3) / ((2.0 - eps) ** 7.5)
            phi4_hat_ref = float(phi4_exact(eps)) / (eps ** 2.5)
            self.assertLess(abs(phi4_hat_closed - phi4_hat_ref), 1e-13 * phi4_hat_ref)

        cert = certified_continuum_shared_endpoint_positivity_4d(use_cache=True)
        self.assertTrue(cert["certified"])
        self.assertEqual(cert["num_slabs"], 11)
        self.assertTrue(cert["all_slabs_strictly_positive"])
        self.assertTrue(cert["kappa_monotonicity_certified"])
        self.assertTrue(cert["enclosure_all_passed"])
        self.assertGreater(cert["min_tot_lo"], 1.4)
        self.assertGreater(cert["c23_min_cert"], 0.10)

    def test_theorem_3_12_hcov_all_lambda_and_discrete_mc_4d(self) -> None:
        from bdg_fluctuations.sprinkling import build_causal_matrix, compute_interval_abundances, sprinkle_4d_diamond
        from bdg_fluctuations.myz import decompose_single_sprinkling_myz

        g3 = certified_gap3_uniform_positivity_4d(
            n_bar_samples=(1.0, 4.0, 20.0),
            eps_samples=(0.05, 0.25, 0.99, 1.0),
            use_cache=True,
        )
        self.assertTrue(g3["all_lambda_hcov_negative"])
        self.assertLess(g3["hcov_certification"]["small_lambda_H_over_Lam_upper"], -0.15)
        self.assertLess(g3["hcov_certification"]["mid_max_H_cov_upper"], -0.002)
        self.assertLess(g3["hcov_certification"]["large_lambda_H_cov_upper"], -1.1)
        self.assertFalse(g3["has_open_moderate_nbar_crossover"])
        self.assertTrue(g3["has_open_myz_j6c_single_diagram_crossover"])
        self.assertLessEqual(g3["Lambda_LP_star"], 1000.0)
        self.assertTrue(g3["last_penrose_k2_timelike"]["certified"])
        self.assertGreater(g3["last_penrose_k2_timelike"]["c_TL_LP_cert"], 1.5e-6)
        for row in g3["fixed_lambda_last_penrose_C1_lb"].values():
            self.assertGreater(row["C1_corner_LB"], 0.0)
            self.assertTrue(row["strictly_positive_all_eps"])
        for row in g3["fixed_nbar_small_eps_thresholds"].values():
            self.assertGreater(row["eps_star"], 0.0)

        # Independent discrete 4D Poisson diamond realization check (n_bar=4.0, eps=0.25)
        rng = np.random.default_rng(20261118)
        ns, fs, ss = [], [], []
        for _ in range(120):
            sp = sprinkle_4d_diamond(4.0, rng=rng, fixed_n=False)
            n_pts = sp.coords.shape[0]
            cmat = build_causal_matrix(sp.coords)
            _, rows, cols, n_vals = compute_interval_abundances(cmat)
            m = decompose_single_sprinkling_myz(n_pts, rows, cols, n_vals, 4, 0.25)
            ns.append(n_pts)
            fs.append(m.F_val)
            ss.append(m.S_val)
        emp_var = float(np.var(ss, ddof=1))
        emp_cov = float(np.cov(ns, fs)[0, 1])
        two_event_lb = g3["bounded_nbar_positivity"]["N=4.0_eps=0.25"]["var_two_event_lb"]
        self.assertGreater(emp_var, two_event_lb)
        self.assertLess(emp_cov, 0.0)

    def test_last_penrose_k2_timelike_closure_4d(self) -> None:
        from scipy import integrate
        from bdg_fluctuations.kernels import C_4, j1_asymptotic_4d, p_diamond_4d_volume_density
        from bdg_fluctuations.mecke import exact_mecke_4d_diamond
        from bdg_fluctuations.sprinkling import build_causal_matrix, compute_interval_abundances, sprinkle_4d_diamond
        from bdg_fluctuations.myz import decompose_single_sprinkling_myz

        lp = certify_last_penrose_k2_timelike_positivity_4d(use_cache=True)
        self.assertTrue(lp["certified"])
        self.assertEqual(lp["lam0"], 1000.0)
        self.assertGreater(lp["c_TL_LP_cert"], 1.5e-6)
        self.assertGreater(lp["min_h_slab_lo"], 0.55)
        self.assertLess(lp["edge_tail_oo_hi"], 1e-9)
        self.assertLess(lp["bulk_tail_oo_hi"], 1e-15)
        for ep_str, ratio_lb in lp["min_1_plus_r4d_cert_by_eps"].items():
            self.assertGreater(ratio_lb, 0.0, msg=f"Non-positive ratio at eps={ep_str}")

        # Independent scipy.integrate.quad cross-check at slab midpoints (first, middle, last)
        def g_true(t: float) -> float:
            return (math.sqrt(6.0) / 6.0) * (-4.0 + 36.0 * t - 32.0 * (t ** 2) + (16.0 / 3.0) * (t ** 3)) * math.exp(-t)

        def gp_true(t: float) -> float:
            return -(2.0 * math.sqrt(6.0) / 9.0) * (4.0 * (t ** 3) - 36.0 * (t ** 2) + 75.0 * t - 30.0) * math.exp(-t)

        def gpp_true(t: float) -> float:
            return (2.0 * math.sqrt(6.0) / 9.0) * (4.0 * (t ** 3) - 48.0 * (t ** 2) + 147.0 * t - 105.0) * math.exp(-t)

        V = lp["v_min"]
        for idx in (0, len(lp["slabs"]) // 2, -1):
            r = lp["slabs"][idx]
            smid = 0.5 * (r["sa"] + r["sb"])
            pe1, _ = integrate.quad(lambda y: (0.5 * (y * y - 1.0) - y * math.log(y)) * gp_true(smid * y * y), 1.0, V, epsabs=1e-11, epsrel=1e-11)
            pe2, _ = integrate.quad(lambda y: (0.5 * (V * V - y * y / (V * V)) - y * math.log((V * V) / y)) * gp_true(smid * y * y), V, V * V, epsabs=1e-11, epsrel=1e-11)
            pe_q = 12.0 * smid * (pe1 + pe2)
            et1, _ = integrate.quad(lambda y: ((0.5 * (y * y - 1.0) - y * math.log(y)) - (0.5 * (V * V - y * y / (V * V)) - y * math.log((V * V) / y))) * abs(gp_true(smid * y * y)), V, V * V, epsabs=1e-11, epsrel=1e-11)
            et2, _ = integrate.quad(lambda y: (0.5 * (y * y - 1.0) - y * math.log(y)) * abs(gp_true(smid * y * y)), V * V, np.inf, epsabs=1e-11, epsrel=1e-11)
            et_q = 12.0 * smid * (et1 + et2)
            l1_q, _ = integrate.quad(
                lambda w: 48.0 * (smid ** 2) * 2.0 * w * abs(gpp_true(smid * (w ** 4))) * (
                    ((w * w - 1.0) ** 2) * ((w - 1.0) ** 4) / 4.0
                    - 4.0 * (w * w - 1.0) * ((w - 1.0) ** 5) / 5.0
                    + (4.0 - 2.0 * (w * w - 1.0)) * ((w - 1.0) ** 6) / 6.0
                    + 4.0 * ((w - 1.0) ** 7) / 7.0
                    + ((w - 1.0) ** 8) / 8.0
                ),
                1.0,
                np.inf,
                epsabs=1e-11,
                epsrel=1e-11,
            )
            h_q = g_true(smid) + 2.0 * pe_q - 2.0 * et_q - l1_q
            self.assertLessEqual(r["pe_lo"], pe_q + 1e-10)
            self.assertGreaterEqual(r["edge_tail_hi"], et_q - 1e-10)
            self.assertGreaterEqual(r["l1_phi2_hi"], l1_q - 1e-10)
            self.assertLessEqual(r["h_slab_lo"], h_q)

        # Envelope P_{diamond,4}(u) <= 0.5/sqrt(u) and finite-N_bar J1_exact <= J1_asymp check
        us = np.geomspace(1e-12, 1.0, 5000)
        self.assertLessEqual(float(np.max(p_diamond_4d_volume_density(us) - 0.5 / np.sqrt(us))), 0.0)
        for nb_val, ep_val in ((1000.0, 1.0), (2000.0, 0.5)):
            j1_ex = float(exact_mecke_4d_diamond(nb_val, ep_val)["J1"])
            j1_as = float(j1_asymptotic_4d(nb_val, ep_val))
            self.assertLessEqual(j1_ex, j1_as)

        # Independent discrete 4D Poisson diamond check at moderate Lambda = 20.0 (N_bar=25, eps=0.8)
        rng = np.random.default_rng(20261119)
        s_vals = []
        for _ in range(120):
            sp = sprinkle_4d_diamond(25.0, rng=rng, fixed_n=False)
            n_pts = sp.coords.shape[0]
            cmat = build_causal_matrix(sp.coords)
            _, rows, cols, n_vals = compute_interval_abundances(cmat)
            m = decompose_single_sprinkling_myz(n_pts, rows, cols, n_vals, 4, 0.8)
            s_vals.append(m.S_val)
        j1_ex_20 = float(exact_mecke_4d_diamond(25.0, 0.8)["J1"])
        self.assertGreater(float(np.var(s_vals, ddof=1)) / j1_ex_20, 0.5)

    def test_j6c_bulk_bessel_k14_obstruction_4d(self) -> None:
        from scipy import integrate, special
        from bdg_fluctuations.kernels import C_4

        ob = analyze_j6c_bulk_all_k_asymptotics_4d(use_cache=True)
        self.assertFalse(ob["elementary_closed_form_found"])
        self.assertFalse(ob["formal_non_expressibility_proved"])
        self.assertTrue(ob["k2_innermost_non_elementary_bessel_present"])
        self.assertTrue(ob["sympy_available_and_verified"])
        self.assertLess(ob["max_bessel_k14_rel_diff"], 1e-13)
        self.assertLess(ob["sympy_full_gpp_dpsi_max_abs_diff"], 1e-12)
        self.assertIn("besseli", ob["sympy_base_dpsi_expr"])

        # Independent parameter pair cross-check against K_{1/4}
        A_v, B_v = 1.1, 0.9
        q_val, _ = integrate.quad(lambda p: math.exp(-C_4 * (A_v + B_v * p * p) ** 2), -20.0, 20.0, epsabs=1e-13, epsrel=1e-13)
        z_v = 0.5 * C_4 * (A_v ** 2)
        kv_val = math.sqrt(A_v / (2.0 * B_v)) * math.exp(-z_v) * float(special.kv(0.25, z_v))
        self.assertLess(abs(q_val - kv_val) / abs(kv_val), 1e-13)

    def test_m1_m3_m4_exact_identities(self) -> None:
        from scipy import integrate
        from bdg_fluctuations.kernels import (
            j1_2d_subleading_log_coeff,
            j1_asymptotic_2d,
            j1_exact_quadrature_2d,
            p_diamond_4d_volume_density,
        )

        # M1: J^1_2D subleading +C_1(eps)*ln(N_bar) + O(1) residual check (C_1(1)=48, O(1)=22+48*gamma_E)
        self.assertAlmostEqual(float(j1_2d_subleading_log_coeff(1.0)), 48.0, places=13)
        self.assertAlmostEqual(float(j1_2d_subleading_log_coeff(0.5)), 24.0 * 0.25 * 1.25 / (1.5 ** 6), places=13)
        o1_exact_1 = 22.0 + 48.0 * float(np.euler_gamma)
        for nb in (100.0, 1000.0, 10000.0):
            j1_q = float(j1_exact_quadrature_2d(nb, eps=1.0))
            j1_lead = float(j1_asymptotic_2d(nb, eps=1.0, include_finite_const=True, include_subleading_log=False))
            j1_full = float(j1_asymptotic_2d(nb, eps=1.0, include_finite_const=True, include_subleading_log=True)) + o1_exact_1
            # Residual over leading O(N ln N) + O(N) grows as 48*ln(N_bar) + 49.706..., NOT O(1)
            self.assertLess(abs((j1_q - j1_lead) - (48.0 * math.log(nb) + o1_exact_1)), 1e-8)
            self.assertLess(abs(j1_q - j1_full), 1e-8)

        # M3: Theorem 3.5(3) exact antiderivative F(t) = exp(-t)*[(8*sqrt(6)/9)*t^3 + (2*sqrt(6)/3)*(t+1)]
        def g4(t: float) -> float:
            return (4.0 / math.sqrt(6.0)) * (-1.0 + 9.0 * t - 8.0 * (t ** 2) + (4.0 / 3.0) * (t ** 3)) * math.exp(-t)

        def F4(t: float) -> float:
            return math.exp(-t) * ((8.0 * math.sqrt(6.0) / 9.0) * (t ** 3) + (2.0 * math.sqrt(6.0) / 3.0) * (t + 1.0))

        # Balance O(h**4) truncation against O(machine_epsilon/h**2) roundoff.
        h = 0.003
        for tv in (0.5, 1.0, 2.0, 3.0):
            # 4th-order central finite difference for F''(t)
            fpp = (-F4(tv + 2 * h) + 16.0 * F4(tv + h) - 30.0 * F4(tv) + 16.0 * F4(tv - h) - F4(tv - 2 * h)) / (12.0 * h * h)
            self.assertAlmostEqual(fpp / g4(tv), 1.0, places=9)

        # M4: Explicit normalization int_0^1 P_{diamond,4}(u) du = 1/20 and check moments 1/300, 1/2100
        m0, _ = integrate.quad(lambda u: float(p_diamond_4d_volume_density(u)), 0.0, 1.0, epsabs=1e-13, epsrel=1e-13)
        mhalf, _ = integrate.quad(lambda u: math.sqrt(u) * float(p_diamond_4d_volume_density(u)), 0.0, 1.0, epsabs=1e-13, epsrel=1e-13)
        m1, _ = integrate.quad(lambda u: u * float(p_diamond_4d_volume_density(u)), 0.0, 1.0, epsabs=1e-13, epsrel=1e-13)
        self.assertAlmostEqual(m0, 1.0 / 20.0, places=12)
        self.assertAlmostEqual(mhalf, 1.0 / 300.0, places=12)
        self.assertAlmostEqual(m1, 1.0 / 2100.0, places=12)

    def test_dual_convention_sign_and_normalization_regression(self) -> None:
        """Dual-convention regression test guarding against overall sign/normalization drift and Section 2 sign/normalization typos."""
        from bdg_fluctuations.kernels import (
            dc_km1m2_at_zero_4d,
            get_bdg_coefficients,
            joint_overlap_kernel,
            q_tilde_overlap_poly_4d,
        )

        a_N, a_loc = get_bdg_coefficients(4, eps=1.0)
        # Convention A (standard BDG): a_loc = (4/sqrt(6))*(-1, 9, -16, 8)
        # Convention B (MYZ normalized / overall sign-flipped): c_loc = -a_loc / a_N = (+1, -9, +16, -8)
        c_loc = -a_loc / a_N
        scale_sq = a_N ** 2  # exact 8/3 conversion factor

        def eval_k_from_coeffs(coeffs: np.ndarray, mu1: float, mu2: float, c: float, m1: int, m2: int, eps: float) -> float:
            A = eps * (mu1 - eps * c)
            B = eps * (mu2 - eps * c)
            C = (eps ** 2) * c
            pref = (eps ** 3) * math.exp(-eps * (mu1 + mu2 - eps * c))
            acc = 0.0
            for k in range(4):
                for j in range(4):
                    for p in range(min(m1, k) + 1):
                        pm1 = math.comb(m1, p) * (eps ** p) * ((1.0 - eps) ** (m1 - p))
                        for q in range(min(m2, j) + 1):
                            pm2 = math.comb(m2, q) * (eps ** q) * ((1.0 - eps) ** (m2 - q))
                            for r in range(min(k - p, j - q) + 1):
                                acc += (
                                    coeffs[k]
                                    * coeffs[j]
                                    * pm1
                                    * pm2
                                    * (C ** r)
                                    * (A ** (k - p - r))
                                    * (B ** (j - q - r))
                                    / (math.factorial(r) * math.factorial(k - p - r) * math.factorial(j - q - r))
                                )
            return pref * acc

        # Verify exact invariance under sign flip and exact 8/3 ratio across all 9 (m1, m2) pairs
        for m1 in (0, 1, 2):
            for m2 in (0, 1, 2):
                k_proj = float(joint_overlap_kernel(1.7, 2.3, 0.4, m1, m2, 4, eps=0.6))
                k_alt = scale_sq * eval_k_from_coeffs(c_loc, 1.7, 2.3, 0.4, m1, m2, eps=0.6)
                self.assertLess(abs(k_proj - k_alt), 1e-13 * max(1.0, abs(k_proj)))

                # Finite-difference d/dc at c=0 under alternate convention must match dc_km1m2_at_zero_4d
                h = 1e-6
                dc_alt = scale_sq * (
                    eval_k_from_coeffs(c_loc, 1.7, 2.3, h, m1, m2, eps=0.6)
                    - eval_k_from_coeffs(c_loc, 1.7, 2.3, 0.0, m1, m2, eps=0.6)
                ) / h
                dc_proj = float(dc_km1m2_at_zero_4d(1.7, 2.3, m1, m2, eps=0.6))
                self.assertLess(abs(dc_proj - dc_alt), 1e-5 * max(1.0, abs(dc_proj)))

        # Explicitly guard against reintroducing the Section 2 sign/normalization Q1 sign-flip and Q2 missing -60*t^2 typo
        t_test, eps_test = 1.5, 0.5
        q0 = 4 * t_test**3 - 36 * t_test**2 + 75 * t_test - 30
        q1_typo = q0 + eps_test * (4 * t_test**3 - 48 * t_test**2 + 147 * t_test - 105)
        q2_typo = q0 - 2 * eps_test * (4 * t_test**3 - 48 * t_test**2 + 147 * t_test - 105) + (eps_test**2) * (4 * t_test**3 + 243 * t_test - 252)
        self.assertGreater(abs(float(q_tilde_overlap_poly_4d(t_test, 1, eps_test)) - q1_typo), 10.0)
        self.assertGreater(abs(float(q_tilde_overlap_poly_4d(t_test, 2, eps_test)) - q2_typo), 20.0)


if __name__ == "__main__":
    unittest.main()
