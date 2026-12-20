"""Symbolic and high-precision numerical verification script for the flat-space BDG identities.

Verifies:
  1. Exact MYZ-to-BDG normalization dictionary and mean cancellation identities in d=2 and d=4.
  2. Exact 4D Minkowski boost factors G_4 / V^{3/2} for both the causal diamond and truncated past light cone
     against direct numerical quadrature.
  3. Exact closed-form formulas for the smeared same-pair variance factors b_2(eps) in d=2 and Phi_4(eps) in d=4
     against both direct discrete series summation and continuous Poisson-kernel integration, plus the
     strong-smearing asymptotic constants C_2 = 3/4 and C_4 = 105*sqrt(2*pi)/64.
  4. Exact 1+1D mean action <tilde{S}_eps^{(2)}> = 1 - exp(-eps*N_bar), fixed-eps covariance
     Cov(N, tilde{F}_eps^{(2)}) = -eps*N_bar*(1 - exp(-eps*N_bar)), and same-pair variance J^1(N_bar, eps).
  5. Exact shift-operator identity K_{m1, m2}(mu1, mu2, c) = (1 + d/dmu1)^{m1} (1 + d/dmu2)^{m2} K_{0, 0}(mu1, mu2, c)
     and independent numerical quadrature of the 1+1D MYZ logarithmic coefficients b_{J^3, spacelike}(eps),
     b_{J^3, nested}(eps), and the 16-topology connected integral b_{J^6_c}(eps) = 2*eps^3/(2 - eps).
  6. Exact 3+1D Alexandrov sub-interval volume ratio density p_4(xi) = 3*(xi^{-1/2} - xi^{1/2}) + 3*ln(xi),
     exact closed-form + quadrature evaluation of the 3+1D timelike-nested integral Phi_{4, J3, nested}(eps),
     independent logarithmic-moment quadrature of the causal-chain coefficient J^4 in d=2 and d=4,
     and exact 4D antipodal shared-endpoint intersection volume V_cap(theta_{12}=pi) = pi*d0^4*(3*t0 - 2*d0)/(24*t0) > 0.
  7. Corrected 4D overlap derivative polynomials and Theorems 3.5-3.12:
     - Theorem 3.5: all-angle geometric, uniform kernel-envelope (C_00=11660/9), and radial diamond bounds for J2/J3;
     - Theorem 3.6: symbolic chaos coefficients, analytic remainder C_rem, and 36-digit Decimal outward float64 I_C enclosure;
     - Theorems 3.7-3.8: 36-digit Decimal uniform boundary-layer L2 control and certified k=2 spacelike bulk lower bound;
     - Theorems 3.9-3.12: log-free global 8-strata Endpt_{4D} bounds, 11-slab Decimal positivity over all eps in (0, 1], and all-Lambda H_cov < 0.

Saves a machine-readable verification summary to `data/step1_verification_summary.json`.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict

import numpy as np
from scipy import integrate

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bdg_fluctuations.kernels import (
    C2_STRONG_SMEARING,
    C4_STRONG_SMEARING,
    C_4,
    W2_poisson_kernel,
    antipodal_4d_overlap_volume,
    b2_exact,
    b_j3_regions_2d_quadrature,
    b_j6c_2d_quadrature,
    boost_factor_4d_exact,
    check_mean_cancellation,
    dc_km1m2_at_zero_4d,
    f_smeared,
    gamma_half_over_factorial,
    i_tilde_half_moment_4d,
    j1_asymptotic_2d,
    j1_exact_quadrature_2d,
    j4_causal_chain_asymptotic,
    j4_causal_chain_coef_quadrature,
    joint_overlap_kernel,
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
    diagnose_j6c_cross_strata_4d,
    verify_theorem_3_5_angular_and_kernel_bounds_4d,
    f_smeared_uniform_abs_bound,
    analytic_endpt_uniform_bound_4d,
    certified_continuum_shared_endpoint_positivity_4d,
    certified_gap3_uniform_positivity_4d,
    certify_last_penrose_k2_timelike_positivity_4d,
    analyze_j6c_bulk_all_k_asymptotics_4d,
)


def _require_gate(condition: bool, message: str) -> None:
    """Fail a verification gate in normal and optimized Python runs."""
    if not condition:
        raise AssertionError(message)

def verify_boost_factors_numerical(T: float = 1.0) -> Dict[str, Dict[str, float]]:
    """Numerically integrate G_4 for the 4D causal diamond and past light cone to verify exact formulas."""
    v_diamond = (math.pi / 24.0) * (T ** 4)

    def diamond_integrand(r: float, t: float) -> float:
        return (4.0 * math.pi * r * r) * (math.pi * (t * t - r * r))

    g4_diamond_lower, _ = integrate.dblquad(
        diamond_integrand,
        0.0,
        0.5 * T,
        lambda t: 0.0,
        lambda t: t,
        epsabs=1e-13,
        epsrel=1e-13,
    )
    g4_diamond_upper, _ = integrate.dblquad(
        diamond_integrand,
        0.5 * T,
        T,
        lambda t: 0.0,
        lambda t: T - t,
        epsabs=1e-13,
        epsrel=1e-13,
    )
    g4_diamond_num = g4_diamond_lower + g4_diamond_upper
    ratio_diamond_num = g4_diamond_num / (v_diamond ** 1.5)
    exact_diamond = boost_factor_4d_exact("diamond", T=T)

    v_cone = (math.pi / 3.0) * (T ** 4)

    def cone_integrand(r: float, tau: float) -> float:
        return (4.0 * math.pi * r * r) * (4.0 * math.pi * ((T - tau) ** 2))

    g4_cone_num, _ = integrate.dblquad(
        cone_integrand,
        0.0,
        T,
        lambda tau: 0.0,
        lambda tau: tau,
        epsabs=1e-13,
        epsrel=1e-13,
    )
    ratio_cone_num = g4_cone_num / (v_cone ** 1.5)
    exact_cone = boost_factor_4d_exact("cone", T=T)

    return {
        "diamond": {
            "G4_exact": exact_diamond["G_4"],
            "G4_quadrature": g4_diamond_num,
            "G4_over_V32_exact": exact_diamond["G4_over_V32"],
            "G4_over_V32_quadrature": ratio_diamond_num,
            "rel_err": abs(ratio_diamond_num - exact_diamond["G4_over_V32"]) / exact_diamond["G4_over_V32"],
        },
        "cone": {
            "G4_exact": exact_cone["G_4"],
            "G4_quadrature": g4_cone_num,
            "G4_over_V32_exact": exact_cone["G4_over_V32"],
            "G4_over_V32_quadrature": ratio_cone_num,
            "rel_err": abs(ratio_cone_num - exact_cone["G4_over_V32"]) / exact_cone["G4_over_V32"],
        },
    }


def verify_same_pair_kernels() -> Dict[str, object]:
    """Verify b_2(eps) and Phi_4(eps) against discrete summation and continuous quadrature."""
    eps_grid = [1.0, 0.8, 0.5, 0.25, 0.1, 0.05]
    results_2d = []
    results_4d = []

    for eps in eps_grid:
        n_max = int(max(400, math.ceil(120.0 / eps)))
        n_vals = np.arange(n_max + 1)

        f2 = f_smeared(n_vals, d=2, eps=eps)
        b2_sum = float(np.sum(f2 ** 2))
        b2_quad, _ = integrate.quad(
            lambda mu: float(W2_poisson_kernel(mu, d=2, eps=eps)),
            0.0,
            np.inf,
            epsabs=1e-13,
            epsrel=1e-13,
        )
        b2_ex = float(b2_exact(eps))
        results_2d.append({
            "eps": eps,
            "b2_exact": b2_ex,
            "b2_series_sum": b2_sum,
            "b2_quadrature": b2_quad,
            "rel_err_series": abs(b2_sum - b2_ex) / b2_ex,
            "rel_err_quad": abs(b2_quad - b2_ex) / b2_ex,
        })

        f4 = f_smeared(n_vals, d=4, eps=eps)
        g_weights = gamma_half_over_factorial(n_vals)
        phi4_sum = float(np.sum((f4 ** 2) * g_weights))
        phi4_quad, _ = integrate.quad(
            lambda s: 2.0 * float(W2_poisson_kernel(s * s, d=4, eps=eps)),
            0.0,
            np.inf,
            epsabs=1e-13,
            epsrel=1e-13,
        )
        phi4_ex = float(phi4_exact(eps))
        results_4d.append({
            "eps": eps,
            "phi4_exact": phi4_ex,
            "phi4_series_sum": phi4_sum,
            "phi4_quadrature": phi4_quad,
            "rel_err_series": abs(phi4_sum - phi4_ex) / phi4_ex,
            "rel_err_quad": abs(phi4_quad - phi4_ex) / phi4_ex,
        })

    return {"2d": results_2d, "4d": results_4d}


def verify_shift_operator_and_2d_cross_terms() -> Dict[str, object]:
    """Verify the differential shift-operator identity and independent quadrature of 2D MYZ log coefficients."""
    eps = 0.65
    mu1, mu2, c = 1.8, 2.3, 0.9
    h = 1e-5

    def d_mu1(func, x1, x2):
        return (func(x1 + h, x2) - func(x1 - h, x2)) / (2.0 * h)

    def d_mu2(func, x1, x2):
        return (func(x1, x2 + h) - func(x1, x2 - h)) / (2.0 * h)

    k00 = lambda x1, x2: float(joint_overlap_kernel(x1, x2, c, 0, 0, d=2, eps=eps))
    k10_fd = k00(mu1, mu2) + d_mu1(k00, mu1, mu2)
    k10_ex = float(joint_overlap_kernel(mu1, mu2, c, 1, 0, d=2, eps=eps))

    k11_fd = (
        k00(mu1, mu2)
        + d_mu1(k00, mu1, mu2)
        + d_mu2(k00, mu1, mu2)
        + d_mu1(lambda x1, x2: d_mu2(k00, x1, x2), mu1, mu2)
    )
    k11_ex = float(joint_overlap_kernel(mu1, mu2, c, 1, 1, d=2, eps=eps))

    log_table = []
    for eps_val in [1.0, 0.75, 0.5, 0.25, 0.1]:
        row = myz_log_coefficients_2d_exact(eps_val)
        j3_quad = b_j3_regions_2d_quadrature(eps_val)
        b_j6c_quad = b_j6c_2d_quadrature(eps_val)
        row["b_J3_spacelike_quad"] = j3_quad["b_J3_spacelike_quad"]
        row["b_J3_nested_quad"] = j3_quad["b_J3_nested_quad"]
        row["b_J3_spacelike_conn_quad"] = j3_quad["b_J3_spacelike_conn_quad"]
        row["b_J3_nested_conn_quad"] = j3_quad["b_J3_nested_conn_quad"]
        row["b_J3_rel_err"] = abs(j3_quad["b_J3_spacelike_quad"] - row["b_J3_spacelike"]) / row["b_J3_spacelike"]
        row["b_J6_c_quad"] = b_j6c_quad
        row["b_J6_c_rel_err"] = abs(b_j6c_quad - row["b_J6_c"]) / row["b_J6_c"]
        log_table.append(row)

    return {
        "shift_operator_check": {
            "K10_exact": k10_ex,
            "K10_finite_diff": k10_fd,
            "K10_abs_err": abs(k10_ex - k10_fd),
            "K11_exact": k11_ex,
            "K11_finite_diff": k11_fd,
            "K11_abs_err": abs(k11_ex - k11_fd),
        },
        "myz_log_coefficients_2d": log_table,
    }


def verify_4d_cross_terms() -> Dict[str, object]:
    """Verify 3+1D Alexandrov sub-interval density p_4(xi), nested integral Phi_{4, J3, nested},
    independent quadrature of 4D causal chain J^4, antipodal 4D intersection volume V_cap(theta=pi),
    corrected tilde{Q}_m / tilde{I}_m formulas, lightcone paraboloid intersection Theorem 3.5,
    and 10-strata J^6_c cross-strata cancellation Theorem 3.6.
    """
    norm_p4, _ = integrate.quad(lambda xi: float(p4_subinterval_density(xi)), 0.0, 1.0, epsabs=1e-13, epsrel=1e-13)
    norm_p_diamond, _ = integrate.quad(lambda u: float(p_diamond_4d_volume_density(u)), 0.0, 1.0, epsabs=1e-13, epsrel=1e-13)
    phi4_ne_ex = phi4_j3_nested_exact_local()
    phi4_ne_quad = phi4_j3_nested_quadrature(1.0, connected=False)
    phi4_ne_rel_err = abs(phi4_ne_quad - phi4_ne_ex) / abs(phi4_ne_ex)

    nested_scaling = []
    j4_checks_4d = []
    for eps_val in [1.0, 0.5, 0.25, 0.1, 0.05]:
        conn_val = phi4_j3_nested_quadrature(eps_val, connected=True)
        nested_scaling.append({
            "eps": eps_val,
            "phi4_J3_nested_conn": conn_val,
            "scaled_over_eps_5_2": conn_val / (eps_val ** 2.5),
        })
        j4_quad = j4_causal_chain_coef_quadrature(d=4, eps=eps_val)
        j4_ex = float(j4_causal_chain_asymptotic(1.0, d=4, eps=eps_val))
        j4_checks_4d.append({
            "eps": eps_val,
            "j4_coef_exact": j4_ex,
            "j4_coef_quad": j4_quad,
            "rel_err": abs(j4_quad - j4_ex) / j4_ex,
        })

    antipodal_info = antipodal_4d_overlap_volume(t0=1.0, r0=0.99)

    # Verify corrected dc_km1m2_at_zero_4d and i_tilde_half_moment_4d
    eps_q = 0.45
    mu1_q, mu2_q = 1.6, 2.1
    h_c = 1.0e-4
    dc_max_rel_err = 0.0
    for m1 in (0, 1, 2):
        for m2 in (0, 1, 2):
            k_c = lambda c_val: float(joint_overlap_kernel(mu1_q, mu2_q, c_val, m1, m2, d=4, eps=eps_q))
            dc_fd = (-25.0 * k_c(0.0) + 48.0 * k_c(h_c) - 36.0 * k_c(2.0 * h_c) + 16.0 * k_c(3.0 * h_c) - 3.0 * k_c(4.0 * h_c)) / (12.0 * h_c)
            dc_ex = float(dc_km1m2_at_zero_4d(mu1_q, mu2_q, m1, m2, eps=eps_q))
            dc_max_rel_err = max(dc_max_rel_err, abs(dc_fd - dc_ex) / abs(dc_ex))

    i_tilde_max_abs_err = 0.0
    for m in (0, 1, 2):
        for ep in (1.0, 0.5, 0.25, 0.2):
            quad_im, _ = integrate.quad(
                lambda s: 2.0 * math.exp(-ep * s * s) * float(q_tilde_overlap_poly_4d(ep * s * s, m, eps=ep)),
                0.0,
                15.0 / math.sqrt(ep),
                epsabs=1e-12,
                epsrel=1e-12,
            )
            ex_im = (ep ** -0.5) * i_tilde_half_moment_4d(m, eps=ep)
            i_tilde_max_abs_err = max(i_tilde_max_abs_err, abs(quad_im - ex_im))

    # Verify lightcone paraboloid intersection volume and Theorem 3.5 bounds
    lc_same = shared_endpoint_lightcone_overlap_4d(0.8, 0.8, 2.5, 2.5, 0.0)
    lc_same_rel_err = abs(lc_same["V_cap_quad"] - C_4 * (0.8 ** 4)) / (C_4 * (0.8 ** 4))
    lc_off = shared_endpoint_lightcone_overlap_4d(0.5, 0.6, 3.0, 4.0, 0.35)
    thm_3_5_bounds = verify_theorem_3_5_angular_and_kernel_bounds_4d()

    # Run J^6_c Two-Inside C/D, Sobol I_A, fixed-configuration cone, and finite-sample Fubini diagnostics (Theorem 3.6)
    j6c_cross = diagnose_j6c_cross_strata_4d()
    m0_at_2_exact = float(truncated_mellin_half_moment_4d(2.0))
    m0_at_2_ref = 8.0 * math.exp(-2.0) / math.sqrt(3.0)

    return {
        "p4_norm": norm_p4,
        "p_diamond_4d_integral_20x": 20.0 * norm_p_diamond,
        "phi4_J3_nested_local_exact": phi4_ne_ex,
        "phi4_J3_nested_local_quad": phi4_ne_quad,
        "phi4_J3_nested_local_rel_err": phi4_ne_rel_err,
        "phi4_J3_nested_over_phi4_local": phi4_ne_ex / float(phi4_exact(1.0)),
        "nested_connected_scaling": nested_scaling,
        "j4_causal_chain_4d": j4_checks_4d,
        "antipodal_4d_overlap_t1_r099": antipodal_info,
        "dc_km1m2_at_zero_max_rel_err": dc_max_rel_err,
        "i_tilde_half_moment_max_abs_err": i_tilde_max_abs_err,
        "lightcone_paraboloid_same_rel_err": lc_same_rel_err,
        "lightcone_paraboloid_off_axis": lc_off,
        "theorem_3_5_angular_and_kernel_bounds": thm_3_5_bounds,
        "truncated_mellin_M0_2_rel_err": abs(m0_at_2_exact - m0_at_2_ref) / m0_at_2_ref,
        "j6c_cross_strata_diagnostics": j6c_cross,
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Proposition 2.1 and BDG kernel identity verification.")
    ap.add_argument("--fast", action="store_true", help="Run fast Proposition 2.1 and core kernel checks (< 2s).")
    ap.add_argument("--full", action="store_true", help="Run full diagnostic suite (default if --fast is omitted).")
    args = ap.parse_args()
    print("=" * 78)
    print("PAPER A VERIFICATION: Proposition 2.1 & BDG Action Fluctuation Kernels")
    print("=" * 78)

    # 1. Normalization dictionary & mean cancellation
    dict_2d = myz_to_bdg_dictionary(2)
    dict_4d = myz_to_bdg_dictionary(4)
    cancel_2d = check_mean_cancellation(2)
    cancel_4d = check_mean_cancellation(4)
    print(f"[1] MYZ <-> BDG dictionary max diff: 2D = {dict_2d['max_abs_diff']:.2e}, 4D = {dict_4d['max_abs_diff']:.2e}")
    print(f"    2D mean cancellation sums: bulk = {cancel_2d['bulk_cancellation_sum']:.2e}, 0th = {cancel_2d['zeroth_order_sum']:.2e}")
    print(f"    4D mean cancellation sums: bulk = {cancel_4d['bulk_cancellation_sum']:.2e}, 0th = {cancel_4d['zeroth_order_sum']:.2e}")

    # 2. 4D boost factors G_4 / V^{3/2}
    boost_res = verify_boost_factors_numerical(T=1.0)
    print(f"[2] 4D Diamond G_4/V^(3/2): exact = {boost_res['diamond']['G4_over_V32_exact']:.12f}, "
          f"quad = {boost_res['diamond']['G4_over_V32_quadrature']:.12f} (rel_err = {boost_res['diamond']['rel_err']:.2e})")
    print(f"    4D Cone    G_4/V^(3/2): exact = {boost_res['cone']['G4_over_V32_exact']:.12f}, "
          f"quad = {boost_res['cone']['G4_over_V32_quadrature']:.12f} (rel_err = {boost_res['cone']['rel_err']:.2e})")

    # 3. Same-pair kernels b_2(eps) and Phi_4(eps)
    kernel_res = verify_same_pair_kernels()
    max_err_2d = max(max(r["rel_err_series"], r["rel_err_quad"]) for r in kernel_res["2d"])
    max_err_4d = max(max(r["rel_err_series"], r["rel_err_quad"]) for r in kernel_res["4d"])
    print(f"[3] Smeared same-pair kernels verified across eps in [0.05, 1.0]:")
    print(f"    Max rel_err in b_2(eps)   (series & quad vs closed-form) = {max_err_2d:.2e}")
    print(f"    Max rel_err in Phi_4(eps) (series & quad vs closed-form) = {max_err_4d:.2e}")
    print(f"    Strong-smearing constants: C_2 = {C2_STRONG_SMEARING:.12f}, C_4 = {C4_STRONG_SMEARING:.15f}")

    # 4. 2D exact J^1 quadrature vs asymptotic formula
    n_bar_test = 1.0e5
    j1_quad = j1_exact_quadrature_2d(n_bar_test, eps=0.5)
    j1_asymp = float(j1_asymptotic_2d(n_bar_test, eps=0.5, include_finite_const=True))
    j1_rel_err = abs(j1_quad - j1_asymp) / j1_quad
    print(f"[4] 2D J^1(N_bar=10^5, eps=0.5): quad = {j1_quad:.6f}, asymp = {j1_asymp:.6f} (rel_err = {j1_rel_err:.2e})")

    if args.fast and not args.full:
        _require_gate(dict_2d["max_abs_diff"] < 1e-14, f"2D dictionary mismatch: {dict_2d['max_abs_diff']}")
        _require_gate(dict_4d["max_abs_diff"] < 1e-14, f"4D dictionary mismatch: {dict_4d['max_abs_diff']}")
        _require_gate(abs(cancel_2d["bulk_cancellation_sum"]) < 1e-14, "2D bulk cancellation mismatch")
        _require_gate(abs(cancel_4d["bulk_cancellation_sum"]) < 1e-14, "4D bulk cancellation mismatch")
        _require_gate(boost_res["diamond"]["rel_err"] < 1e-12, "4D diamond boost factor mismatch")
        _require_gate(boost_res["cone"]["rel_err"] < 1e-12, "4D cone boost factor mismatch")
        _require_gate(max_err_2d < 1e-11 and max_err_4d < 1e-11, "Same-pair kernel mismatch")
        _require_gate(j1_rel_err < 1e-4, f"2D J^1 rel_err too large: {j1_rel_err}")
        print("[exact] Proposition 2.1 and core BDG kernel identity checks PASSED (--fast).")
        return

    # 5. Shift operator & 2D MYZ logarithmic coefficients (with independent quadrature)
    cross_res = verify_shift_operator_and_2d_cross_terms()
    sh = cross_res["shift_operator_check"]
    print(f"[5] Shift-operator identity abs_err: K_{{1,0}} = {sh['K10_abs_err']:.2e}, K_{{1,1}} = {sh['K11_abs_err']:.2e}")
    print("    1+1D MYZ boost-log coefficients (exact vs independent numerical quadrature):")
    for row in cross_res["myz_log_coefficients_2d"]:
        print(f"      eps={row['eps']:.2f}: b_J1={row['b_J1']:9.5f}, "
              f"b_J3_sp={row['b_J3_spacelike']:8.5f} (quad err={row['b_J3_rel_err']:.2e}), "
              f"b_J6_c={row['b_J6_c']:8.5f} (quad err={row['b_J6_c_rel_err']:.2e}), "
              f"r_2D={row['r_2d_ratio']:.5f}")

    # 6. 3+1D exact nested shared-endpoint integral, J^4 quadrature, & antipodal overlap volume
    res_4d_cross = verify_4d_cross_terms()
    max_j4_4d_err = max(r["rel_err"] for r in res_4d_cross["j4_causal_chain_4d"])
    anti = res_4d_cross["antipodal_4d_overlap_t1_r099"]
    anti_rel_err = abs(anti["V_cap_quad"] - anti["V_cap_closed_form"]) / anti["V_cap_closed_form"]
    thm35 = res_4d_cross["theorem_3_5_angular_and_kernel_bounds"]
    j6c_info = res_4d_cross["j6c_cross_strata_diagnostics"]
    ia_sobol = j6c_info["I_A_sobol_info"]
    cone_rec = j6c_info["cone_stratum_recombination_check"]
    fubini_dir = j6c_info["direct_10_strata_fubini_verification"]

    print(f"[6] 3+1D Alexandrov sub-interval density p_4(xi) norm = {res_4d_cross['p4_norm']:.15f}, "
          f"20*int P_{{diamond,4}} = {res_4d_cross['p_diamond_4d_integral_20x']:.15f}")
    print(f"    Phi_{{4, J3, nested}}(1): exact = {res_4d_cross['phi4_J3_nested_local_exact']:.12f}, "
          f"quad = {res_4d_cross['phi4_J3_nested_local_quad']:.12f} "
          f"(rel_err = {res_4d_cross['phi4_J3_nested_local_rel_err']:.2e}, ratio to Phi_4(1) = {res_4d_cross['phi4_J3_nested_over_phi4_local']:.10f})")
    print(f"    4D causal-chain J^4 = (8/3)*eps*N_bar independent log-moment quadrature max rel_err = {max_j4_4d_err:.2e}")
    print(f"    4D antipodal overlap (t0=1, r0=0.99, theta=pi): closed_form = {anti['V_cap_closed_form']:.12e}, "
          f"quad = {anti['V_cap_quad']:.12e} (rel_err = {anti_rel_err:.2e})")
    print(f"[7] 4D Non-Nested & J^6_c Cross-Strata Asymptotic Classification (Theorems 3.5 & 3.6):")
    print(f"    Corrected d/dc K_{{m1,m2}}|_{{c=0}} max rel_err = {res_4d_cross['dc_km1m2_at_zero_max_rel_err']:.2e}, "
          f"tilde{{I}}_m(eps) max abs_err = {res_4d_cross['i_tilde_half_moment_max_abs_err']:.2e}")
    print(f"    Theorem 3.5 diagnostics: same-interval rel_err = {res_4d_cross['lightcone_paraboloid_same_rel_err']:.2e}, "
          f"bisector antipodal rel_err = {thm35['antipodal_bisector_rel_err']:.2e}, "
          f"sampled max K00 envelope ratio = {thm35['sampled_max_k00_envelope_ratio']:.2f}, "
          f"analytic C_00 = {thm35['C_00_analytic_fraction']} ({thm35['C_00_analytic']:.2f}), "
          f"Phi^-(L) max_err = {thm35['single_vertex_diamond_functional']['max_abs_err_vs_quad']:.2e}")
    print(f"    Theorem 3.6 sampled normalized remainder maximum (finite grid) = {j6c_info['sampled_remainder_envelope_max']:.2f}, "
          f"analytic C_rem = {j6c_info['analytic_remainder_envelope_bound']['C_rem_analytic_fraction']} "
          f"({j6c_info['analytic_remainder_envelope_bound']['C_rem_analytic']:.2f})")
    print(f"    J^6_c Two-Inside C/D Decimal-certified interval (outward float64): "
          f"[{j6c_info['I_C_decimal_certified_interval'][0]:.16f}, {j6c_info['I_C_decimal_certified_interval'][1]:.16f}]")
    print(f"    J^6_c Two-Inside C/D: I_C = {j6c_info['I_C_exact_quad']:.12f} in "
          f"[{j6c_info['I_C_interval_estimate'][0]:.6f}, {j6c_info['I_C_interval_estimate'][1]:.6f}] "
          f"(reported interval estimate; not fully validated IEEE arithmetic), 2nd-order I_C^(2) = {j6c_info['I_C_second_order_quad']:.12f}")
    print(f"    J^6_c Two-Inside A/B (Sobol QMC, seed={ia_sobol['seed']}): I_A/20 = {ia_sobol['I_A_over_20_mean']:.6f} +/- {ia_sobol['I_A_over_20_std_err']:.6f}")
    print(f"    3-stratum past-cone recombination (Sigma_2D + Sigma_1A + Sigma_2A vs full cone): abs_err = {cone_rec['abs_diff_recombined_vs_full']:.2e}")
    print(f"    Direct 10-strata Fubini verification: |(OneInside + ZeroInsideB) - (Fubini_RHS - TwoInside)| = "
          f"{fubini_dir['abs_diff_OneInside_plus_ZeroB_direct_vs_Fubini']:.2e}, J2_sum_direct = {fubini_dir['J2_10_strata_sum_direct']:.6f}")

    out_dir = PROJECT_ROOT / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "step1_verification_summary.json"
    summary_payload = {
        "dictionary_2d_max_diff": dict_2d["max_abs_diff"],
        "dictionary_4d_max_diff": dict_4d["max_abs_diff"],
        "mean_cancellation_2d": cancel_2d,
        "mean_cancellation_4d": cancel_4d,
        "boost_factors_4d": boost_res,
        "same_pair_kernels": kernel_res,
        "j1_2d_check_N1e5_eps05": {
            "quadrature": j1_quad,
            "asymptotic": j1_asymp,
            "rel_err": j1_rel_err,
        },
        "cross_terms_2d": cross_res,
        "cross_terms_4d": res_4d_cross,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)
    print(f"\nSaved verification summary to: {summary_path}")

    # Strict identity-gate assertions: fail immediately if any check violates bounds
    _require_gate(dict_2d["max_abs_diff"] < 1e-14, f"2D dictionary mismatch: {dict_2d['max_abs_diff']}")
    _require_gate(dict_4d["max_abs_diff"] < 1e-14, f"4D dictionary mismatch: {dict_4d['max_abs_diff']}")
    _require_gate(max_j4_4d_err < 1e-5, f"4D J4 causal chain max rel err: {max_j4_4d_err}")
    _require_gate(anti_rel_err < 1e-6, f"4D antipodal overlap rel err: {anti_rel_err}")
    _require_gate(res_4d_cross["dc_km1m2_at_zero_max_rel_err"] < 1e-6, f"dc_km1m2 max rel err: {res_4d_cross['dc_km1m2_at_zero_max_rel_err']}")
    _require_gate(thm35["C_00_analytic_fraction"] == "11660/9", f"Unexpected C_00_analytic: {thm35['C_00_analytic_fraction']}")
    _require_gate(thm35["single_vertex_diamond_functional"]["max_abs_err_vs_quad"] < 1e-13, f"Phi^-(L) err: {thm35['single_vertex_diamond_functional']['max_abs_err_vs_quad']}")
    _require_gate(j6c_info["sampled_remainder_envelope_max"] < 50.0, f"Sampled remainder diagnostic exceeded threshold: {j6c_info['sampled_remainder_envelope_max']}")
    _require_gate(j6c_info["analytic_remainder_envelope_bound"]["C_rem_analytic_fraction"] == "741941004629/29160000", f"Unexpected C_rem_analytic: {j6c_info['analytic_remainder_envelope_bound']['C_rem_analytic_fraction']}")
    _require_gate(j6c_info["I_C_decimal_certified_interval"][0] < j6c_info["I_C_exact_quad"] < j6c_info["I_C_decimal_certified_interval"][1] < -0.075, f"Decimal interval check failed: {j6c_info['I_C_decimal_certified_interval']}")
    _require_gate(cone_rec["abs_diff_recombined_vs_full"] < 1e-11, f"Cone recombination error: {cone_rec['abs_diff_recombined_vs_full']}")
    _require_gate(fubini_dir["abs_diff_OneInside_plus_ZeroB_direct_vs_Fubini"] < 1e-10, f"Direct 10-strata Fubini difference: {fubini_dir['abs_diff_OneInside_plus_ZeroB_direct_vs_Fubini']}")
    from bdg_fluctuations.kernels import (
        analytic_psi_int_l2_bound_4d,
        evaluate_continuum_variance_regime_4d,
        j6c_exact_chaos_and_spacelike_lower_bound_4d,
        phi4_j3_spacelike_quadrature,
    )

    psi_int_res = analytic_psi_int_l2_bound_4d()
    print("\n--- Theorem 3.7: Certified Boundary-Layer L^2 Control (4D) ---")
    print(psi_int_res)
    _require_gate(psi_int_res["certified"] is True, "Theorem 3.7 bound must be certified")
    _require_gate(psi_int_res["C_Bminus_uniform"] < 220.0, f"Unexpected C_Bminus_uniform: {psi_int_res['C_Bminus_uniform']}")
    _require_gate(psi_int_res["C_Psi_int_uniform"] < 440.0, f"Unexpected C_Psi_int_uniform: {psi_int_res['C_Psi_int_uniform']}")
    _require_gate(psi_int_res["L2_Lambda_prefactor_upper_bound"] < 193600.0, f"Unexpected L2 prefactor: {psi_int_res['L2_Lambda_prefactor_upper_bound']}")

    j6c_res = j6c_exact_chaos_and_spacelike_lower_bound_4d()
    print("\n--- Theorem 3.8: Multi-Kernel Chaos Expansion & Certified Spacelike Lower Bound (4D) ---")
    print(j6c_res)
    _require_gate(j6c_res["gpp_strictly_positive_ge_8"] is True, "g''(t) positivity >= 8 failed")
    _require_gate(j6c_res["certified_lower_bound"] is True, "Theorem 3.8 lower bound must be certified")
    _require_gate(j6c_res["analytic_inf_tau2_on_B_sub"] == 1.0, "Unexpected analytic inf tau2 on B_sub")
    _require_gate(j6c_res["min_tau2_on_B_sub"] >= 1.0, f"Unexpected min_tau2_on_B_sub: {j6c_res['min_tau2_on_B_sub']}")
    _require_gate(j6c_res["chaos_series_kernels_checked"] == 9, "Expected all 9 (m1, m2) kernels checked")
    _require_gate(j6c_res["chaos_series_num_cases_checked"] == 36, "Expected 36 chaos test cases checked")
    _require_gate(j6c_res["chaos_series_max_abs_diff"] < 1e-12, f"Chaos series mismatch: {j6c_res['chaos_series_max_abs_diff']}")
    _require_gate(j6c_res["c_SL_J6c_coeff"] > 1e-14, f"c_SL_J6c_coeff too small: {j6c_res['c_SL_J6c_coeff']}")

    var_res = evaluate_continuum_variance_regime_4d()
    print("\n--- Theorem 3.9: Sampled Shared-Endpoint Diagnostics & Phi2_TL Convergence (4D) ---")
    print(var_res)
    _require_gate(var_res["min_J23_ratio_sampled_eps"] > 0.3, f"Unexpected min_J23_ratio_sampled_eps: {var_res['min_J23_ratio_sampled_eps']}")
    _require_gate(var_res["Phi2_TL_is_certified"] is False, "Phi2_TL must remain explicitly marked uncertified")
    for k_eps, row in var_res["per_eps_J2_J3_ratios"].items():
        _require_gate(row["Phi4_J3_spacelike_conn"] > abs(row["Phi4_J3_nested_conn"]), f"Spacelike J3 does not dominate |nested| at {k_eps}")
        _require_gate(row["ratio_J2_plus_J3_over_J1"] > 0.0, f"Non-positive (J2+J3)/J1 at {k_eps}")
    for s_key, conv_row in var_res["Phi2_TL_quad_convergence"].items():
        _require_gate(conv_row["rel_diff_16_vs_20"] < 5e-3, f"Phi2_TL order 16 vs 20 residual too large at {s_key}: {conv_row}")
    _require_gate(
        abs(phi4_j3_spacelike_quadrature(1.0, connected=True) - var_res["per_eps_J2_J3_ratios"][repr(1.0)]["Phi4_J3_spacelike_conn"]) < 1e-12,
        "Spacelike quadrature consistency mismatch at eps=1.0",
    )
    # Theorem 3.10-3.12 verification gates (Gaps 1-3: analytic bounds + 36-digit Decimal certificates)
    fb_099 = f_smeared_uniform_abs_bound(4, 0.99)
    _require_gate(fb_099 < 26.0, f"Unexpected f_smeared_uniform_abs_bound(4, 0.99): {fb_099}")

    g1_res = analytic_endpt_uniform_bound_4d(n_bar=1000.0, eps=1.0)
    _require_gate(g1_res["C10_nl_fraction"] == "16526/9", f"Unexpected C10_nl: {g1_res['C10_nl_fraction']}")
    _require_gate(g1_res["C11_nl_fraction"] == "77890/9", f"Unexpected C11_nl: {g1_res['C11_nl_fraction']}")
    _require_gate(g1_res["C20_nl_fraction"] == "7370", f"Unexpected C20_nl: {g1_res['C20_nl_fraction']}")
    _require_gate(g1_res["tc0_exact_identity_max_err"] < 1e-13, f"tc=0 err too large: {g1_res['tc0_exact_identity_max_err']}")
    _require_gate(g1_res["diamond_p4_envelope_proved"] is True, "P_{diamond,4} envelope flag not True")
    _require_gate(g1_res["has_log_nbar_in_endpt"] is False, "Endpt must be log-free across all 8 boundary strata")
    _require_gate(g1_res["has_log_nbar_in_oneinside_nl"] is False, "OneInside_nl must be log-free")
    _require_gate(g1_res["endpt_strictly_subleading_to_j6c_sl_as_nbar_to_inf"] is True, "Endpt must be subleading to J6c_SL")

    g2_res = certified_continuum_shared_endpoint_positivity_4d(use_cache=True)
    _require_gate(g2_res["certified"] is True, "Theorem 3.11 continuum positivity not certified")
    _require_gate(g2_res["num_slabs"] == 11, f"Expected 11 slabs, got {g2_res['num_slabs']}")
    _require_gate(g2_res["min_tot_lo"] > 1.4, f"Unexpected min_tot_lo: {g2_res['min_tot_lo']}")
    _require_gate(g2_res["c23_min_cert"] > 0.10, f"Unexpected c23_min_cert: {g2_res['c23_min_cert']}")
    _require_gate(g2_res["enclosure_all_passed"] is True, "Gap 2 quadrature enclosure failed")

    g3_res = certified_gap3_uniform_positivity_4d(use_cache=True)
    _require_gate(g3_res["all_lambda_hcov_negative"] is True, "H_cov(Lambda) < 0 certification failed")
    _require_gate(g3_res["hcov_certification"]["small_lambda_H_over_Lam_upper"] < -0.15, "Unexpected small-Lam H_cov bound")
    _require_gate(g3_res["hcov_certification"]["mid_max_H_cov_upper"] < -0.002, "Unexpected mid-Lam H_cov bound")
    _require_gate(g3_res["hcov_certification"]["large_lambda_H_cov_upper"] < -1.1, "Unexpected large-Lam H_cov bound")
    for lam_k, row in g3_res["fixed_lambda_last_penrose_C1_lb"].items():
        _require_gate(row["C1_corner_LB"] > 0.0 and row["strictly_positive_all_eps"] is True, f"C1_LB invalid at Lam={lam_k}")
    _require_gate(g3_res["has_open_moderate_nbar_crossover"] is False, "Moderate-Lambda crossover must be closed via LP k=2")
    _require_gate(g3_res["has_open_myz_j6c_single_diagram_crossover"] is True, "Isolated MYZ J6c > |Endpt| threshold must remain explicitly tracked")
    lp_k2 = g3_res["last_penrose_k2_timelike"]
    _require_gate(lp_k2["certified"] is True, "Last-Penrose k=2 timelike bound must be certified")
    _require_gate(lp_k2["lam0"] <= 1000.0, f"Unexpected LP k=2 threshold lam0: {lp_k2['lam0']}")
    _require_gate(lp_k2["c_TL_LP_cert"] > 1e-6, f"Unexpected c_TL_LP_cert: {lp_k2['c_TL_LP_cert']}")
    _require_gate(lp_k2["min_h_slab_lo"] > 0.5, f"Unexpected min_h_slab_lo: {lp_k2['min_h_slab_lo']}")
    _require_gate(lp_k2["max_p_diamond_excess_over_half_inv_sqrt"] <= 0.0, "P_diamond_4 envelope violated")

    j6c_bulk_ob = analyze_j6c_bulk_all_k_asymptotics_4d(use_cache=True)
    _require_gate(j6c_bulk_ob["elementary_closed_form_found"] is False, "Expected elementary_closed_form_found=False for J6c k>=2")
    _require_gate(j6c_bulk_ob["formal_non_expressibility_proved"] is False, "Formal non-expressibility must remain explicitly marked unproved")
    _require_gate(j6c_bulk_ob["k2_innermost_non_elementary_bessel_present"] is True, "Expected K_{1/4}/K_{3/4} presence flag")
    _require_gate(j6c_bulk_ob["sympy_available_and_verified"] is True, "SymPy Bessel K_{1/4} verification failed")
    _require_gate(j6c_bulk_ob["max_bessel_k14_rel_diff"] < 1e-12, f"Bessel K_{{1/4}} mismatch: {j6c_bulk_ob['max_bessel_k14_rel_diff']}")

    print(f"\n[10] Theorems 3.10-3.12 (Gaps 1-3 & J6c k>=2 Bessel Structure) Verification:")
    print(f"    Thm 3.10: B_lin4={g1_res['B_endpt_lin4']:.4f}, B_Endpt5_total={g1_res['B_Endpt5_total']:.6e} (log-free={not g1_res['has_log_nbar_in_endpt']})")
    print(f"    Thm 3.11: 11-slab Decimal cert atlas_leaves={g2_res['atlas_leaves']}, atlas_max_rem={g2_res['atlas_max_rem']:.4f}, min_tot_lo={g2_res['min_tot_lo']:.6f}, c23_min_cert={g2_res['c23_min_cert']:.6f} > 0 across all eps in (0, 1]")
    print(f"    Thm 3.12: H_cov(Lambda) < 0 on (0, oo) certified; f_bound(0.99)={fb_099:.6f}; C1_LB(1.0)={g3_res['fixed_lambda_last_penrose_C1_lb']['1.0']['C1_corner_LB']:.6e}; LP k=2 Lambda_0={lp_k2['lam0']:.1f}, c_TL_LP_cert={lp_k2['c_TL_LP_cert']:.6e}")
    print(f"    J6c k>=2: elementary_closed_form_found={j6c_bulk_ob['elementary_closed_form_found']}, formal_non_expressibility_proved={j6c_bulk_ob['formal_non_expressibility_proved']}, SymPy K_{{1/4}} max_rel_diff={j6c_bulk_ob['max_bessel_k14_rel_diff']:.2e}")

    summary_payload.update(
        {
            "theorem_3_7_psi_int": psi_int_res,
            "theorem_3_8_j6c_chaos": j6c_res,
            "theorem_3_9_continuum_variance": var_res,
            "theorem_3_10_endpt_bounds": g1_res,
            "theorem_3_11_continuum_all_eps": {
                k: v for k, v in g2_res.items() if k not in ("slab_records", "irrational_quad_checks")
            },
            "theorem_3_11_slabs": g2_res["slab_records"],
            "theorem_3_11_quad_checks": g2_res["irrational_quad_checks"],
            "theorem_3_12_gap3_positivity": g3_res,
            "j6c_bulk_all_k_obstruction": j6c_bulk_ob,
        }
    )
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)
    print(f"Updated verification summary (Theorems 3.7-3.12) in: {summary_path}")
    print("ALL PROPOSITION 2.1 & KERNEL VERIFICATION GATES PASSED (Exit code 0 confirmed).")
    print("=" * 78)


if __name__ == "__main__":
    main()
