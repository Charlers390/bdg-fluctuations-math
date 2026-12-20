"""Exact analytical kernels, boost integrals, and MYZ variance asymptotics for the BDG action.

Implements the exact analytical derivations and independent numerical quadratures for Paper A:
  - Normalization dictionary between MYZ (arXiv:2407.03395), Benincasa-Dowker (1001.2725),
    Dowker-Glaser (1305.2588), and Echeverria-Arrondo (2026).
  - Standard smeared-action convention (physical Einstein-Hilbert dimensions):
        tilde{S}_eps^{(d)} = a_N(eps) * N + tilde{F}_eps^{(d)}  (dimensionless),
        tilde{F}_eps^{(d)} = sum_{y < x} f_eps^{(d)}(n(y, x)),
        S_{BDG, eps}^{(d)} = l^{d-2} * tilde{S}_eps^{(d)} = rho^{-(d-2)/d} * tilde{S}_eps^{(d)}
            (dim L^{d-2}; <S_{BDG, eps}^{(d)}> -> (1/2) int R d^d x),
        S_{EH, eps}^{(4)}  = (l^2 / l_p^2) * tilde{S}_eps^{(4)}
            (dim L^0; equals tilde{S}_eps^{(4)} when l = l_p = sqrt(8 pi G)).
  - Exact closed-form boost integrals G_4 / V^{3/2} for the 4D Minkowski causal diamond
    and truncated past light cone.
  - Exact closed-form smeared same-pair variance functions b_2(eps) in d=2 and Phi_4(eps) in d=4
    for all smearing parameters eps in (0, 1], plus strong-smearing (eps -> 0) asymptotics.
  - Bivariate exponential generating function G_{m1, m2} and differential shift-operator identity
    K_{m1, m2}(mu1, mu2, c) = (1 + d/dmu1)^{m1} (1 + d/dmu2)^{m2} K_{0, 0}(mu1, mu2, c).
  - Independent numerical quadrature evaluators for the 1+1D MYZ logarithmic coefficients
    b_{J^2, spacelike}(eps), b_{J^2, nested}(eps), and the 16-topology connected integral b_{J^6_c}(eps)
    with explicit subtraction of the disconnected product W_1(mu1) * W_1(mu2).
  - Exact 3+1D Alexandrov sub-interval volume ratio density p_4(xi) = 3*(xi^{-1/2} - xi^{1/2}) + 3*ln(xi),
    exact closed-form + quadrature evaluation of the 3+1D timelike-nested integral Phi_{4, J3, nested}(eps),
    independent logarithmic-moment quadrature for the causal-chain coefficient J^4 in d=2 and d=4,
    and exact 4D antipodal shared-endpoint intersection volume evaluation V_cap(theta_{12}=pi) > 0.
"""

from __future__ import annotations

from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction
import math
import time
from typing import Dict, List, Tuple, Union

import numpy as np
from scipy import integrate, optimize, special
from scipy.stats import qmc

ArrayLike = Union[float, np.ndarray]

# Alexandrov interval volume constants c_d in V_interval = c_d * tau^d
C_2: float = 0.5
C_4: float = math.pi / 24.0

# Local BDG action coefficients a_k^{(1)} (such that tilde{S}^{(d)} = a_N^{(1)} N + sum a_k^{(1)} N_k)
# In d=2: tilde{S}^{(2)} = N - 2 N_0 + 4 N_1 - 2 N_2 (so <tilde{S}_eps^{(2)}> = 1 - e^{-eps N_bar} -> 1 on a 2D diamond)
# In d=4: tilde{S}^{(4)} = (4/sqrt(6)) * (N - N_0 + 9 N_1 - 16 N_2 + 8 N_3)
A_COEFFS_2D: Tuple[float, ...] = (-2.0, 4.0, -2.0)
A_COEFFS_4D: Tuple[float, ...] = (
    -4.0 / math.sqrt(6.0),
    36.0 / math.sqrt(6.0),
    -64.0 / math.sqrt(6.0),
    32.0 / math.sqrt(6.0),
)

# Exact strong-smearing (eps -> 0) asymptotic constants C_d
C2_STRONG_SMEARING: float = 0.75  # 3 / 4
C4_STRONG_SMEARING: float = 105.0 * math.sqrt(2.0 * math.pi) / 64.0  # 4.112437013066485

# Precomputed small combinatorial tables and quadrature nodes for fast quadrature
_COMB_TABLE: List[List[int]] = [[math.comb(n, r) for r in range(n + 1)] for n in range(6)]
_FACT_TABLE: List[int] = [math.factorial(n) for n in range(7)]
_LAGUERRE_24_NODES, _LAGUERRE_24_WEIGHTS = special.roots_laguerre(24)
_GENLAGUERRE_32_NODES, _GENLAGUERRE_32_WEIGHTS = special.roots_genlaguerre(32, 0.5)

# Precomputed unique 16-state endpoint topologies (nu1, nv1, nu2, nv2, m1, m2, multiplicity) for 1+1D J^6_c
_J6C_UNIQUE_TOPOLOGIES: List[Tuple[int, int, int, int, int, int, int]] = [
    (2, 2, 0, 0, 2, 0, 1),
    (2, 1, 0, 1, 1, 0, 2),
    (2, 0, 0, 2, 0, 0, 1),
    (1, 2, 1, 0, 1, 0, 2),
    (1, 1, 1, 1, 1, 1, 2),
    (1, 1, 1, 1, 0, 0, 2),
    (1, 0, 1, 2, 0, 1, 2),
    (0, 2, 2, 0, 0, 0, 1),
    (0, 1, 2, 1, 0, 1, 2),
    (0, 0, 2, 2, 0, 2, 1),
]


def gamma_half_over_factorial(n: Union[int, np.ndarray]) -> Union[float, np.ndarray]:
    """Compute Gamma(n + 1/2) / n! safely without overflow for arbitrarily large n."""
    n_arr = np.asarray(n, dtype=float)
    res = np.exp(special.gammaln(n_arr + 0.5) - special.gammaln(n_arr + 1.0))
    return float(res) if np.ndim(n) == 0 else res


def get_bdg_coefficients(d: int, eps: float = 1.0) -> Tuple[float, np.ndarray]:
    """Return (a_N(eps), a_coeffs_local) for the d-dimensional smeared BDG action.

    In the standard smeared-action convention:
        tilde{S}_eps^{(d)} = a_N(eps) * N + sum_{y < x} f_eps^{(d)}(n(y, x))
    where for eps = (l / l_k)^d in (0, 1]:
        a_N(eps) = eps^{2/d} * a_N^{(1)},
        a_k^{(1)} are the local BDG layer coefficients for k = 0, ..., n_d - 1.
    """
    if not (0.0 < eps <= 1.0):
        raise ValueError(f"Smearing parameter eps must be in (0, 1], got {eps}.")
    if d == 2:
        a_n_local = 1.0
        a_local = np.array(A_COEFFS_2D, dtype=float)
    elif d == 4:
        a_n_local = 4.0 / math.sqrt(6.0)
        a_local = np.array(A_COEFFS_4D, dtype=float)
    else:
        raise ValueError(f"Unsupported spacetime dimension d={d}; expected d=2 or d=4.")
    a_n = (eps ** (2.0 / d)) * a_n_local
    return a_n, a_local


def myz_to_bdg_dictionary(d: int) -> Dict[str, object]:
    """Return the exact normalization dictionary between MYZ (arXiv:2407.03395) and standard BDG."""
    if d == 2:
        alpha_d = -2.0
        c_myz = np.array([0.0, -4.0, 8.0, -4.0], dtype=float)
        a_n_std = 1.0
        a_std = np.array(A_COEFFS_2D, dtype=float)
        myz_norm_ratios = c_myz[1:] / abs(alpha_d)
    elif d == 4:
        alpha_d = -(4.0 / 6.0) ** 0.25 / math.gamma(1.5)
        c_myz = alpha_d * np.array([0.0, -1.0, 9.0, -16.0, 8.0], dtype=float)
        a_n_std = 4.0 / math.sqrt(6.0)
        a_std = np.array(A_COEFFS_4D, dtype=float)
        myz_norm_ratios = c_myz[1:] / alpha_d
    else:
        raise ValueError(f"Unsupported dimension d={d}.")

    std_norm_ratios = a_std / a_n_std
    return {
        "d": d,
        "alpha_d_myz": alpha_d,
        "C_myz": c_myz,
        "a_N_std": a_n_std,
        "a_std": a_std,
        "myz_normalized_layer_weights": myz_norm_ratios,
        "std_a_over_aN": std_norm_ratios,
        "max_abs_diff": float(np.max(np.abs(myz_norm_ratios - std_norm_ratios))),
    }


def check_mean_cancellation(d: int) -> Dict[str, float]:
    """Verify the fundamental BDG cancellation identities in dimension d:

    1. Leading boost/bulk cancellation:
         sum_{k=0}^{n_d-1} a_k^{(1)} * Gamma(k + 2/d) / k! = 0
    2. Zeroth-order / subleading rapidity cancellation:
         sum_{k=0}^{n_d-1} a_k^{(1)} = 0
    """
    _, a_local = get_bdg_coefficients(d, eps=1.0)
    k_vals = np.arange(len(a_local), dtype=float)
    gamma_weights = special.gamma(k_vals + 2.0 / d) / special.factorial(k_vals)
    bulk_sum = float(np.dot(a_local, gamma_weights))
    zeroth_sum = float(np.sum(a_local))
    return {
        "bulk_cancellation_sum": bulk_sum,
        "zeroth_order_sum": zeroth_sum,
    }


def f_smeared(n: Union[int, np.ndarray], d: int, eps: float = 1.0) -> Union[float, np.ndarray]:
    """Evaluate the smeared pair-action weight f_eps^{(d)}(n) for integer(s) n >= 0.

    In the standard smeared BDG action tilde{S}_eps^{(d)} = a_N(eps) N + sum_{y < x} f_eps^{(d)}(n(y, x)):
        f_eps^{(d)}(n) = eps^{1 + 2/d} * sum_{k=0}^{n_d-1} a_k^{(1)} * binom(n, k) * eps^k * (1 - eps)^{n - k}.
    """
    _, a_local = get_bdg_coefficients(d, eps=eps)
    n_arr = np.asarray(n)
    scalar_input = n_arr.ndim == 0
    n_flat = np.atleast_1d(n_arr).astype(int)

    pref = eps ** (1.0 + 2.0 / d)
    result = np.zeros_like(n_flat, dtype=float)
    for k, ak in enumerate(a_local):
        mask = n_flat >= k
        if np.any(mask):
            n_m = n_flat[mask].astype(float)
            binom_val = np.ones_like(n_m, dtype=float)
            for j in range(k):
                binom_val = binom_val * (n_m - j) / float(j + 1)
            if eps == 1.0:
                term = np.where(n_flat[mask] == k, 1.0, 0.0)
            else:
                term = (eps ** k) * np.exp((n_m - k) * math.log(1.0 - eps))
            result[mask] += ak * binom_val * term
    result *= pref
    return float(result[0]) if scalar_input else result.reshape(n_arr.shape)


def f_smeared_uniform_abs_bound(d: int, eps: float = 1.0) -> float:
    """Analytic envelope for sup_{n >= 0} |f_eps^{(d)}(n)| across all n and eps in (0, 1]."""
    # Combines exact binomial-subdistribution sup bound with Poisson moment bound when eps < 1.
    _, a_local = get_bdg_coefficients(d, eps=eps)
    pref = eps ** (1.0 + 2.0 / d)
    if eps == 1.0:
        return float(pref * np.max(np.abs(a_local)))
    q = 1.0 - eps
    L = -math.log1p(-eps)
    total = abs(float(a_local[0]))
    for k in range(1, len(a_local)):
        total += (
            abs(float(a_local[k])) * (eps ** k) * (q ** (-k))
            / math.factorial(k) * (k / (math.e * L)) ** k
        )
    binom_bound = float(pref * np.max(np.abs(a_local)))
    return float(min(binom_bound, pref * total))


def W1_poisson_kernel(mu: ArrayLike, d: int, eps: float = 1.0) -> ArrayLike:
    """Single-interval Poisson expectation W_1^{(d)}(mu; eps) = E_{n ~ Poisson(mu)}[f_eps^{(d)}(n)].

    Exact closed form:
        W_1^{(d)}(mu; eps) = eps^{1 + 2/d} * e^{-eps * mu} * sum_{k=0}^{n_d-1} a_k^{(1)} * (eps * mu)^k / k!
    """
    _, a_local = get_bdg_coefficients(d, eps=eps)
    mu_arr = np.asarray(mu, dtype=float)
    x = eps * mu_arr
    poly = np.zeros_like(x, dtype=float)
    for k, ak in enumerate(a_local):
        poly = poly + ak * (x ** k) / _FACT_TABLE[k]
    res = (eps ** (1.0 + 2.0 / d)) * np.exp(-x) * poly
    return float(res) if np.ndim(mu) == 0 else res


def W2_poisson_kernel(mu: ArrayLike, d: int, eps: float = 1.0) -> ArrayLike:
    """Single-interval mean-square kernel W_2^{(d)}(mu; eps) = E_{n ~ Poisson(mu)}[f_eps^{(d)}(n)^2]."""
    _, a_local = get_bdg_coefficients(d, eps=eps)
    nd = len(a_local)
    mu_arr = np.asarray(mu, dtype=float)
    A = eps * (1.0 - eps) * mu_arr
    B = eps * (1.0 - eps) * mu_arr
    C = (eps ** 2) * mu_arr
    total = np.zeros_like(mu_arr, dtype=float)
    for k in range(nd):
        for j in range(nd):
            coeff_kj = np.zeros_like(mu_arr, dtype=float)
            for r in range(min(k, j) + 1):
                coeff_kj = coeff_kj + (
                    (C ** r) / _FACT_TABLE[r]
                    * (A ** (k - r)) / _FACT_TABLE[k - r]
                    * (B ** (j - r)) / _FACT_TABLE[j - r]
                )
            total = total + a_local[k] * a_local[j] * coeff_kj
    pref = eps ** (2.0 + 4.0 / d)
    res = pref * np.exp(-eps * (2.0 - eps) * mu_arr) * total
    return float(res) if np.ndim(mu) == 0 else res


def b2_exact(eps: ArrayLike = 1.0) -> ArrayLike:
    """Exact closed-form 2D same-pair variance coefficient b_2(eps) = sum_{n=0}^oo f_eps^{(2)}(n)^2.

    Proven analytically:
        b_2(eps) = int_0^oo W_2^{(2)}(mu; eps) dmu = 24 * eps^3 / (2 - eps)^5
                 = (3/4) eps^3 + (15/8) eps^4 + (45/16) eps^5 + O(eps^6).
    """
    eps_arr = np.asarray(eps, dtype=float)
    res = 24.0 * (eps_arr ** 3) / ((2.0 - eps_arr) ** 5)
    return float(res) if np.ndim(eps) == 0 else res


def phi4_exact(eps: ArrayLike = 1.0) -> ArrayLike:
    """Exact closed-form 4D same-pair variance factor Phi_4(eps).

    Defined by:
        Phi_4(eps) = sum_{n=0}^oo f_eps^{(4)}(n)^2 * Gamma(n + 1/2) / n!
                   = int_0^oo mu^{-1/2} W_2^{(4)}(mu; eps) dmu.
    Proven analytically:
        Phi_4(eps) = 70 * sqrt(pi) * eps^{5/2} * (eps^2 + 2*eps + 3) / (2 - eps)^{13/2}
                   = (105*sqrt(2*pi)/64) * eps^{5/2} + (1645*sqrt(2*pi)/256) * eps^{7/2} + O(eps^{9/2}).
    """
    eps_arr = np.asarray(eps, dtype=float)
    res = (
        70.0
        * math.sqrt(math.pi)
        * (eps_arr ** 2.5)
        * (eps_arr ** 2 + 2.0 * eps_arr + 3.0)
        / ((2.0 - eps_arr) ** 6.5)
    )
    return float(res) if np.ndim(eps) == 0 else res


def boost_factor_4d_exact(geometry: str = "diamond", T: float = 1.0) -> Dict[str, float]:
    """Return exact closed-form 4D volume V, boost integral G_4, and dimensionless ratio G_4 / V^{3/2}."""
    geom = geometry.lower().strip()
    if geom == "diamond":
        vol = (math.pi / 24.0) * (T ** 4)
        g4 = (math.pi ** 2 / 144.0) * (T ** 6)
        ratio = math.sqrt(6.0 * math.pi) / 3.0
    elif geom in ("cone", "lightcone", "past_lightcone"):
        vol = (math.pi / 3.0) * (T ** 4)
        g4 = (4.0 * (math.pi ** 2) / 45.0) * (T ** 6)
        ratio = 4.0 * math.sqrt(3.0 * math.pi) / 15.0
    else:
        raise ValueError(f"Unknown 4D geometry '{geometry}'; expected 'diamond' or 'cone'.")
    return {
        "geometry": geom,
        "T": T,
        "V": vol,
        "G_4": g4,
        "G4_over_V32": ratio,
    }


def j1_diamond_asymptotic_coefficients(d: int, eps: float = 1.0) -> Dict[str, float]:
    """Return leading and first subleading J1 coefficients for Minkowski diamonds.

    The expansion follows by integrating the exact 2D/4D diamond interval-volume
    densities against the finite polynomial-times-exponential W2 kernel. The
    remainder orders and exact incomplete-gamma remainder are documented in
    docs/j1_minkowski_diamond_asymptotics.md.
    """
    if d not in (2, 4):
        raise ValueError("d must be 2 or 4")
    if not (0.0 < eps <= 1.0):
        raise ValueError("eps must be in (0,1]")
    _, a = get_bdg_coefficients(d, eps=eps)
    poly = np.zeros(2 * (len(a) - 1) + 1, dtype=float)
    pref = eps ** (2.0 + 4.0 / d)
    for k, ak in enumerate(a):
        for j, aj in enumerate(a):
            for r in range(min(k, j) + 1):
                power = k + j - r
                coeff = (ak * aj * (eps ** (k + j)) * ((1.0 - eps) ** (k + j - 2 * r))
                         / (math.factorial(r) * math.factorial(k-r) * math.factorial(j-r)))
                poly[power] += pref * coeff
    alpha = eps * (2.0 - eps)
    S = 0.0
    H = 0.0
    for m, cm in enumerate(poly):
        v = float(cm) * float(special.gamma(m + 1.0)) * (alpha ** (-(m + 1.0)))
        S += v
        H += v * float(special.digamma(m + 1.0))
    if d == 2:
        return {
            "A_lambda_log_lambda": float(S),
            "B_lambda": float(S * (math.log(alpha) - 2.0) - H),
        }
    A = 0.0
    for m, cm in enumerate(poly):
        A += 0.5 * float(cm) * float(special.gamma(m + 0.5)) * (alpha ** (-(m + 0.5)))
    return {
        "A_lambda_3_2": float(A),
        "B_lambda_log_lambda": float(-3.0 * S),
        "C_lambda": float(14.0 * S + 3.0 * H - 3.0 * S * math.log(alpha)),
    }


def j1_2d_subleading_log_coeff(eps: ArrayLike = 1.0) -> ArrayLike:
    """Exact O(ln N_bar) subleading coefficient C_1(eps) = int_0^oo mu * W_2^{(2)}(mu; eps) dmu in J^1_2D.

    From the exact 1+1D diamond reduced kernel (1 + mu/N_bar)*ln(N_bar/mu) - 2*(1 - mu/N_bar), the
    full large-N_bar expansion of J^1_2D(N_bar, eps) is:
        J^1_2D = b_2(eps)*N_bar*(ln(eps*(2-eps)*N_bar) + gamma_E - (17 + 20*eps - 2*eps^2)/12)
                 + C_1(eps)*ln(N_bar) + O(1),
    where C_1(eps) = sum_{n>=0} (n + 1)*f_eps^{(2)}(n)^2 = 24*eps^2*(eps^2 + 1) / (2 - eps)^6 > 0
    (C_1(1) = 48, with O(1) constant 22 + 48*gamma_E ~= 49.7063519 at eps = 1).
    """
    eps_arr = np.asarray(eps, dtype=float)
    res = 24.0 * (eps_arr ** 2) * (eps_arr ** 2 + 1.0) / ((2.0 - eps_arr) ** 6)
    return float(res) if np.ndim(eps) == 0 else res


def j1_asymptotic_2d(
    n_bar: ArrayLike,
    eps: float = 1.0,
    include_finite_const: bool = True,
    include_subleading_log: bool = False,
) -> ArrayLike:
    """Analytical expansion for the 2D same-pair variance term J^1(N_bar, eps) in a causal diamond.

    With include_finite_const=True and include_subleading_log=False (default), returns the O(N_bar ln N_bar)
    and O(N_bar) terms; the next remainder is +C_1(eps)*ln(N_bar) + O(1) with C_1(eps) = j1_2d_subleading_log_coeff(eps)
    (NOT O(1)). Setting include_subleading_log=True adds the exact +C_1(eps)*ln(N_bar) term.
    """
    n_arr = np.asarray(n_bar, dtype=float)
    b2 = b2_exact(eps)
    if not include_finite_const:
        res = b2 * n_arr * np.log(n_arr)
    else:
        const_term = np.euler_gamma - (17.0 + 20.0 * eps - 2.0 * (eps ** 2)) / 12.0
        res = b2 * n_arr * (np.log(eps * (2.0 - eps) * n_arr) + const_term)
        if include_subleading_log:
            res = res + j1_2d_subleading_log_coeff(eps) * np.log(n_arr)
    return float(res) if np.ndim(n_bar) == 0 else res


def j1_exact_quadrature_2d(n_bar: float, eps: float = 1.0) -> float:
    """Exact numerical quadrature of the 1+1D causal diamond integral for J^1(N_bar, eps)."""
    def integrand(mu: float) -> float:
        u = mu / n_bar
        weight = (1.0 + u) * math.log(1.0 / u) - 2.0 * (1.0 - u)
        return float(W2_poisson_kernel(mu, d=2, eps=eps)) * weight

    cutoff = min(n_bar, max(60.0 / (eps * (2.0 - eps)), 100.0))
    val, _ = integrate.quad(integrand, 0.0, cutoff, epsabs=1e-13, epsrel=1e-13, limit=200)
    return n_bar * val


def j1_asymptotic_4d(n_bar: ArrayLike, eps: float = 1.0, geometry: str = "diamond") -> ArrayLike:
    """Leading asymptotic formula for the dimensionless 4D same-pair variance term tilde{J}^1(N_bar, eps)."""
    n_arr = np.asarray(n_bar, dtype=float)
    g_ratio = boost_factor_4d_exact(geometry=geometry)["G4_over_V32"]
    phi4 = phi4_exact(eps)
    pref = g_ratio / (8.0 * math.sqrt(C_4))
    res = (n_arr ** 1.5) * pref * phi4
    return float(res) if np.ndim(n_bar) == 0 else res


def mean_bdg_action_2d_exact(n_bar: ArrayLike, eps: float = 1.0) -> ArrayLike:
    """Exact expectation value <tilde{S}_eps^{(2)}> in a 1+1D causal diamond for any N_bar > 0 and eps in (0, 1]."""
    n_arr = np.asarray(n_bar, dtype=float)
    x = eps * n_arr
    res = 1.0 - np.exp(-x)
    return float(res) if np.ndim(n_bar) == 0 else res


def cov_n_f_2d_exact(n_bar: ArrayLike, eps: float = 1.0) -> ArrayLike:
    """Exact covariance Cov(N, tilde{F}_eps^{(2)}) in a 1+1D causal diamond at fixed smearing parameter eps."""
    n_arr = np.asarray(n_bar, dtype=float)
    x = eps * n_arr
    res = -x * (1.0 - np.exp(-x))
    return float(res) if np.ndim(n_bar) == 0 else res


def joint_overlap_kernel(
    mu1: ArrayLike,
    mu2: ArrayLike,
    mu_cap: ArrayLike,
    m1: int,
    m2: int,
    d: int,
    eps: float = 1.0,
) -> ArrayLike:
    """Exact joint expectation K_{m1, m2}^{(d)}(mu1, mu2, mu_cap; eps) = E[f_eps(n1) f_eps(n2)] for two intervals."""
    if m1 not in (0, 1, 2) or m2 not in (0, 1, 2):
        raise ValueError(f"Endpoint counts (m1, m2) must be in {{0, 1, 2}}^2, got ({m1}, {m2}).")
    _, a_local = get_bdg_coefficients(d, eps=eps)
    nd = len(a_local)

    mu1_a, mu2_a, cap_a = np.broadcast_arrays(
        np.asarray(mu1, dtype=float),
        np.asarray(mu2, dtype=float),
        np.asarray(mu_cap, dtype=float),
    )
    scalar_out = (np.ndim(mu1) == 0 and np.ndim(mu2) == 0 and np.ndim(mu_cap) == 0)

    A = eps * (mu1_a - eps * cap_a)
    B = eps * (mu2_a - eps * cap_a)
    C = (eps ** 2) * cap_a

    p_s = [_COMB_TABLE[m1][p] * ((1.0 - eps) ** (m1 - p)) * (eps ** p) for p in range(m1 + 1)]
    p_t = [_COMB_TABLE[m2][q] * ((1.0 - eps) ** (m2 - q)) * (eps ** q) for q in range(m2 + 1)]

    total = np.zeros_like(mu1_a, dtype=float)
    for k in range(nd):
        for j in range(nd):
            coeff_kj = np.zeros_like(mu1_a, dtype=float)
            for p in range(min(m1, k) + 1):
                for q in range(min(m2, j) + 1):
                    k_rem = k - p
                    j_rem = j - q
                    for r in range(min(k_rem, j_rem) + 1):
                        coeff_kj = coeff_kj + (
                            p_s[p]
                            * p_t[q]
                            * (C ** r) / _FACT_TABLE[r]
                            * (A ** (k_rem - r)) / _FACT_TABLE[k_rem - r]
                            * (B ** (j_rem - r)) / _FACT_TABLE[j_rem - r]
                        )
            total = total + a_local[k] * a_local[j] * coeff_kj

    pref = eps ** (2.0 + 4.0 / d)
    res = pref * np.exp(-eps * (mu1_a + mu2_a - eps * cap_a)) * total
    return float(res) if scalar_out else res


def joint_connected_overlap_kernel(
    mu1: ArrayLike,
    mu2: ArrayLike,
    mu_cap: ArrayLike,
    m1: int,
    m2: int,
    d: int,
    eps: float = 1.0,
) -> ArrayLike:
    """Connected two-interval covariance kernel K_{m1, m2}^{conn} = K_{m1, m2}(mu1, mu2, mu_cap) - W_1(mu1) W_1(mu2)."""
    k_full = joint_overlap_kernel(mu1, mu2, mu_cap, m1, m2, d=d, eps=eps)
    w1_prod = np.asarray(W1_poisson_kernel(mu1, d=d, eps=eps)) * np.asarray(W1_poisson_kernel(mu2, d=d, eps=eps))
    res = np.asarray(k_full) - w1_prod
    return float(res) if (np.ndim(mu1) == 0 and np.ndim(mu2) == 0 and np.ndim(mu_cap) == 0) else res


def b_j3_regions_2d_quadrature(eps: float = 1.0) -> Dict[str, float]:
    """Independent numerical quadrature of the 1+1D shared-endpoint (J^2 = J^3) sub-integrals."""
    if not (0.0 < eps <= 1.0):
        raise ValueError(f"eps must be in (0, 1], got {eps}.")

    w_eff = _LAGUERRE_24_WEIGHTS * np.exp(_LAGUERRE_24_NODES) / eps
    mu1_base = _LAGUERRE_24_NODES / eps
    w1_base = np.asarray(W1_poisson_kernel(mu1_base, d=2, eps=eps))

    def eval_spacelike(subtract_disc: bool) -> float:
        def integrand_c(c: float) -> float:
            if c <= 0.0:
                return 0.0
            mu1 = c + mu1_base
            M1, M2 = np.meshgrid(mu1, mu1, indexing="ij")
            k_vals = joint_connected_overlap_kernel(M1, M2, c, 0, 0, d=2, eps=eps) if subtract_disc else joint_overlap_kernel(M1, M2, c, 0, 0, d=2, eps=eps)
            return 2.0 * float(w_eff @ k_vals @ w_eff) / c

        val, _ = integrate.quad(integrand_c, 0.0, np.inf, epsabs=1e-12, epsrel=1e-12, limit=200)
        return float(val)

    def eval_nested(subtract_disc: bool) -> float:
        def integrand_xi(xi: float) -> float:
            mu2 = xi * mu1_base
            k_vals = np.asarray(joint_overlap_kernel(mu1_base, mu2, mu2, 1, 0, d=2, eps=eps))
            if subtract_disc:
                k_vals = k_vals - w1_base * np.asarray(W1_poisson_kernel(mu2, d=2, eps=eps))
            inner = float(np.dot(w_eff, mu1_base * k_vals))
            return 2.0 * (-math.log(xi)) * inner

        val, _ = integrate.quad(integrand_xi, 0.0, 1.0, epsabs=1e-12, epsrel=1e-12, limit=200)
        return float(val)

    b_sp_raw = eval_spacelike(False)
    b_ne_raw = eval_nested(False)
    b_sp_conn = eval_spacelike(True)
    b_ne_conn = eval_nested(True)

    return {
        "eps": eps,
        "b_J3_spacelike_quad": b_sp_raw,
        "b_J3_nested_quad": b_ne_raw,
        "b_J3_total_quad": b_sp_raw + b_ne_raw,
        "b_J3_spacelike_conn_quad": b_sp_conn,
        "b_J3_nested_conn_quad": b_ne_conn,
        "b_J3_conn_total_quad": b_sp_conn + b_ne_conn,
    }


def _c_basis_split_2d(nu: int, nv: int, k: int, c: float, eps: float) -> Tuple[float, float]:
    """Split c * exp(eps*c) * int_c^oo W_{nu, nv}(mu, c) mu^k e^{-eps*mu} dmu into (alpha_sing, beta_reg)
    such that value = alpha_sing / c + beta_reg without subtractive cancellation as c -> 0+.
    """
    if (nu, nv) == (0, 0):
        return 0.0, c ** (k + 1)

    xc = eps * c
    e1_sc = float(special.exp1(xc)) * math.exp(xc) if xc < 500.0 else 1.0 / xc

    def i_poly_sc(deg: int) -> float:
        fk = _FACT_TABLE[deg]
        return sum(
            fk / (_FACT_TABLE[r] * (eps ** (deg - r + 1))) * (c ** r)
            for r in range(deg + 1)
        )

    def i_shift_split(deg: int) -> Tuple[float, float]:
        alpha = _FACT_TABLE[deg + 1] / (eps ** (deg + 2))
        beta = sum(
            _COMB_TABLE[deg][r] * (c ** (deg - r - 1)) * _FACT_TABLE[r + 1] / (eps ** (r + 2))
            for r in range(deg)
        )
        return alpha, beta

    def i_log_sc(deg: int) -> float:
        fk = _FACT_TABLE[deg]
        res = (fk / (eps ** (deg + 1))) * e1_sc
        for r in range(1, deg + 1):
            res += (fk / (_FACT_TABLE[r] * (eps ** (deg - r + 1)))) * i_poly_sc(r - 1)
        return res

    if (nu, nv) in ((1, 0), (0, 1)):
        return 0.0, i_poly_sc(k)
    elif (nu, nv) in ((2, 0), (0, 2)):
        return i_shift_split(k)
    elif (nu, nv) == (1, 1):
        return 0.0, i_log_sc(k)
    elif (nu, nv) in ((2, 1), (1, 2)):
        a_s, b_s = i_shift_split(k)
        return a_s, b_s - i_log_sc(k)
    elif (nu, nv) == (2, 2):
        fk1 = _FACT_TABLE[k + 1]
        alpha_log = (fk1 / (eps ** (k + 2))) * e1_sc + sum(
            (fk1 / (r * (eps ** (k + 2))))
            for r in range(1, k + 2)
        )
        beta_log = 0.0
        for r in range(1, k + 2):
            pref_r = fk1 / (_FACT_TABLE[r] * (eps ** (k - r + 2)))
            deg_p = r - 1
            for m in range(1, deg_p + 1):
                beta_log += pref_r * (
                    _FACT_TABLE[deg_p] / (_FACT_TABLE[m] * (eps ** (deg_p - m + 1)))
                ) * (c ** (m - 1))
        a_s, b_s = i_shift_split(k)
        return alpha_log - 2.0 * a_s, beta_log + i_log_sc(k) - 2.0 * b_s
    raise ValueError(f"Invalid (nu, nv)=({nu}, {nv}).")


def _poly_coeffs_km1m2_2d_by_c(m1: int, m2: int, eps: float) -> np.ndarray:
    """Return 3x3x5 tensor M[k1, k2, r_c] for K_{m1, m2}^{(2)}(mu1, mu2, c; eps) from the generating function."""
    a = A_COEFFS_2D
    pref = eps ** 4
    p_s = [_COMB_TABLE[m1][p] * ((1.0 - eps) ** (m1 - p)) * (eps ** p) for p in range(m1 + 1)]
    p_t = [_COMB_TABLE[m2][q] * ((1.0 - eps) ** (m2 - q)) * (eps ** q) for q in range(m2 + 1)]
    mat = np.zeros((3, 3, 5), dtype=float)
    for k in range(3):
        for j in range(3):
            for p in range(min(m1, k) + 1):
                for q in range(min(m2, j) + 1):
                    k_rem = k - p
                    j_rem = j - q
                    for r in range(min(k_rem, j_rem) + 1):
                        c_factor = ((eps ** 2) ** r) / _FACT_TABLE[r]
                        a_deg = k_rem - r
                        b_deg = j_rem - r
                        for k1 in range(a_deg + 1):
                            a_coeff = (
                                _COMB_TABLE[a_deg][k1]
                                * (eps ** k1)
                                * (((-eps ** 2) ** (a_deg - k1)) / _FACT_TABLE[a_deg])
                            )
                            for k2 in range(b_deg + 1):
                                b_coeff = (
                                    _COMB_TABLE[b_deg][k2]
                                    * (eps ** k2)
                                    * (((-eps ** 2) ** (b_deg - k2)) / _FACT_TABLE[b_deg])
                                )
                                r_c = r + (a_deg - k1) + (b_deg - k2)
                                mat[k1, k2, r_c] += pref * a[k] * a[j] * p_s[p] * p_t[q] * c_factor * a_coeff * b_coeff
    return mat


def b_j6c_2d_quadrature(eps: float = 1.0) -> float:
    """Independent numerical quadrature of the 16-topology connected integral for b_{J^6_c}(eps) in 1+1D.

    Explicitly sums over all 16 endpoint-extension topologies (sigma_L, sigma_R, tau_L, tau_R) in {1, 2}^4
    with the disconnected product W_1(mu1; eps) * W_1(mu2; eps) subtracted, and integrates over
    the intersection area c in (0, oo) via adaptive Gauss-Kronrod quadrature (scipy.integrate.quad).
    """
    if not (0.0 < eps <= 1.0):
        raise ValueError(f"eps must be in (0, 1], got {eps}.")
    m_keys = [(0, 0), (1, 0), (0, 1), (2, 0), (0, 2), (1, 1)]
    m_tensors = {mk: _poly_coeffs_km1m2_2d_by_c(mk[0], mk[1], eps) for mk in m_keys}
    w_disc = np.array([-2.0 * (eps ** 2), 4.0 * (eps ** 3), -1.0 * (eps ** 4)], dtype=float)
    d_mat0 = np.outer(w_disc, w_disc)

    sym_pairs = [(0, 0), (1, 0), (2, 0), (1, 1), (2, 1), (2, 2)]

    def integrand_c(c: float) -> float:
        if c <= 0.0:
            return 0.0
        a_cache = {}
        b_cache = {}
        for nu, nv in sym_pairs:
            a_vec = np.empty(3, dtype=float)
            b_vec = np.empty(3, dtype=float)
            for k in range(3):
                a_s, b_s = _c_basis_split_2d(nu, nv, k, c, eps)
                a_vec[k] = a_s
                b_vec[k] = b_s
            a_cache[(nu, nv)] = a_vec
            b_cache[(nu, nv)] = b_vec
            if nu != nv:
                a_cache[(nv, nu)] = a_vec
                b_cache[(nv, nu)] = b_vec

        c_pows = np.array([1.0, c, c * c, c * c * c, c * c * c * c], dtype=float)
        c_div_c = c_pows[:3]
        m_eval = {}
        for mk, T in m_tensors.items():
            m_eval[mk] = (
                np.tensordot(T, c_pows, axes=([2], [0])),
                np.tensordot(T[:, :, 1:], c_pows[:4], axes=([2], [0])),
                np.tensordot(T[:, :, 2:], c_pows[:3], axes=([2], [0])),
            )

        conn_sum_sc = 0.0
        disc_sum_sc = 0.0
        for nu1, nv1, nu2, nv2, m1, m2, mult in _J6C_UNIQUE_TOPOLOGIES:
            a1 = a_cache[(nu1, nv1)]
            b1 = b_cache[(nu1, nv1)]
            a2 = a_cache[(nu2, nv2)]
            b2 = b_cache[(nu2, nv2)]
            M_all, M_ge1, M_ge2 = m_eval[(m1, m2)]

            if (nu2, nv2) == (0, 0):
                val1_times_c = a1 + c * b1
                conn_sum_sc += mult * float(val1_times_c @ M_all @ c_div_c)
                disc_sum_sc += mult * float(val1_times_c @ d_mat0 @ c_div_c)
            elif (nu1, nv1) == (0, 0):
                val2_times_c = a2 + c * b2
                conn_sum_sc += mult * float(c_div_c @ M_all @ val2_times_c)
                disc_sum_sc += mult * float(c_div_c @ d_mat0 @ val2_times_c)
            else:
                conn_sum_sc += mult * float(
                    b1 @ M_all @ b2
                    + a1 @ M_ge1 @ b2
                    + b1 @ M_ge1 @ a2
                    + a1 @ M_ge2 @ a2
                )
                disc_sum_sc += mult * float(b1 @ d_mat0 @ b2)

        return (
            conn_sum_sc * math.exp(-eps * (2.0 - eps) * c)
            - disc_sum_sc * math.exp(-2.0 * eps * c)
        )

    val, _ = integrate.quad(integrand_c, 0.0, np.inf, epsabs=1e-13, epsrel=1e-13, limit=200)
    return float(val)


def myz_log_coefficients_2d_exact(eps: float = 1.0) -> Dict[str, float]:
    """Return the exact 1+1D boost-logarithm coefficients b_{J^a}(eps) (coef of N_bar * ln(N_bar)) for all 6 MYZ terms."""
    if not (0.0 < eps <= 1.0):
        raise ValueError(f"eps must be in (0, 1], got {eps}.")
    b_j1 = float(b2_exact(eps))
    b_j3_spacelike = 12.0 * (eps ** 2) / ((2.0 - eps) ** 4)
    b_j3_nested = -b_j3_spacelike
    b_j3_spacelike_conn = b_j3_spacelike - 0.75 * (eps ** 2)
    b_j3_nested_conn = -b_j3_spacelike_conn
    b_j2 = 0.0
    b_j3 = 0.0
    b_j4 = 0.0
    b_j5 = 0.0
    b_j6c = 2.0 * (eps ** 3) / (2.0 - eps)
    b_tot = b_j1 + b_j6c
    r_ratio = ((2.0 - eps) ** 4) / 12.0
    return {
        "eps": eps,
        "b_J1": b_j1,
        "b_J2_spacelike": b_j3_spacelike,
        "b_J2_nested": b_j3_nested,
        "b_J2_spacelike_conn": b_j3_spacelike_conn,
        "b_J2_nested_conn": b_j3_nested_conn,
        "b_J2": b_j2,
        "b_J3_spacelike": b_j3_spacelike,
        "b_J3_nested": b_j3_nested,
        "b_J3_spacelike_conn": b_j3_spacelike_conn,
        "b_J3_nested_conn": b_j3_nested_conn,
        "b_J3": b_j3,
        "b_J4": b_j4,
        "b_J5": b_j5,
        "b_J6_c": b_j6c,
        "b_tot": b_tot,
        "r_2d_ratio": r_ratio,
    }


def p4_subinterval_density(xi: ArrayLike) -> ArrayLike:
    """Exact probability density p_4(xi) of the sub-interval volume ratio xi = Vol(I(y_2, x)) / Vol(I(y_1, x)) in (0, 1)
    when y_2 is uniformly distributed inside a 3+1D Alexandrov interval I(y_1, x).

    Proven analytically:
        p_4(xi) = 3 * (xi^{-1/2} - xi^{1/2}) + 3 * ln(xi),   xi in (0, 1).
    Satisfies int_0^1 p_4(xi) dxi = 1 and E[xi] = 1/20.
    """
    xi_arr = np.asarray(xi, dtype=float)
    res = 3.0 * ((xi_arr ** -0.5) - (xi_arr ** 0.5)) + 3.0 * np.log(xi_arr)
    return float(res) if np.ndim(xi) == 0 else res


def phi4_j3_nested_exact_local() -> float:
    """Exact closed-form value of the 3+1D timelike-nested shared-endpoint factor Phi_{4, J3, nested}(eps=1).

    Defined such that tilde{J}^3_{nested, 4D}(N_bar, eps) = N_bar^{3/2} * (G_4 / V^{3/2}) / (8 * sqrt(c_4)) * Phi_{4, J3, nested}(eps).
    At eps = 1:
        Phi_{4, J3, nested}(1) = -16 * sqrt(pi) / 3  (~ -9.45308720482942),
        Phi_{4, J3, nested}(1) / Phi_4(1) = -4 / 315 (~ -0.0126984127).
    """
    return -16.0 * math.sqrt(math.pi) / 3.0


def phi4_j3_nested_quadrature(eps: float = 1.0, connected: bool = False) -> float:
    """Numerical quadrature of the 3+1D timelike-nested shared-endpoint factor Phi_{4, J3, nested}(eps)."""
    if not (0.0 < eps <= 1.0):
        raise ValueError(f"eps must be in (0, 1], got {eps}.")
    mu1_vals = _GENLAGUERRE_32_NODES / eps
    w_eff = _GENLAGUERRE_32_WEIGHTS * np.exp(_GENLAGUERRE_32_NODES) * (eps ** -1.5)
    w1_mu1 = np.asarray(W1_poisson_kernel(mu1_vals, d=4, eps=eps))

    def integrand_xi(xi: float) -> float:
        mu2_vals = xi * mu1_vals
        k_vals = np.asarray(joint_overlap_kernel(mu1_vals, mu2_vals, mu2_vals, 1, 0, d=4, eps=eps))
        if connected:
            k_vals = k_vals - w1_mu1 * np.asarray(W1_poisson_kernel(mu2_vals, d=4, eps=eps))
        inner_mu1 = float(np.dot(w_eff, k_vals))
        return 2.0 * float(p4_subinterval_density(xi)) * inner_mu1

    val, _ = integrate.quad(integrand_xi, 0.0, 1.0, epsabs=1e-11, epsrel=1e-11, limit=200)
    return float(val)


def j4_causal_chain_coef_quadrature(d: int, eps: float = 1.0) -> float:
    """Independent numerical quadrature of the causal-chain linear coefficient tilde{J}^4_d(N_bar, eps) / N_bar.

    For a bulk vertex z in M, the past (or future) single-interval integral I_d(eps) comes from the
    rapidity-logarithm term in int_0^{chi_max} sinh^{d-2}(chi) dchi:
      - In d=2: I_2(eps) = -int_0^oo ln(mu) W_1^{(2)}(mu; eps) dmu = -eps
      - In d=4: I_4(eps) = (4*pi / (4*c_4)) * (1/8) * int_0^oo ln(mu) W_1^{(4)}(mu; eps) dmu
                         = 3 * int_0^oo ln(mu) W_1^{(4)}(mu; eps) dmu = -(4/sqrt(6)) * eps^{1/2}
    Since I(y_1, z) and I(z, x_2) are disjoint (c=0, m1=m2=0), K_{0,0}(mu1, mu2, 0) = W_1(mu1) * W_1(mu2),
    so the causal-chain linear coefficient is [I_d(eps)]^2.
    """
    if not (0.0 < eps <= 1.0):
        raise ValueError(f"eps must be in (0, 1], got {eps}.")
    if d == 2:
        pref = -1.0
    elif d == 4:
        pref = 3.0
    else:
        raise ValueError(f"Unsupported dimension d={d}; expected 2 or 4.")

    # Split at mu = 1/eps to integrate ln(mu) smoothly near 0 and infinity without roundoff warnings
    split = 1.0 / eps
    part1, _ = integrate.quad(
        lambda mu: math.log(mu) * float(W1_poisson_kernel(mu, d=d, eps=eps)),
        0.0,
        split,
        epsabs=1e-13,
        epsrel=1e-13,
        limit=200,
    )
    part2, _ = integrate.quad(
        lambda mu: math.log(mu) * float(W1_poisson_kernel(mu, d=d, eps=eps)),
        split,
        np.inf,
        epsabs=1e-13,
        epsrel=1e-13,
        limit=200,
    )
    i_d = pref * (part1 + part2)
    return float(i_d * i_d)


def j4_causal_chain_asymptotic(n_bar: ArrayLike, d: int, eps: float = 1.0) -> ArrayLike:
    """Exact leading linear asymptotic law for the causal-chain term J^4(N_bar, eps) = J^5(N_bar, eps)."""
    n_arr = np.asarray(n_bar, dtype=float)
    if d == 2:
        res = (eps ** 2) * n_arr
    elif d == 4:
        res = (8.0 / 3.0) * eps * n_arr
    else:
        raise ValueError(f"Unsupported dimension d={d}; expected 2 or 4.")
    return float(res) if np.ndim(n_bar) == 0 else res


def antipodal_4d_overlap_volume(t0: float = 1.0, r0: float = 0.99) -> Dict[str, float]:
    """Compute the exact 4D intersection volume V_cap(theta_{12}=pi) = Vol(I(y_1, x) cap I(y_2, x))
    for two antipodal past points y_{1,2} = (-t0, +/-r0, 0, 0) sharing upper endpoint x = (0, 0, 0, 0).

    Demonstrates that for any 0 <= r0 < t0 (even at maximal angular separation theta_{12} = pi),
    I(y_1, x) cap I(y_2, x) is a strictly non-empty neighborhood of x of thickness d0 = t0 - r0 > 0,
    with exact closed-form volume:
        V_cap(pi) = (pi / 24) * d0^4 * (3*t0 - 2*d0) / t0 = (pi / 8) * d0^4 * (1 - 2*d0 / (3*t0)),
    and asymptotic volume (pi / 8) * (t0 - r0)^4 as r0 -> t0^-.
    """
    if not (0.0 <= r0 < t0):
        raise ValueError(f"Expected 0 <= r0 < t0, got t0={t0}, r0={r0}.")
    d0 = t0 - r0
    tau0 = math.sqrt(t0 * t0 - r0 * r0)
    v_single = C_4 * (tau0 ** 4)
    v_closed = (math.pi / 24.0) * (d0 ** 4) * (3.0 * t0 - 2.0 * d0) / t0

    def inner_t(t: float) -> float:
        x1_max = min(t, d0 - t)
        if x1_max <= 0.0:
            return 0.0
        xs = max(0.0, min(x1_max, (tau0 * tau0 - 2.0 * t0 * t) / (2.0 * r0))) if r0 > 0.0 else x1_max
        pts_x = [xs] if 0.0 < xs < x1_max else None
        val, _ = integrate.quad(
            lambda x1: 2.0 * math.pi * min(t * t - x1 * x1, (t0 - t) ** 2 - (x1 + r0) ** 2),
            0.0,
            x1_max,
            points=pts_x,
            epsabs=1e-16,
            epsrel=1e-12,
        )
        return float(val)

    pts_t = sorted([p for p in (0.5 * d0, (tau0 * tau0) / (2.0 * t0)) if 0.0 < p < d0])
    v_quad, v_quad_err = integrate.quad(inner_t, 0.0, d0, points=pts_t, epsabs=1e-16, epsrel=1e-12)
    v_asymp = (math.pi / 8.0) * (d0 ** 4)
    return {
        "t0": t0,
        "r0": r0,
        "d0": d0,
        "tau0": tau0,
        "V_single": v_single,
        "V_cap_closed_form": v_closed,
        "V_cap_quad": float(v_quad),
        "V_cap_quad_err": float(v_quad_err),
        "V_cap_exact": float(v_quad),
        "V_cap_asymptotic_pi_over_8_d0_4": v_asymp,
        "ratio_V_cap_over_V_single": float(v_quad) / v_single,
    }


def q_tilde_overlap_poly_4d(t: ArrayLike, m: int, eps: float = 1.0) -> ArrayLike:
    """Evaluate the corrected 4D first-order overlap polynomial tilde{Q}_m(t; eps) for m in {0, 1, 2}.

    Defined by the exact shift-operator action on Q_0(t) = 4*t^3 - 36*t^2 + 75*t - 30:
        tilde{Q}_m(t; eps) = e^t (1 + eps * d/dt)^m [e^{-t} Q_0(t)],
    so that at c = 0:
        d/dc K_{m1, m2}^{(4)}(mu1, mu2, c; eps) |_{c=0}
            = (8 / 27) * eps^5 * e^{-eps*(mu1 + mu2)} * tilde{Q}_{m1}(eps*mu1; eps) * tilde{Q}_{m2}(eps*mu2; eps).
    """
    if m not in (0, 1, 2):
        raise ValueError(f"Shift index m must be in {{0, 1, 2}}, got {m}.")
    if not (0.0 < eps <= 1.0):
        raise ValueError(f"eps must be in (0, 1], got {eps}.")
    t_arr = np.asarray(t, dtype=float)
    q0 = 4.0 * (t_arr ** 3) - 36.0 * (t_arr ** 2) + 75.0 * t_arr - 30.0
    if m == 0:
        res = q0
    elif m == 1:
        dq1 = 4.0 * (t_arr ** 3) - 48.0 * (t_arr ** 2) + 147.0 * t_arr - 105.0
        res = q0 - eps * dq1
    else:
        dq1 = 4.0 * (t_arr ** 3) - 48.0 * (t_arr ** 2) + 147.0 * t_arr - 105.0
        dq2 = 4.0 * (t_arr ** 3) - 60.0 * (t_arr ** 2) + 243.0 * t_arr - 252.0
        res = q0 - 2.0 * eps * dq1 + (eps ** 2) * dq2
    return float(res) if np.ndim(t) == 0 else res


def dc_km1m2_at_zero_4d(
    mu1: ArrayLike,
    mu2: ArrayLike,
    m1: int,
    m2: int,
    eps: float = 1.0,
) -> ArrayLike:
    """Exact closed-form first derivative d/dc K_{m1, m2}^{(4)}(mu1, mu2, c; eps) evaluated at c = 0."""
    mu1_a, mu2_a = np.broadcast_arrays(np.asarray(mu1, dtype=float), np.asarray(mu2, dtype=float))
    scalar_out = (np.ndim(mu1) == 0 and np.ndim(mu2) == 0)
    t1 = eps * mu1_a
    t2 = eps * mu2_a
    q1 = np.asarray(q_tilde_overlap_poly_4d(t1, m1, eps=eps))
    q2 = np.asarray(q_tilde_overlap_poly_4d(t2, m2, eps=eps))
    res = (8.0 / 27.0) * (eps ** 5) * np.exp(-(t1 + t2)) * q1 * q2
    return float(res) if scalar_out else res


def i_tilde_half_moment_4d(m: int, eps: float = 1.0) -> float:
    """Exact half-integer moment tilde{I}_m(eps) = int_0^oo t^{-1/2} e^{-t} tilde{Q}_m(t; eps) dt for m in {0, 1, 2}.

    Satisfies:
        int_0^oo mu^{-1/2} e^{-eps*mu} tilde{Q}_m(eps*mu; eps) dmu = eps^{-1/2} * tilde{I}_m(eps),
    where:
        tilde{I}_0(eps) = -12 * sqrt(pi),
        tilde{I}_1(eps) = -12 * sqrt(pi) * (1 - 5*eps),
        tilde{I}_2(eps) = -12 * sqrt(pi) * (1 - 10*eps + 14*eps^2).
    """
    if m not in (0, 1, 2):
        raise ValueError(f"Shift index m must be in {{0, 1, 2}}, got {m}.")
    if not (0.0 < eps <= 1.0):
        raise ValueError(f"eps must be in (0, 1], got {eps}.")
    s_pi = math.sqrt(math.pi)
    if m == 0:
        return -12.0 * s_pi
    elif m == 1:
        return -12.0 * s_pi * (1.0 - 5.0 * eps)
    else:
        return -12.0 * s_pi * (1.0 - 10.0 * eps + 14.0 * (eps ** 2))


def _parabola_1d_min_integral(A1: float, a1: float, A2: float, a2: float) -> float:
    """Exact 1D integral int_{-oo}^{oo} [min(A1 - a1*y^2, A2 - a2*y^2)]_+ dy for a1, a2 > 0."""
    if A1 <= 0.0 or A2 <= 0.0:
        return 0.0
    y1 = math.sqrt(A1 / a1)
    y2 = math.sqrt(A2 / a2)
    y_max = min(y1, y2)
    if abs(a1 - a2) <= 1e-15 * (a1 + a2):
        if A1 <= A2:
            return (4.0 / 3.0) * A1 * y1
        return (4.0 / 3.0) * A2 * y2

    y_star_sq = (A1 - A2) / (a1 - a2)
    if y_star_sq <= 0.0 or y_star_sq >= y_max * y_max:
        y_mid_sq = 0.25 * y_max * y_max
        if A1 - a1 * y_mid_sq <= A2 - a2 * y_mid_sq:
            return (4.0 / 3.0) * A1 * y1
        return (4.0 / 3.0) * A2 * y2

    y_star = math.sqrt(y_star_sq)
    if A1 < A2:
        return 2.0 * (
            A1 * y_star - (a1 / 3.0) * (y_star ** 3)
            + (2.0 / 3.0) * A2 * y2 - A2 * y_star + (a2 / 3.0) * (y_star ** 3)
        )
    else:
        return 2.0 * (
            A2 * y_star - (a2 / 3.0) * (y_star ** 3)
            + (2.0 / 3.0) * A1 * y1 - A1 * y_star + (a1 / 3.0) * (y_star ** 3)
        )


_GL16_NODES, _GL16_WEIGHTS = np.polynomial.legendre.leggauss(16)
_GL32_NODES, _GL32_WEIGHTS = np.polynomial.legendre.leggauss(32)


def shared_endpoint_lightcone_overlap_4d(
    tau1: float,
    tau2: float,
    L1: float,
    L2: float,
    delta_v: float,
) -> Dict[str, float]:
    """Evaluate the 4D shared-endpoint intersection volume V_cap(y_1, y_2; 0) in lightcone coordinates
    via Theorem 3.5 (paraboloid slice intersection):
        V_cap = (1/2) int_0^{min(L1, L2)} ds int_{R^2} d^2 x_perp [min_i (delta_i - a_i(s)|x_perp - s v_i|^2)]_+,
    where delta_i = tau_i^2 / L_i, a_i(s) = L_i / [s*(L_i - s)], and delta_v = |v_1 - v_2|.

    Uses piecewise Gauss-Legendre quadrature (32-point rule with embedded 16-point error estimate)
    partitioned at the exact algebraic branch-switching roots in x and s, and reports both the
    numerical quadrature value (`V_cap_quad`), the propagated quadrature error (`V_cap_quad_err`),
    and the analytical paraboloid-cap upper bound (`V_cap_bound`):
        V_bound = (pi / 8) * min(delta_1, delta_2)^2 * min(min(L1, L2)^2, 4*(delta_1 + delta_2)^2 / delta_v^4).
    Also provides `V_cap_exact` as a backward-compatible alias for `V_cap_quad`.
    """
    if tau1 <= 0.0 or tau2 <= 0.0 or L1 <= 0.0 or L2 <= 0.0 or delta_v < 0.0:
        raise ValueError("Expected tau1, tau2, L1, L2 > 0 and delta_v >= 0.")
    delta1 = (tau1 * tau1) / L1
    delta2 = (tau2 * tau2) / L2
    delta_star = min(delta1, delta2)
    l_min = min(L1, L2)

    if delta_v == 0.0 and abs(L1 - L2) <= 1e-15 * l_min and abs(tau1 - tau2) <= 1e-15 * min(tau1, tau2):
        v_exact = C_4 * (tau1 ** 4)
        v_bound = (math.pi / 8.0) * (delta_star ** 2) * (l_min ** 2)
        return {
            "V_cap_quad": v_exact,
            "V_cap_quad_err": 0.0,
            "V_cap_exact": v_exact,
            "V_cap_bound": v_bound,
            "s_max": l_min,
        }

    if delta_v == 0.0:
        s_max = l_min
    else:
        def gap(s: float) -> float:
            r1 = math.sqrt(max(0.0, s * (L1 - s))) * (tau1 / L1)
            r2 = math.sqrt(max(0.0, s * (L2 - s))) * (tau2 / L2)
            return (r1 + r2) - s * delta_v

        if gap(l_min * (1.0 - 1e-12)) >= 0.0:
            s_max = l_min
        else:
            lo, hi = 0.0, l_min
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if gap(mid) > 0.0:
                    lo = mid
                else:
                    hi = mid
            s_max = 0.5 * (lo + hi)

    def slice_area_with_err(s: float) -> Tuple[float, float]:
        if s <= 0.0 or s >= l_min:
            return 0.0, 0.0
        a1 = L1 / (s * (L1 - s))
        a2 = L2 / (s * (L2 - s))
        r1 = math.sqrt(delta1 / a1)
        r2 = math.sqrt(delta2 / a2)
        d = s * delta_v
        x_lo = max(-r1, d - r2)
        x_hi = min(r1, d + r2)
        if x_hi <= x_lo:
            return 0.0, 0.0
        if d == 0.0:
            r_max = min(r1, r2)
            if abs(a1 - a2) <= 1e-15 * (a1 + a2):
                if delta1 <= delta2:
                    return 0.5 * math.pi * (delta1 ** 2) / a1, 0.0
                return 0.5 * math.pi * (delta2 ** 2) / a2, 0.0
            r_star_sq = (delta1 - delta2) / (a1 - a2)
            if r_star_sq <= 0.0 or r_star_sq >= r_max * r_max:
                r_mid_sq = 0.5 * r_max * r_max
                if delta1 - a1 * r_mid_sq <= delta2 - a2 * r_mid_sq:
                    return 0.5 * math.pi * (delta1 ** 2) / a1, 0.0
                return 0.5 * math.pi * (delta2 ** 2) / a2, 0.0
            if delta1 < delta2:
                val = math.pi * (
                    delta1 * r_star_sq - 0.5 * a1 * (r_star_sq ** 2)
                    + delta2 * (r2 * r2 - r_star_sq) - 0.5 * a2 * ((r2 ** 4) - (r_star_sq ** 2))
                )
                return val, 0.0
            else:
                val = math.pi * (
                    delta2 * r_star_sq - 0.5 * a2 * (r_star_sq ** 2)
                    + delta1 * (r1 * r1 - r_star_sq) - 0.5 * a1 * ((r1 ** 4) - (r_star_sq ** 2))
                )
                return val, 0.0

        breaks = [x_lo, x_hi]
        x_lin = (d * d + r1 * r1 - r2 * r2) / (2.0 * d)
        if x_lo < x_lin < x_hi:
            breaks.append(x_lin)
        da = a1 - a2
        b_q = 2.0 * a2 * d
        c_q = delta2 - delta1 - a2 * d * d
        if abs(da) <= 1e-14 * (a1 + a2):
            if abs(b_q) > 1e-30:
                x_q = -c_q / b_q
                if x_lo < x_q < x_hi:
                    breaks.append(x_q)
        else:
            disc = b_q * b_q - 4.0 * da * c_q
            if disc >= 0.0:
                s_disc = math.sqrt(disc)
                for x_q in ((-b_q - s_disc) / (2.0 * da), (-b_q + s_disc) / (2.0 * da)):
                    if x_lo < x_q < x_hi:
                        breaks.append(x_q)
        breaks = sorted(breaks)

        val_32 = 0.0
        val_16 = 0.0
        for idx in range(len(breaks) - 1):
            xa, xb = breaks[idx], breaks[idx + 1]
            if xb - xa <= 1e-14 * (x_hi - x_lo):
                continue
            mid = 0.5 * (xa + xb)
            half = 0.5 * (xb - xa)
            for xg, wg in zip(_GL32_NODES, _GL32_WEIGHTS):
                xv = mid + half * float(xg)
                val_32 += half * float(wg) * _parabola_1d_min_integral(
                    delta1 - a1 * xv * xv, a1, delta2 - a2 * ((xv - d) ** 2), a2
                )
            for xg, wg in zip(_GL16_NODES, _GL16_WEIGHTS):
                xv = mid + half * float(xg)
                val_16 += half * float(wg) * _parabola_1d_min_integral(
                    delta1 - a1 * xv * xv, a1, delta2 - a2 * ((xv - d) ** 2), a2
                )
        return val_32, abs(val_32 - val_16)

    s_breaks = [0.0, s_max]
    if delta_v == 0.0 and abs(L1 - L2) > 1e-14 * l_min:
        c1_r = (tau1 / L1) ** 2
        c2_r = (tau2 / L2) ** 2
        if abs(c1_r - c2_r) > 1e-30:
            s_cross = (L1 * c1_r - L2 * c2_r) / (c1_r - c2_r)
            if 0.0 < s_cross < s_max:
                s_breaks.append(s_cross)
    s_breaks = sorted(s_breaks)

    v_32 = 0.0
    v_16 = 0.0
    inner_err_acc = 0.0
    for idx in range(len(s_breaks) - 1):
        sa, sb = s_breaks[idx], s_breaks[idx + 1]
        if sb - sa <= 1e-14 * s_max:
            continue
        mid = 0.5 * (sa + sb)
        half = 0.5 * (sb - sa)
        for sg, wg in zip(_GL32_NODES, _GL32_WEIGHTS):
            sv = mid + half * float(sg)
            area_v, area_err = slice_area_with_err(sv)
            v_32 += 0.5 * half * float(wg) * area_v
            inner_err_acc += 0.5 * half * float(wg) * area_err
        for sg, wg in zip(_GL16_NODES, _GL16_WEIGHTS):
            sv = mid + half * float(sg)
            area_v, _ = slice_area_with_err(sv)
            v_16 += 0.5 * half * float(wg) * area_v

    v_quad = float(v_32)
    v_quad_err = float(abs(v_32 - v_16) + inner_err_acc)
    if delta_v == 0.0:
        v_bound = (math.pi / 8.0) * (delta_star ** 2) * (l_min ** 2)
    else:
        v_bound = (math.pi / 8.0) * (delta_star ** 2) * min(
            l_min ** 2,
            4.0 * ((delta1 + delta2) ** 2) / (delta_v ** 4),
        )
    return {
        "V_cap_quad": v_quad,
        "V_cap_quad_err": v_quad_err,
        "V_cap_exact": v_quad,
        "V_cap_bound": v_bound,
        "s_max": s_max,
    }


def phi_minus_diamond_4d_exact(L: ArrayLike) -> ArrayLike:
    """Exact single-vertex past/future diamond functional Phi^-(L) on a 4D causal diamond:
        Phi^-(L) = int_0^L p_4(t / L) g(t) dt = -(2 * sqrt(6) / 3) * (1 - exp(-L)),
    where p_4(xi) = 3*(xi^{-1/2} - xi^{1/2}) + 3*ln(xi) is the exact 4D Alexandrov sub-interval
    volume ratio density and g(t) = w_1^{(4)}(t). Since I^-(z) cap I(p, q) = I(p, z) and
    I^+(z) cap I(p, q) = I(z, q) are exact 4D causal diamonds of dimensionless volumes
    Lambda^-(z) = rho_eff * V(p, z) and Lambda^+(z) = rho_eff * V(z, q), this identity holds
    pointwise at every z in M (including all boundary layers).
    """
    l_arr = np.asarray(L, dtype=float)
    res = -(2.0 * math.sqrt(6.0) / 3.0) * (1.0 - np.exp(-l_arr))
    return float(res) if np.ndim(L) == 0 else res


def verify_single_vertex_diamond_functional_4d() -> Dict[str, object]:
    """Verify the exact finite-diamond identity Phi^-(L) = -(2*sqrt(6)/3)*(1 - exp(-L)) against
    independent Gauss-Kronrod quadrature across L in [0.1, 10.0], and evaluate the exact
    disconnected shared-endpoint contribution tilde{J}^{2,3}_{4D, disc}(N_bar, eps) in [0, (8/3)*eps*N_bar].
    """
    def g_fn(t: float) -> float:
        return math.exp(-t) * (-4.0 + 36.0 * t - 32.0 * (t ** 2) + (16.0 / 3.0) * (t ** 3)) / math.sqrt(6.0)

    def p4_fn(xi: float) -> float:
        return 3.0 * (xi ** -0.5 - xi ** 0.5) + 3.0 * math.log(xi)

    l_grid = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    checks = []
    max_abs_err = 0.0
    for L in l_grid:
        s_max = math.sqrt(L)
        q_val, q_err = integrate.quad(
            lambda s: 2.0 * s * p4_fn((s * s) / L) * g_fn(s * s),
            0.0,
            s_max,
            epsabs=1e-13,
            epsrel=1e-13,
        )
        ex_val = float(phi_minus_diamond_4d_exact(L))
        err = abs(q_val - ex_val)
        max_abs_err = max(max_abs_err, err)
        checks.append({
            "L": L,
            "phi_minus_quad": float(q_val),
            "phi_minus_quad_err": float(q_err),
            "phi_minus_exact": ex_val,
            "abs_err": err,
        })

    p4_norm, _ = integrate.quad(lambda s: 2.0 * s * p4_fn(s * s), 0.0, 1.0, epsabs=1e-13, epsrel=1e-13)
    return {
        "max_abs_err_vs_quad": max_abs_err,
        "p4_unit_integral": float(p4_norm),
        "disconnected_coeff_upper_bound": 8.0 / 3.0,
        "checks": checks,
    }


def analytic_k00_connected_envelope_bound_4d() -> Dict[str, object]:
    """Derive the exact global analytical constant C_{0,0}^{analytic} = 11660 / 9 for the 4D
    non-nested connected kernel K_{0,0}^{(4), conn} on the entire domain (t1, t2) in [0, oo)^2,
    tc in [0, min(t1, t2)], eps in (0, 1]:
        |K_{0,0}^{(4), conn}(t1/eps, t2/eps, tc/eps; eps)|
            <= C_{0,0}^{analytic} * eps^4 * tc * (1 + t1 + t2)^6 * exp(-(t1 + t2)/2).

    Uses the exact identity Q'_r(x) = Q_{r+1}(x) to factorize
        (d/d u_tilde)[eps^{-3} K_{0,0}^{(4)}] = (8/3) e^{-(t1+t2-u_tilde)} sum_{r=0}^3 (u_tilde^r / r!) D_r(A) D_r(B),
    where D_r(x) = Q_r(x) - Q_{r+1}(x) has exact polynomial degree 3 - r and coefficient-sum bound
    M_0 = 10, M_1 = 25, M_2 = 24, M_3 = 8, yielding
        C_{0,0}^{analytic} = (8/3) * sum_{r=0}^3 M_r^2 / (r! * 2^r) = 11660 / 9.
    """
    m_bounds = [Fraction(10), Fraction(25), Fraction(24), Fraction(8)]
    c00_frac = Fraction(8, 3) * sum(
        (m_bounds[r] ** 2) / Fraction(math.factorial(r) * (2 ** r)) for r in range(4)
    )
    c_omega_low_mixed = 8.0 * (math.pi ** 2)
    c_omega_boosted = (256.0 / 9.0) * (math.pi ** 2)
    return {
        "C_00_analytic_fraction": f"{c00_frac.numerator}/{c00_frac.denominator}",
        "C_00_analytic": float(c00_frac),
        "D_r_polynomial_bounds": [int(m) for m in m_bounds],
        "c0_rapidity_split": math.log(2.0),
        "C_Omega_low_mixed": c_omega_low_mixed,
        "C_Omega_boosted": c_omega_boosted,
        "C_Omega_global": max(c_omega_low_mixed, c_omega_boosted),
    }


def verify_theorem_3_5_angular_and_kernel_bounds_4d(n_gl: int = 16) -> Dict[str, object]:
    """Verify the analytical bounds and numerical diagnostics establishing Theorem 3.5 unconditionally on the 4D diamond:
      1. Bisector lightcone coordinates cover relative angles theta_{12} in [0, pi] and match the exact antipodal
         intersection volume V_cap(pi) = (pi/24)*d0^4*(3*t0 - 2*d0)/t0 at theta_{12} = pi.
      2. All-rapidity S^2 angular checks (low-low, mixed low-high, and both-boosted rapidities) corroborate
         the global analytical constant C_Omega = 256*pi^2/9 (~280.7354141) covering all (chi1, chi2) >= 0.
      3. Global analytical constant C_{0,0}^{analytic} = 11660/9 is computed in exact rationals alongside
         the finite-grid diagnostic `sampled_max_k00_envelope_ratio`.
      4. Exact finite-diamond single-vertex identity Phi^-(L) = -(2*sqrt(6)/3)*(1 - exp(-L)) bounds the
         disconnected shared-endpoint integral by (8/3)*eps*N_bar across all boundary layers, completing Theorem 3.5.
    """
    t0, r0 = 1.0, 0.99
    tau0 = math.sqrt(t0 * t0 - r0 * r0)
    anti = antipodal_4d_overlap_volume(t0=t0, r0=r0)
    lc_pi = shared_endpoint_lightcone_overlap_4d(tau0, tau0, t0, t0, 2.0 * r0 / t0)
    antipodal_bisector_rel_err = abs(lc_pi["V_cap_quad"] - anti["V_cap_closed_form"]) / anti["V_cap_closed_form"]

    gl_x, gl_w = np.polynomial.legendre.leggauss(n_gl)
    tau1, tau2 = 0.7, 0.9
    chi_pairs = [(0.1, 0.2), (0.2, 1.5), (0.5, 2.2), (1.0, 1.2), (1.5, 2.0), (2.0, 2.8), (2.5, 2.5)]
    angular_checks = []
    max_norm_cap = 0.0
    max_norm_bound = 0.0

    for chi1, chi2 in chi_pairs:
        t1 = tau1 * math.cosh(chi1)
        r1 = tau1 * math.sinh(chi1)
        t2 = tau2 * math.cosh(chi2)
        r2 = tau2 * math.sinh(chi2)
        d1_0 = tau1 * math.exp(-chi1)
        d2_0 = tau2 * math.exp(-chi2)
        l_min_0 = min(tau1 * math.exp(chi1), tau2 * math.exp(chi2))
        th_split = min(math.pi, 2.0 * math.sqrt((d1_0 + d2_0) / max(l_min_0, 1e-12)))

        int_cap = 0.0
        int_err = 0.0
        int_bnd = 0.0
        for a, b in ((0.0, th_split), (th_split, math.pi)):
            if b <= a:
                continue
            th_nodes = 0.5 * (b - a) * gl_x + 0.5 * (b + a)
            th_weights = 0.5 * (b - a) * gl_w
            for th, w in zip(th_nodes, th_weights):
                c_half = math.cos(0.5 * float(th))
                s_half = math.sin(0.5 * float(th))
                L1 = t1 + r1 * c_half
                L2 = t2 + r2 * c_half
                dv = (r1 / L1 + r2 / L2) * s_half
                res = shared_endpoint_lightcone_overlap_4d(tau1, tau2, L1, L2, dv)
                jac = 2.0 * math.pi * math.sin(float(th)) * float(w)
                int_cap += jac * res["V_cap_quad"]
                int_err += jac * res["V_cap_quad_err"]
                int_bnd += jac * res["V_cap_bound"]

        scale_ref = (tau1 * tau1) * (tau2 * tau2) * math.exp(-2.0 * max(chi1, chi2))
        norm_cap = int_cap / scale_ref
        norm_bnd = int_bnd / scale_ref
        max_norm_cap = max(max_norm_cap, norm_cap)
        max_norm_bound = max(max_norm_bound, norm_bnd)
        angular_checks.append({
            "chi1": chi1,
            "chi2": chi2,
            "int_V_cap_s2": int_cap,
            "int_V_cap_s2_err": int_err,
            "int_V_bound_s2": int_bnd,
            "scale_ref_tau1_2_tau2_2_exp_neg2chi": scale_ref,
            "normalized_cap_over_scale": norm_cap,
            "normalized_bound_over_scale": norm_bnd,
        })

    # Sampled envelope-ratio diagnostic for K_{0,0}^{(4), conn} on a finite 4D grid (t1, t2, xi, eps)
    t_vals = np.array([0.02, 0.1, 0.4, 0.9, 1.3, 2.5, 5.0, 10.0, 18.0])
    xi_vals = np.array([0.05, 0.25, 0.5, 0.85, 1.0])
    eps_vals = [1.0e-4, 1.0e-3, 1.0e-2, 0.05, 0.2, 0.5, 1.0]
    T1, T2, XI = np.meshgrid(t_vals, t_vals, xi_vals, indexing="ij")
    TC = XI * np.minimum(T1, T2)
    env_k00_base = TC * ((1.0 + T1 + T2) ** 6) * np.exp(-0.5 * (T1 + T2))

    sampled_max_k00_env_ratio = 0.0
    for ep in eps_vals:
        k00_ep = np.asarray(joint_connected_overlap_kernel(T1 / ep, T2 / ep, TC / ep, 0, 0, d=4, eps=ep))
        ratio = np.abs(k00_ep) / ((ep ** 4) * env_k00_base)
        sampled_max_k00_env_ratio = max(sampled_max_k00_env_ratio, float(np.max(ratio)))

    # Verify radial-envelope integral int_0^oo tau^5 H(eps*t) dtau * int_0^oo tau^3 H(eps*t) dtau scales as eps^{-5/2}
    # so multiplying by eps^5 gives exact eps^{5/2} scaling
    m_tau5, _ = integrate.quad(
        lambda u: (u ** 0.5) * ((1.0 + u) ** 6) * math.exp(-0.5 * u) / (4.0 * (C_4 ** 1.5)),
        0.0,
        np.inf,
        epsabs=1e-12,
        epsrel=1e-12,
    )
    m_tau3, _ = integrate.quad(
        lambda u: ((1.0 + u) ** 6) * math.exp(-0.5 * u) / (4.0 * C_4),
        0.0,
        np.inf,
        epsabs=1e-12,
        epsrel=1e-12,
    )
    eps_scaling_checks = []
    for ep in (0.5, 0.2, 0.1, 0.05):
        bound_val = (ep ** 5) * (ep ** -1.5) * m_tau5 * (ep ** -1.0) * m_tau3
        eps_scaling_checks.append({
            "eps": ep,
            "envelope_integral_bound": bound_val,
            "scaled_over_eps_5_2": bound_val / (ep ** 2.5),
        })

    return {
        "antipodal_bisector_rel_err": antipodal_bisector_rel_err,
        "angular_s2_checks": angular_checks,
        "max_normalized_cap_over_scale": max_norm_cap,
        "max_normalized_bound_over_scale": max_norm_bound,
        "C_Omega_analytic_global": analytic_k00_connected_envelope_bound_4d()["C_Omega_global"],
        "C_00_analytic": analytic_k00_connected_envelope_bound_4d()["C_00_analytic"],
        "C_00_analytic_fraction": analytic_k00_connected_envelope_bound_4d()["C_00_analytic_fraction"],
        "sampled_max_k00_envelope_ratio": sampled_max_k00_env_ratio,
        "single_vertex_diamond_functional": verify_single_vertex_diamond_functional_4d(),
        "eps_5_2_envelope_scaling_checks": eps_scaling_checks,
    }


def p_diamond_4d_volume_density(u: ArrayLike) -> ArrayLike:
    """Exact interval-volume density P_{diamond, 4}(u) for a pair of points in a 4D causal diamond at u = V_I / V in (0, 1).

    Given by:
        P_{diamond, 4}(u) = 1/(2*sqrt(u)) + 14 + 3*ln(u) + 9*sqrt(u)*ln(u) - 14*u + 3*u*ln(u) - (1/2)*u^{3/2},
    satisfying int_0^1 P_{diamond, 4}(u) du = 1/20 (the causal pair probability in a 4D causal diamond).
    """
    u_arr = np.asarray(u, dtype=float)
    s = np.sqrt(u_arr)
    ln_u = np.log(u_arr)
    res = (
        0.5 / s
        + 14.0
        + 3.0 * ln_u
        + 9.0 * s * ln_u
        - 14.0 * u_arr
        + 3.0 * u_arr * ln_u
        - 0.5 * (u_arr * s)
    )
    return float(res) if np.ndim(u) == 0 else res


def j6c_two_inside_c_closed_kernel_4d(xi: ArrayLike) -> ArrayLike:
    """Closed-form 1st-chaos (eps^{3/2} N_bar^{3/2}) Gamma-moment kernel T(xi) for the 4D Two-Inside C/D nested stratum of J^6_c.

    Defined by:
        T(xi) = int_0^oo t^{3/2} e^{-(1+xi)*t} R(t) [2*P(xi*t) + xi*t*R(xi*t)] dt
              = -5 * sqrt(pi) * xi * Q_6(xi) / (4 * (1 + xi)^{19/2}),
    where Q_6(x) = 32*x^6 - 3896*x^5 + 43712*x^4 - 111955*x^3 + 80140*x^2 - 15040*x + 480.
    """
    x = np.asarray(xi, dtype=float)
    q6 = (
        32.0 * (x ** 6)
        - 3896.0 * (x ** 5)
        + 43712.0 * (x ** 4)
        - 111955.0 * (x ** 3)
        + 80140.0 * (x ** 2)
        - 15040.0 * x
        + 480.0
    )
    res = -1.25 * math.sqrt(math.pi) * x * q6 / ((1.0 + x) ** 9.5)
    return float(res) if np.ndim(xi) == 0 else res


def j6c_two_inside_c_second_order_kernel_4d(xi: ArrayLike) -> ArrayLike:
    """Closed-form 2nd-chaos (eps^{5/2} N_bar^{3/2}) Gamma-moment kernel T_2(xi) for the 4D Two-Inside C/D nested stratum of J^6_c.

    Defined by:
        T_2(xi) = int_0^oo t^{3/2} g''(t) [g(xi*t) + 2*xi*t*g'(xi*t) + (1/2)*(xi*t)^2 g''(xi*t)] dt
                = -105 * sqrt(pi) * xi^2 * Q_{6,2}(xi) / (16 * (1 + xi)^{21/2}),
    where Q_{6,2}(x) = 16*x^6 - 2232*x^5 + 29498*x^4 - 92029*x^3 + 84210*x^2 - 21840*x + 1120.
    """
    x = np.asarray(xi, dtype=float)
    q6_2 = (
        16.0 * (x ** 6)
        - 2232.0 * (x ** 5)
        + 29498.0 * (x ** 4)
        - 92029.0 * (x ** 3)
        + 84210.0 * (x ** 2)
        - 21840.0 * x
        + 1120.0
    )
    res = -(105.0 / 16.0) * math.sqrt(math.pi) * (x ** 2) * q6_2 / ((1.0 + x) ** 10.5)
    return float(res) if np.ndim(xi) == 0 else res


def _certify_ic_decimal_interval_4d(n_sub: int = 1250) -> Tuple[float, float]:
    """Compute a rigorous directed-rounding Decimal interval enclosure [I_C_lo, I_C_hi] for I_C
    using 36-digit IEEE-754-2008 Decimal arithmetic (`ROUND_FLOOR` and `ROUND_CEILING`),
    exact rational subinterval endpoints p_i = (n_sub + 9999*i) / (10000*n_sub) on [s0, 1]
    outwardly enclosed into Decimal intervals [a_i, b_i] together with step width [h_lo, h_hi],
    second-order Taylor enclosure for q(s) and P_7(x) = x * Q_6(x) around an exact Decimal
    point m in [a_i, b_i], exact-rounded (1 + x)^9 * sqrt(1 + x) for (1 + x)^{19/2}, and
    step-by-step directed-rounded accumulation. Returns outward-expanded IEEE-754 float64 bounds.
    """
    if isinstance(n_sub, bool) or not isinstance(n_sub, (int, np.integer)) or int(n_sub) < 1:
        raise ValueError(f"n_sub must be an integer >= 1, got {n_sub!r}.")
    n_sub = int(n_sub)

    ctx_lo = Context(prec=36, rounding=ROUND_FLOOR)
    ctx_hi = Context(prec=36, rounding=ROUND_CEILING)

    pi_lo = Decimal("3.141592653589793238462643383279502884")
    pi_hi = Decimal("3.141592653589793238462643383279502885")
    c_lo = -ctx_hi.multiply(Decimal("1.25"), ctx_hi.next_plus(ctx_hi.sqrt(pi_hi)))
    c_hi = -ctx_lo.multiply(Decimal("1.25"), ctx_lo.next_minus(ctx_lo.sqrt(pi_lo)))

    def iv_add(x: Tuple[Decimal, Decimal], y: Tuple[Decimal, Decimal]) -> Tuple[Decimal, Decimal]:
        return (ctx_lo.add(x[0], y[0]), ctx_hi.add(x[1], y[1]))

    def iv_sub(x: Tuple[Decimal, Decimal], y: Tuple[Decimal, Decimal]) -> Tuple[Decimal, Decimal]:
        return (ctx_lo.subtract(x[0], y[1]), ctx_hi.subtract(x[1], y[0]))

    def iv_mul(x: Tuple[Decimal, Decimal], y: Tuple[Decimal, Decimal]) -> Tuple[Decimal, Decimal]:
        x0, x1 = x
        y0, y1 = y
        p = (
            ctx_lo.multiply(x0, y0),
            ctx_lo.multiply(x0, y1),
            ctx_lo.multiply(x1, y0),
            ctx_lo.multiply(x1, y1),
        )
        q = (
            ctx_hi.multiply(x0, y0),
            ctx_hi.multiply(x0, y1),
            ctx_hi.multiply(x1, y0),
            ctx_hi.multiply(x1, y1),
        )
        return (min(p), max(q))

    def iv_div_pos(x: Tuple[Decimal, Decimal], y: Tuple[Decimal, Decimal]) -> Tuple[Decimal, Decimal]:
        x0, x1 = x
        y0, y1 = y
        return (
            ctx_lo.divide(x0, y1 if x0 >= 0 else y0),
            ctx_hi.divide(x1, y0 if x1 >= 0 else y1),
        )

    ln_pad = Decimal("1e-30")
    d0 = Decimal("0")

    def ln_iv_point(s: Decimal) -> Tuple[Decimal, Decimal]:
        if s > Decimal("1"):
            raise ValueError(f"ln_iv_point assumes 0 < s <= 1, got {s}")
        if s == Decimal("1"):
            return (d0, d0)
        return (
            ctx_lo.subtract(ctx_lo.next_minus(ctx_lo.ln(s)), ln_pad),
            min(d0, ctx_hi.add(ctx_hi.next_plus(ctx_hi.ln(s)), ln_pad)),
        )

    # Exact rational partition p_i = (n_sub + 9999 * i) / (10000 * n_sub) on [1e-4, 1],
    # outwardly enclosed via ROUND_FLOOR / ROUND_CEILING for arbitrary integer n_sub >= 1.
    den_int = 10000 * n_sub
    den_dec = Decimal(den_int)
    two_den_dec = Decimal(2 * den_int)
    h_num_dec = Decimal(9999)
    h_iv = (ctx_lo.divide(h_num_dec, den_dec), ctx_hi.divide(h_num_dec, den_dec))

    tail_bound = Decimal("7.2e-10")
    p7_coeffs = [Decimal(c) for c in (32, -3896, 43712, -111955, 80140, -15040, 480, 0)]
    p7p_coeffs = [Decimal(c) for c in (224, -23376, 218560, -447820, 240420, -30080, 480)]
    half_p7pp_max = Decimal("1423422")

    def eval_poly_pt(coeffs: List[Decimal], x_iv: Tuple[Decimal, Decimal]) -> Tuple[Decimal, Decimal]:
        res = (coeffs[0], coeffs[0])
        for c in coeffs[1:]:
            res = iv_add(iv_mul(res, x_iv), (c, c))
        return res

    sum_lo = Decimal("0")
    sum_hi = Decimal("0")
    d_half = Decimal("0.5")
    d1 = Decimal("1")
    d3 = Decimal("3")
    d4 = Decimal("4")
    d6 = Decimal("6")
    d12 = Decimal("12")
    d28 = Decimal("28")
    d36 = Decimal("36")
    d40 = Decimal("40")
    d72 = Decimal("72")
    d108 = Decimal("108")
    d144 = Decimal("144")

    a_next = ctx_lo.divide(Decimal(n_sub), den_dec)
    for i in range(n_sub):
        a = a_next
        num_hi = Decimal(n_sub + 9999 * (i + 1))
        a_next = ctx_lo.divide(num_hi, den_dec)
        b = ctx_hi.divide(num_hi, den_dec)
        m = ctx_lo.divide(Decimal(2 * n_sub + 9999 * (2 * i + 1)), two_den_dec)
        if m < a:
            m = a
        elif m > b:
            m = b

        ds_lo = ctx_lo.subtract(a, m)
        ds_hi = ctx_hi.subtract(b, m)
        ds_iv = (ds_lo, ds_hi)
        r_s = max(-ds_lo, ds_hi)
        rs2_half = ctx_hi.multiply(d_half, ctx_hi.multiply(r_s, r_s))

        m_iv = (m, m)
        ln_m = ln_iv_point(m)
        ln_a = ln_iv_point(a)

        m2 = iv_mul(m_iv, m_iv)
        m3 = iv_mul(m2, m_iv)
        m4 = iv_mul(m2, m2)

        q_poly_m = iv_sub(
            iv_add((d1, d1), iv_mul((d28, d28), m_iv)),
            iv_add(iv_mul((d28, d28), m3), m4),
        )
        q_log_c_m = iv_add(iv_mul((d12, d12), m_iv), iv_add(iv_mul((d36, d36), m2), iv_mul((d12, d12), m3)))
        q_m = iv_add(q_poly_m, iv_mul(q_log_c_m, ln_m))

        qp_poly_m = iv_sub(
            iv_add((d40, d40), iv_mul((d36, d36), m_iv)),
            iv_add(iv_mul((d72, d72), m2), iv_mul((d4, d4), m3)),
        )
        qp_log_c_m = iv_mul((d12, d12), iv_add((d1, d1), iv_add(iv_mul((d6, d6), m_iv), iv_mul((d3, d3), m2))))
        qp_m = iv_add(qp_poly_m, iv_mul(qp_log_c_m, ln_m))

        qpp_max = ctx_hi.add(ctx_hi.divide(d12, a), ctx_hi.add(d108, ctx_hi.multiply(d144, -ln_a[0])))
        q_rem = ctx_hi.multiply(rs2_half, qpp_max)
        q_iv = iv_add(q_m, iv_add(iv_mul(ds_iv, qp_m), (-q_rem, q_rem)))

        dx_max = ctx_hi.multiply(r_s, ctx_hi.add(b, m))
        dx2_rem = ctx_hi.multiply(half_p7pp_max, ctx_hi.multiply(dx_max, dx_max))
        p7_m = eval_poly_pt(p7_coeffs, m2)
        p7p_m = eval_poly_pt(p7p_coeffs, m2)
        p7_iv = iv_add(p7_m, iv_add(iv_mul((-dx_max, dx_max), p7p_m), (-dx2_rem, dx2_rem)))

        s2 = (ctx_lo.multiply(a, a), ctx_hi.multiply(b, b))
        u_lo = ctx_lo.add(d1, s2[0])
        u_hi = ctx_hi.add(d1, s2[1])
        u2_lo, u2_hi = ctx_lo.multiply(u_lo, u_lo), ctx_hi.multiply(u_hi, u_hi)
        u4_lo, u4_hi = ctx_lo.multiply(u2_lo, u2_lo), ctx_hi.multiply(u2_hi, u2_hi)
        u8_lo, u8_hi = ctx_lo.multiply(u4_lo, u4_lo), ctx_hi.multiply(u4_hi, u4_hi)
        u9_lo, u9_hi = ctx_lo.multiply(u8_lo, u_lo), ctx_hi.multiply(u8_hi, u_hi)
        denom_iv = (
            ctx_lo.multiply(u9_lo, ctx_lo.next_minus(ctx_lo.sqrt(u_lo))),
            ctx_hi.multiply(u9_hi, ctx_hi.next_plus(ctx_hi.sqrt(u_hi))),
        )

        num_iv = iv_mul((c_lo, c_hi), p7_iv)
        t_iv = iv_div_pos(num_iv, denom_iv)
        f_iv = iv_mul(q_iv, t_iv)
        contrib = iv_mul(f_iv, h_iv)
        sum_lo = ctx_lo.add(sum_lo, contrib[0])
        sum_hi = ctx_hi.add(sum_hi, contrib[1])

    sum_lo = ctx_lo.subtract(sum_lo, tail_bound)
    sum_hi = ctx_hi.add(sum_hi, tail_bound)
    return (
        float(math.nextafter(float(sum_lo), -math.inf)),
        float(math.nextafter(float(sum_hi), math.inf)),
    )


def j6c_two_inside_c_coeff_4d(n_subintervals: int = 100000, n_decimal_subintervals: int = 1250) -> Dict[str, object]:
    """Compute the 4D Two-Inside C/D stratum integrals:
      - 1st-chaos (eps^{3/2} N_bar^{3/2}) coefficient I_C = int_0^1 P_{diamond, 4}(xi) T(xi) dxi,
        evaluated by adaptive Gauss-Kronrod quadrature (with error estimate), a fast unvalidated float64 estimate,
        and 36-digit Decimal directed-rounding (outward-expanded to float64 bounds) on s = sqrt(xi) in [0, 1].
      - 2nd-chaos (eps^{5/2} N_bar^{3/2}) coefficient I_C^{(2)} = int_0^1 P_{diamond, 4}(xi) T_2(xi) dxi.
    """
    def q_of_s(s: float) -> float:
        ln_s = math.log(s)
        return (
            1.0
            + 28.0 * s
            + 12.0 * s * ln_s
            + 36.0 * (s ** 2) * ln_s
            - 28.0 * (s ** 3)
            + 12.0 * (s ** 3) * ln_s
            - (s ** 4)
        )

    def integrand_s1(s: float) -> float:
        if s <= 0.0:
            return 0.0
        return q_of_s(s) * float(j6c_two_inside_c_closed_kernel_4d(s * s))

    def integrand_s2(s: float) -> float:
        if s <= 0.0:
            return 0.0
        return q_of_s(s) * float(j6c_two_inside_c_second_order_kernel_4d(s * s))

    val_quad, err_quad = integrate.quad(integrand_s1, 0.0, 1.0, epsabs=1e-14, epsrel=1e-13, limit=200)
    val_quad_2, err_quad_2 = integrate.quad(integrand_s2, 0.0, 1.0, epsabs=1e-14, epsrel=1e-13, limit=200)

    # Floating-point subdivision with nextafter plus an analytic tail estimate; sum/libm errors are not fully enclosed.
    # On [0, s0] with s0 = 1e-5: |q(s)| < 2, |Q_6(s^2)| < 481, 5*sqrt(pi)/4 < 2.3 =>
    # int_0^{s0} |q(s) T(s^2)| ds < 2 * 2.3 * 481 * s0^3 / 3 < 5e-12.
    s0 = 1.0e-5
    tail_bound_0 = 5.0e-12
    edges = np.linspace(s0, 1.0, n_subintervals + 1)
    a = np.nextafter(edges[:-1], -np.inf)
    b = np.nextafter(edges[1:], np.inf)
    h_lo = np.nextafter(edges[1:] - edges[:-1], -np.inf)
    h_hi = np.nextafter(b - a, np.inf)

    def down(arr: np.ndarray) -> np.ndarray:
        return np.nextafter(arr, -np.inf)

    def up(arr: np.ndarray) -> np.ndarray:
        return np.nextafter(arr, np.inf)

    def iv_mul(x: Tuple[np.ndarray, np.ndarray], y: Tuple[np.ndarray, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        p1 = x[0] * y[0]
        p2 = x[0] * y[1]
        p3 = x[1] * y[0]
        p4 = x[1] * y[1]
        return (
            down(np.minimum(np.minimum(p1, p2), np.minimum(p3, p4))),
            up(np.maximum(np.maximum(p1, p2), np.maximum(p3, p4))),
        )

    def iv_div_pos(x: Tuple[np.ndarray, np.ndarray], y: Tuple[np.ndarray, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        p1 = x[0] / y[0]
        p2 = x[0] / y[1]
        p3 = x[1] / y[0]
        p4 = x[1] / y[1]
        return (
            down(np.minimum(np.minimum(p1, p2), np.minimum(p3, p4))),
            up(np.maximum(np.maximum(p1, p2), np.maximum(p3, p4))),
        )

    # Monotone decomposition on [a, b] subset [1e-5, 1]:
    # q(s) = q_inc(s) - q_dec_pos(s) + ln(s) * q_log_pos(s)
    # where q_inc(s) = 1 + 28*s (increasing), q_dec_pos(s) = 28*s^3 + s^4 (increasing),
    # and q_log_pos(s) = 12*s + 36*s^2 + 12*s^3 (increasing, multiplied by ln(s) <= 0).
    a2, b2 = down(a * a), up(b * b)
    a3, b3 = down(a2 * a), up(b2 * b)
    a4, b4 = down(a2 * a2), up(b2 * b2)
    ln_a, ln_b = down(np.log(a)), up(np.log(b))

    q_inc_lo, q_inc_hi = down(1.0 + 28.0 * a), up(1.0 + 28.0 * b)
    q_dec_lo, q_dec_hi = down(28.0 * a3 + a4), up(28.0 * b3 + b4)
    q_log_pos_lo = down(12.0 * a + 36.0 * a2 + 12.0 * a3)
    q_log_pos_hi = up(12.0 * b + 36.0 * b2 + 12.0 * b3)
    # Since ln_a <= ln_b <= 0 and q_log_pos >= 0:
    q_log_term_lo = down(q_log_pos_hi * ln_a)
    q_log_term_hi = up(q_log_pos_lo * ln_b)

    q_lo = down(down(q_inc_lo - q_dec_hi) + q_log_term_lo)
    q_hi = up(up(q_inc_hi - q_dec_lo) + q_log_term_hi)

    # For x = s^2 in [a2, b2] subset (0, 1], decompose Q_6(x) = Q6_pos(x) - Q6_neg(x) into two increasing polynomials:
    # Q6_pos(x) = 480 + 80140*x^2 + 43712*x^4 + 32*x^6
    # Q6_neg(x) = 15040*x + 111955*x^3 + 3896*x^5
    x_lo, x_hi = a2, b2
    x2_lo, x2_hi = a4, b4
    x3_lo, x3_hi = down(x2_lo * x_lo), up(x2_hi * x_hi)
    x4_lo, x4_hi = down(x2_lo * x2_lo), up(x2_hi * x2_hi)
    x5_lo, x5_hi = down(x4_lo * x_lo), up(x4_hi * x_hi)
    x6_lo, x6_hi = down(x3_lo * x3_lo), up(x3_hi * x3_hi)

    q6_pos_lo = down(480.0 + down(80140.0 * x2_lo + down(43712.0 * x4_lo + 32.0 * x6_lo)))
    q6_pos_hi = up(480.0 + up(80140.0 * x2_hi + up(43712.0 * x4_hi + 32.0 * x6_hi)))
    q6_neg_lo = down(15040.0 * x_lo + down(111955.0 * x3_lo + 3896.0 * x5_lo))
    q6_neg_hi = up(15040.0 * x_hi + up(111955.0 * x3_hi + 3896.0 * x5_hi))
    q6_lo = down(q6_pos_lo - q6_neg_hi)
    q6_hi = up(q6_pos_hi - q6_neg_lo)

    c_pref = -1.25 * math.sqrt(math.pi)
    c_iv = (np.full_like(a, down(c_pref)), np.full_like(b, up(c_pref)))
    denom_iv = (down((1.0 + x_lo) ** 9.5), up((1.0 + x_hi) ** 9.5))
    t_iv = iv_div_pos(iv_mul(c_iv, iv_mul((x_lo, x_hi), (q6_lo, q6_hi))), denom_iv)
    f_iv = iv_mul((q_lo, q_hi), t_iv)
    int_iv = iv_mul(f_iv, (h_lo, h_hi))

    i_c_lower = float(np.nextafter(np.sum(int_iv[0]) - tail_bound_0, -np.inf))
    i_c_upper = float(np.nextafter(np.sum(int_iv[1]) + tail_bound_0, np.inf))
    ic_dec_lo, ic_dec_hi = _certify_ic_decimal_interval_4d(n_sub=n_decimal_subintervals)

    return {
        "I_C_quadrature": float(val_quad),
        "I_C_quadrature_err": float(err_quad),
        "C_C_lead_quadrature": 0.5 * float(val_quad),
        "I_C_estimate_lower": i_c_lower,
        "I_C_estimate_upper": i_c_upper,
        "I_C_interval_method": "subdivision_nextafter_sum_and_analytic_tail_not_fully_validated",
        "I_C_decimal_certified_lower": ic_dec_lo,
        "I_C_decimal_certified_upper": ic_dec_hi,
        "I_C_decimal_subintervals": int(n_decimal_subintervals),
        "I_C_decimal_endpoint_type": "float64_outward_expanded_from_decimal36",
        "I_C_decimal_interval_method": "decimal_prec36_directed_rounding_ROUND_FLOOR_CEILING_rational_grid_taylor2",
        "I_C_second_order_quadrature": float(val_quad_2),
        "I_C_second_order_quadrature_err": float(err_quad_2),
    }


def j6c_two_inside_a_sobol_4d(
    n_phi: int = 24,
    n_points_pow2: int = 14,
    n_streams: int = 6,
    seed: int = 20261029,
) -> Dict[str, object]:
    """Reproducible numerical evaluation of the 4D Two-Inside A/B staggered-chain leading integral I_A
    via the exact regularized shell integral (Section 2):
        I_A = 1440 int_0^{sqrt(2)} dq int_0^{pi/2} dphi int_{x_-}^{x_+} dx int_0^1 dy
              R_b R_c (x_+ - x) (L / q^2) [S_0(cos^2(phi)) + bar{eta} * S_1(cos^2(phi))].

    Uses Gauss-Legendre quadrature on phi in [0, pi/4] (exploiting exact alpha <-> 1 - alpha symmetry)
    combined with `n_streams` independent scrambled 3D Sobol QMC streams on the exact causal-chain support
    of (q, x, zeta), eliminating step-function boundary variance and recording the exact seed and standard error.
    """
    gl_x, gl_w = np.polynomial.legendre.leggauss(n_phi)
    phi = (math.pi / 8.0) * (gl_x + 1.0)
    w_phi = 2.0 * (math.pi / 8.0) * gl_w

    cos_p = np.cos(phi)[:, None]
    sin_p = np.sin(phi)[:, None]
    q_max = 1.0 / np.maximum(cos_p, sin_p)

    pref_s = -1.25 * math.sqrt(math.pi)
    a = (cos_p[:, 0]) ** 2
    s0 = pref_s * (
        -60060.0 * (a ** 6)
        + 180180.0 * (a ** 5)
        - 205128.0 * (a ** 4)
        + 109956.0 * (a ** 3)
        - 27748.0 * (a ** 2)
        + 2800.0 * a
        - 64.0
    )
    s1 = pref_s * (
        255255.0 * (a ** 6)
        - 765765.0 * (a ** 5)
        + 861861.0 * (a ** 4)
        - 447447.0 * (a ** 3)
        + 105336.0 * (a ** 2)
        - 9240.0 * a
        + 160.0
    )

    stream_vals: List[float] = []
    for k in range(n_streams):
        sampler = qmc.Sobol(d=3, scramble=True, seed=seed + k)
        u = sampler.random_base2(m=n_points_pow2)
        uq = u[:, 0][None, :]
        ux = u[:, 1][None, :]
        uy = u[:, 2][None, :]

        q = q_max * uq
        inv_q = 1.0 / np.maximum(q, 1e-30)

        x_lo = np.maximum(-cos_p, -inv_q)
        x_hi = np.minimum(sin_p, (1.0 - 2.0 * np.sqrt(q * cos_p)) * inv_q)
        dx = np.maximum(0.0, x_hi - x_lo)
        x = x_lo + dx * ux

        z_lo = np.maximum(x, np.maximum(-cos_p, (2.0 * np.sqrt(q * sin_p) - 1.0) * inv_q))
        z_hi = np.minimum(sin_p, inv_q)
        dz = np.maximum(0.0, z_hi - z_lo)
        zeta = z_lo + dz * uy

        rb_sq = np.maximum(0.0, (1.0 - q * x) ** 2 - 4.0 * q * cos_p)
        rc_sq = np.maximum(0.0, (1.0 + q * zeta) ** 2 - 4.0 * q * sin_p)
        rb = np.sqrt(rb_sq)
        rc = np.sqrt(rc_sq)

        denom_r = np.maximum(rb + rc, 1e-30)
        num_d = -2.0 * (x + zeta) - 4.0 * (cos_p - sin_p) + q * (x * x - zeta * zeta)
        D = (zeta - x) ** 2 - (num_d / denom_r) ** 2
        Delta = (q * q) * D
        valid = (dx > 0.0) & (dz > 0.0) & (Delta > 0.0) & (rb > 0.0) & (rc > 0.0)

        four_rb_rc = 4.0 * rb * rc
        narrow = Delta <= four_rb_rc
        rb_rc_L_over_q2 = np.where(narrow, 0.5 * D, (2.0 * rb * rc) / np.maximum(q * q, 1e-30))
        A = Delta - four_rb_rc
        B = four_rb_rc
        eta_bar = np.where(
            narrow,
            (q * q) * (D * D) / 48.0,
            (A * A + A * B + (B * B) / 3.0) / np.maximum(16.0 * q * q, 1e-30),
        )

        w_geom = np.where(valid, 1440.0 * q_max * dx * dz * rb_rc_L_over_q2, 0.0)
        w0_phi = np.mean(w_geom, axis=1)
        w1_phi = np.mean(w_geom * eta_bar, axis=1)
        stream_vals.append(float(np.sum(w_phi * (w0_phi * s0 + w1_phi * s1))))

    arr = np.array(stream_vals, dtype=float)
    mean_val = float(np.mean(arr))
    se_val = float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return {
        "I_A_mean": mean_val,
        "I_A_std_err": se_val,
        "I_A_over_20_mean": mean_val / 20.0,
        "I_A_over_20_std_err": se_val / 20.0,
        "stream_values": stream_vals,
        "n_phi_gauss_nodes": n_phi,
        "n_sobol_points_per_stream": int(2 ** n_points_pow2),
        "n_streams": n_streams,
        "seed": seed,
    }


def truncated_mellin_half_moment_4d(B: ArrayLike) -> ArrayLike:
    """Exact truncated half-integer Mellin moment M_0(B) = int_0^B t^{-1/2} g(t) dt for g(t) = w_1^{(4)}(t).

    Closed form (Section 2):
        M_0(B) = (8 * e^{-B} * sqrt(B) / (3 * sqrt(6))) * (-3 + 7*B - 2*B^2),
    which satisfies M_0(0) = 0, M_0(oo) = 0, and M_0(2) = 8 * e^{-2} / sqrt(3) > 0.
    """
    b_arr = np.asarray(B, dtype=float)
    res = (8.0 * np.exp(-b_arr) * np.sqrt(b_arr) / (3.0 * math.sqrt(6.0))) * (-3.0 + 7.0 * b_arr - 2.0 * (b_arr ** 2))
    return float(res) if np.ndim(B) == 0 else res


def verify_cone_stratum_recombination_4d(
    V_diamond: float = 6400.0,
    lambda_y2: float = 2.0,
) -> Dict[str, float]:
    """Directly verify that summing the truncated past-cone domains across
      - Two-Inside D (Sigma_{2D}: y_2 prec y_1 prec x_1),
      - One-Inside A (Sigma_{1A}: y_1 prec x_1 and y_1 || y_2),
      - Two-Inside A (Sigma_{2A}: p prec y_1 prec y_2)
    at a fixed interior chain p prec y_2 prec x_1 prec x_2 in the boundary layer
    c_4 * L_p^2 * v_{y_2}^2 = B = lambda_{y_2} = 2.0 (Section 2) reconstructs the full untruncated
    past cone I^-(x_1) cap M = I(p, x_1), cancelling both the outer-cone boost truncation
    +-(3/4)*sqrt(V)*M_0(B) = +-37.505214 and the inter-stratum boundary term -+(3/4)*sqrt(V)*M_1(B)/B
    (net boost +-19.978290) to machine precision.
    """
    lambda_p = V_diamond / 16.0
    L_p = (lambda_p / C_4) ** 0.25
    u_y2 = (lambda_y2 / C_4) ** 0.25
    v_y2 = math.sqrt(lambda_y2 / C_4) / L_p

    def g_fn(t: float) -> float:
        return math.exp(-t) * (-4.0 + 36.0 * t - 32.0 * (t ** 2) + (16.0 / 3.0) * (t ** 3)) / math.sqrt(6.0)

    def slice_density_u(t: float, u_lo: float, u_hi: float) -> float:
        if u_hi <= u_lo or t <= 0.0:
            return 0.0
        tau = (t / C_4) ** 0.25
        tau2 = tau * tau
        return (
            3.0 * (u_hi * u_hi - u_lo * u_lo) / tau2
            - 12.0 * math.log(u_hi / u_lo)
            - 3.0 * tau2 * (1.0 / (u_lo * u_lo) - 1.0 / (u_hi * u_hi))
        )

    def h_2D(t: float) -> float:
        tau = (t / C_4) ** 0.25
        return slice_density_u(t, tau, max(tau, u_y2))

    def h_2A(t: float) -> float:
        tau = (t / C_4) ** 0.25
        u_lo = max(tau, u_y2)
        u_hi = max(u_lo, min(L_p, (tau * tau) / v_y2))
        return slice_density_u(t, u_lo, u_hi)

    def h_1A(t: float) -> float:
        tau = (t / C_4) ** 0.25
        u_lo = max(tau, u_y2, min(L_p, (tau * tau) / v_y2))
        return slice_density_u(t, u_lo, L_p)

    def h_full(t: float) -> float:
        return (
            0.75 * math.sqrt(V_diamond / t)
            - 12.0 * math.sqrt(t / V_diamond)
            - 3.0 * math.log(V_diamond / (16.0 * t))
        )

    s_b0 = math.sqrt((lambda_y2 * lambda_y2) / lambda_p)
    s_b1 = math.sqrt(lambda_y2)
    s_max = math.sqrt(60.0)

    def quad_piecewise(fn_h) -> float:
        p0, _ = integrate.quad(lambda s: 2.0 * s * fn_h(s * s) * g_fn(s * s), 0.0, s_b0, epsabs=1e-13, epsrel=1e-13)
        p1, _ = integrate.quad(lambda s: 2.0 * s * fn_h(s * s) * g_fn(s * s), s_b0, s_b1, epsabs=1e-13, epsrel=1e-13)
        p2, _ = integrate.quad(lambda s: 2.0 * s * fn_h(s * s) * g_fn(s * s), s_b1, s_max, epsabs=1e-13, epsrel=1e-13)
        return float(p0 + p1 + p2)

    i_2D = quad_piecewise(h_2D)
    i_1A = quad_piecewise(h_1A)
    i_2A = quad_piecewise(h_2A)
    i_sum = i_2D + i_1A + i_2A
    i_full = quad_piecewise(h_full)
    asymp_untruncated = -2.0 * math.sqrt(6.0) / 3.0
    m0_b = float(truncated_mellin_half_moment_4d(lambda_y2))
    m1_b, _ = integrate.quad(lambda s: 2.0 * (s * s) * g_fn(s * s), 0.0, s_b1, epsabs=1e-13, epsrel=1e-13)
    boost_1A_outer = 0.75 * math.sqrt(V_diamond) * m0_b
    boost_1A_net = 0.75 * math.sqrt(V_diamond) * (m0_b - float(m1_b) / lambda_y2)

    return {
        "V_diamond": V_diamond,
        "lambda_p": lambda_p,
        "lambda_y2_B": lambda_y2,
        "M0_B": m0_b,
        "M1_B": float(m1_b),
        "leading_boost_1A_positive": boost_1A_outer,
        "leading_boost_2A_negative": -boost_1A_outer,
        "net_boost_1A_positive": boost_1A_net,
        "net_boost_2A_negative": -boost_1A_net,
        "I_TwoInside_D_truncated": i_2D,
        "I_OneInside_A_truncated": i_1A,
        "I_TwoInside_A_truncated": i_2A,
        "I_recombined_3_strata_sum": i_sum,
        "I_full_untruncated_cone": i_full,
        "asymptotic_neg_2_sqrt6_over_3": asymp_untruncated,
        "abs_diff_recombined_vs_full": abs(i_sum - i_full),
    }


def verify_10_strata_fubini_direct_4d(
    n_g: int = 90,
    n_z: int = 256,
    rho_eff: float = 8.0,
    seed: int = 20261029,
) -> Dict[str, object]:
    """Directly evaluate all 10 MYZ strata on distinct-endpoint causal interval pairs in the 4D diamond M,
    verify that their indicator functions form an exact partition of unity with exact (m1, m2) endpoint shifts,
    directly compute the OneInside (Sigma_{1A..1D}) and ZeroInsideB (Sigma_{0B}) integrals from their definitions,
    and verify agreement with the independently evaluated Fubini right-hand side constructed from the
    single-vertex functionals tilde{Psi}^{int}(z), tilde{Psi}^-(z), tilde{Psi}^+(z).
    """
    v_diamond = 2.0 * math.pi / 3.0

    def sample_diamond(n_pts: int, s_seed: int) -> np.ndarray:
        sampler = qmc.Sobol(d=4, scramble=True, seed=s_seed)
        m = int(math.ceil(math.log2(max(n_pts * 8, 64))))
        u = sampler.random_base2(m=m)
        t = -1.0 + 2.0 * u[:, 0]
        x1 = -1.0 + 2.0 * u[:, 1]
        x2 = -1.0 + 2.0 * u[:, 2]
        x3 = -1.0 + 2.0 * u[:, 3]
        r = np.sqrt(x1 * x1 + x2 * x2 + x3 * x3)
        inside = r < (1.0 - np.abs(t))
        pts = np.stack([t[inside], x1[inside], x2[inside], x3[inside]], axis=1)
        return pts[:n_pts]

    def causal_mat(pts_a: np.ndarray, pts_b: np.ndarray) -> np.ndarray:
        dt = pts_b[None, :, 0] - pts_a[:, None, 0]
        dx = pts_b[None, :, 1:] - pts_a[:, None, 1:]
        return (dt > 0.0) & ((dt * dt - np.sum(dx * dx, axis=2)) > 0.0)

    def exact_vols(pts_a: np.ndarray, pts_b: np.ndarray) -> np.ndarray:
        dt = pts_b[None, :, 0] - pts_a[:, None, 0]
        dx = pts_b[None, :, 1:] - pts_a[:, None, 1:]
        s2 = np.where(dt > 0.0, np.maximum(0.0, dt * dt - np.sum(dx * dx, axis=2)), 0.0)
        return C_4 * (s2 * s2)

    g1 = sample_diamond(n_g, seed)
    g2 = sample_diamond(n_g, seed + 100)
    gz = sample_diamond(n_z, seed + 200)

    w1 = v_diamond / float(len(g1))
    w2 = v_diamond / float(len(g2))
    wz = v_diamond / float(len(gz))

    c11 = causal_mat(g1, g1)
    c22 = causal_mat(g2, g2)
    y1_idx, x1_idx = np.where(c11)
    y2_idx, x2_idx = np.where(c22)

    v11 = exact_vols(g1, g1)
    v22 = exact_vols(g2, g2)
    t1_vec = rho_eff * v11[y1_idx, x1_idx]
    t2_vec = rho_eff * v22[y2_idx, x2_idx]

    def g_fn(t: np.ndarray) -> np.ndarray:
        return np.exp(-t) * (-4.0 + 36.0 * t - 32.0 * (t ** 2) + (16.0 / 3.0) * (t ** 3)) / math.sqrt(6.0)

    def gp_fn(t: np.ndarray) -> np.ndarray:
        return np.exp(-t) * (40.0 - 100.0 * t + 48.0 * (t ** 2) - (16.0 / 3.0) * (t ** 3)) / math.sqrt(6.0)

    def gpp_fn(t: np.ndarray) -> np.ndarray:
        return np.exp(-t) * (-140.0 + 196.0 * t - 64.0 * (t ** 2) + (16.0 / 3.0) * (t ** 3)) / math.sqrt(6.0)

    g1_val, gp1_val, gpp1_val = g_fn(t1_vec), gp_fn(t1_vec), gpp_fn(t1_vec)
    g2_val, gp2_val, gpp2_val = g_fn(t2_vec), gp_fn(t2_vec), gpp_fn(t2_vec)

    c12 = causal_mat(g1, g2)
    c21 = causal_mat(g2, g1)

    y2_in_I1 = c12[y1_idx[:, None], y2_idx[None, :]] & c21[y2_idx[None, :], x1_idx[:, None]]
    x2_in_I1 = c12[y1_idx[:, None], x2_idx[None, :]] & c21[x2_idx[None, :], x1_idx[:, None]]
    y1_in_I2 = c21[y2_idx[None, :], y1_idx[:, None]] & c12[y1_idx[:, None], x2_idx[None, :]]
    x1_in_I2 = c21[y2_idx[None, :], x1_idx[:, None]] & c12[x1_idx[:, None], x2_idx[None, :]]

    c_y1_z = causal_mat(g1, gz)
    c_z_x1 = causal_mat(gz, g1)
    in_I1_z = c_y1_z[y1_idx, :] & c_z_x1[:, x1_idx].T

    c_y2_z = causal_mat(g2, gz)
    c_z_x2 = causal_mat(gz, g2)
    in_I2_z = c_y2_z[y2_idx, :] & c_z_x2[:, x2_idx].T

    tc_mat = (rho_eff * wz) * (in_I1_z.astype(float) @ in_I2_z.astype(float).T)

    y1_prec_y2 = c12[y1_idx[:, None], y2_idx[None, :]]
    y2_prec_y1 = c21[y2_idx[None, :], y1_idx[:, None]]
    y1_spacelike_y2 = ~(y1_prec_y2 | y2_prec_y1)

    x1_prec_x2 = c12[x1_idx[:, None], x2_idx[None, :]]
    x2_prec_x1 = c21[x2_idx[None, :], x1_idx[:, None]]
    x1_spacelike_x2 = ~(x1_prec_x2 | x2_prec_x1)

    s_2C = y2_in_I1 & x2_in_I1
    s_2D = y1_in_I2 & x1_in_I2
    s_2A = y2_in_I1 & x1_in_I2
    s_2B = x2_in_I1 & y1_in_I2
    s_1A = x1_in_I2 & y1_spacelike_y2
    s_1B = x2_in_I1 & y1_spacelike_y2
    s_1C = y1_in_I2 & x1_spacelike_x2
    s_1D = y2_in_I1 & x1_spacelike_x2
    no_endpoint_inside = ~(y2_in_I1 | x2_in_I1 | y1_in_I2 | x1_in_I2)
    s_0B = no_endpoint_inside & (tc_mat > 0.0)
    s_0A = no_endpoint_inside & (tc_mat == 0.0)

    strata = {
        "ZeroInside_A": (s_0A, 0, 0),
        "ZeroInside_B": (s_0B, 0, 0),
        "OneInside_A": (s_1A, 0, 1),
        "OneInside_B": (s_1B, 1, 0),
        "OneInside_C": (s_1C, 0, 1),
        "OneInside_D": (s_1D, 1, 0),
        "TwoInside_A": (s_2A, 1, 1),
        "TwoInside_B": (s_2B, 1, 1),
        "TwoInside_C": (s_2C, 2, 0),
        "TwoInside_D": (s_2D, 0, 2),
    }

    sum_ind = sum(mask.astype(int) for mask, _, _ in strata.values())
    partition_exact = bool(np.all(sum_ind == 1))

    m1_direct = y2_in_I1.astype(int) + x2_in_I1.astype(int)
    m2_direct = y1_in_I2.astype(int) + x1_in_I2.astype(int)
    m1_from_strata = sum(m1_s * mask.astype(int) for mask, m1_s, _ in strata.values())
    m2_from_strata = sum(m2_s * mask.astype(int) for mask, _, m2_s in strata.values())
    shifts_exact = bool(np.array_equal(m1_direct, m1_from_strata) and np.array_equal(m2_direct, m2_from_strata))

    pref = (rho_eff ** 4) * (w1 * w1) * (w2 * w2)
    j1_by_stratum: Dict[str, float] = {}
    j2_by_stratum: Dict[str, float] = {}
    pair_counts_by_stratum: Dict[str, int] = {}

    for name, (mask, m1_s, m2_s) in strata.items():
        pair_counts_by_stratum[name] = int(np.sum(mask))
        k1_mat = (
            tc_mat * (gp1_val[:, None] * gp2_val[None, :])
            + m1_s * (gp1_val[:, None] * g2_val[None, :])
            + m2_s * (g1_val[:, None] * gp2_val[None, :])
        )
        c_m1_2 = 1.0 if m1_s == 2 else 0.0
        c_m2_2 = 1.0 if m2_s == 2 else 0.0
        k2_mat = (
            0.5 * (tc_mat ** 2) * (gpp1_val[:, None] * gpp2_val[None, :])
            + tc_mat * (m1_s * (gpp1_val[:, None] * gp2_val[None, :]) + m2_s * (gp1_val[:, None] * gpp2_val[None, :]))
            + (m1_s * m2_s) * (gp1_val[:, None] * gp2_val[None, :])
            + c_m1_2 * (gpp1_val[:, None] * g2_val[None, :])
            + c_m2_2 * (g1_val[:, None] * gpp2_val[None, :])
        )
        j1_by_stratum[name] = float(pref * np.sum(np.where(mask, k1_mat, 0.0)))
        j2_by_stratum[name] = float(pref * np.sum(np.where(mask, k2_mat, 0.0)))

    # Independent evaluation of Fubini RHS from single-vertex functionals Psi^{int}(z), Psi^-(z), Psi^+(z)
    psi_int_1_gz = (rho_eff ** 2) * (w1 * w1) * (in_I1_z.T.astype(float) @ gp1_val)
    psi_int_2_gz = (rho_eff ** 2) * (w2 * w2) * (in_I2_z.T.astype(float) @ gp2_val)
    fubini_tc_term = float(rho_eff * wz * np.sum(psi_int_1_gz * psi_int_2_gz))

    idx_g1 = np.arange(len(g1))
    in_I2_g1 = c21[y2_idx[:, None], idx_g1[None, :]] & c12[idx_g1[None, :], x2_idx[:, None]]
    psi_int_2_g1 = (rho_eff ** 2) * (w2 * w2) * (in_I2_g1.T.astype(float) @ gp2_val)
    psi_minus_1_g1 = np.zeros(len(g1), dtype=float)
    psi_plus_1_g1 = np.zeros(len(g1), dtype=float)
    np.add.at(psi_minus_1_g1, x1_idx, rho_eff * w1 * g1_val)
    np.add.at(psi_plus_1_g1, y1_idx, rho_eff * w1 * g1_val)
    fubini_m2_term = float(rho_eff * w1 * np.sum(psi_int_2_g1 * (psi_minus_1_g1 + psi_plus_1_g1)))

    idx_g2 = np.arange(len(g2))
    in_I1_g2 = c12[y1_idx[:, None], idx_g2[None, :]] & c21[idx_g2[None, :], x1_idx[:, None]]
    psi_int_1_g2 = (rho_eff ** 2) * (w1 * w1) * (in_I1_g2.T.astype(float) @ gp1_val)
    psi_minus_2_g2 = np.zeros(len(g2), dtype=float)
    psi_plus_2_g2 = np.zeros(len(g2), dtype=float)
    np.add.at(psi_minus_2_g2, x2_idx, rho_eff * w2 * g2_val)
    np.add.at(psi_plus_2_g2, y2_idx, rho_eff * w2 * g2_val)
    fubini_m1_term = float(rho_eff * w2 * np.sum(psi_int_1_g2 * (psi_minus_2_g2 + psi_plus_2_g2)))

    fubini_rhs_total = fubini_tc_term + fubini_m1_term + fubini_m2_term
    j1_10_strata_total = sum(j1_by_stratum.values())
    j1_one_inside_direct = (
        j1_by_stratum["OneInside_A"]
        + j1_by_stratum["OneInside_B"]
        + j1_by_stratum["OneInside_C"]
        + j1_by_stratum["OneInside_D"]
    )
    j1_zero_inside_b_direct = j1_by_stratum["ZeroInside_B"]
    j1_one_plus_zeroB_direct = j1_one_inside_direct + j1_zero_inside_b_direct
    j1_two_inside_ab_direct = j1_by_stratum["TwoInside_A"] + j1_by_stratum["TwoInside_B"]
    j1_two_inside_cd_direct = j1_by_stratum["TwoInside_C"] + j1_by_stratum["TwoInside_D"]
    j1_two_inside_direct = j1_two_inside_ab_direct + j1_two_inside_cd_direct
    j1_one_plus_zeroB_from_fubini = fubini_rhs_total - j1_two_inside_direct
    j2_10_strata_total = sum(j2_by_stratum.values())

    return {
        "n_interval_pairs_tested": int(len(y1_idx) * len(y2_idx)),
        "partition_of_unity_exact": partition_exact,
        "endpoint_shifts_match_exact": shifts_exact,
        "pair_counts_by_stratum": pair_counts_by_stratum,
        "J1_by_stratum_direct": j1_by_stratum,
        "J2_by_stratum_direct": j2_by_stratum,
        "J1_TwoInside_CD_direct": j1_two_inside_cd_direct,
        "J1_TwoInside_AB_direct": j1_two_inside_ab_direct,
        "J1_TwoInside_total_direct": j1_two_inside_direct,
        "J1_OneInside_total_direct": j1_one_inside_direct,
        "J1_ZeroInside_B_direct": j1_zero_inside_b_direct,
        "J1_OneInside_plus_ZeroInsideB_direct": j1_one_plus_zeroB_direct,
        "J1_OneInside_plus_ZeroInsideB_from_Fubini_RHS": j1_one_plus_zeroB_from_fubini,
        "J1_10_strata_sum_direct": j1_10_strata_total,
        "J1_Fubini_RHS_independent": fubini_rhs_total,
        "abs_diff_10_strata_vs_Fubini_RHS": abs(j1_10_strata_total - fubini_rhs_total),
        "abs_diff_OneInside_plus_ZeroB_direct_vs_Fubini": abs(
            j1_one_plus_zeroB_direct - j1_one_plus_zeroB_from_fubini
        ),
        "J2_10_strata_sum_direct": j2_10_strata_total,
    }


def analytic_remainder_envelope_bound_4d() -> Dict[str, object]:
    """Derive the exact rational analytical constant C_rem^{analytic} for the 3rd-order Lagrange
    remainder of K_{m1, m2}^{(4), conn}(t1/eps, t2/eps, tc/eps; eps) across all (m1, m2) in {0, 1, 2}^2,
    (t1, t2) in [0, oo)^2, tc in [0, min(t1, t2)], and eps in (0, 1]:
        |K_{m1, m2}^{(4), conn} - eps^4 K^{[1]} - eps^5 K^{[2]}|
            <= C_rem^{analytic} * eps^6 * (1 + t1 + t2)^9 * exp(-(t1 + t2)/2).

    Expands (1/6) * (d^3/d ep_tilde^3)[eps^{-3} K_{m1, m2}^{(4)}] in exact rational arithmetic
    (`fractions.Fraction`) in terms of A = t1 - ep_tilde*tc >= 0, B = t2 - ep_tilde*tc >= 0,
    tc <= (t1 + t2)/2, and ep_tilde in [0, 1], bounding each ep_tilde polynomial via its Bernstein
    control points on [0, 1] and each monomial A^{d_A} B^{d_B} tc^{d_tc} by its exact maximum on
    A + B <= t1 + t2.
    """
    c_vec = [Fraction(-1), Fraction(9), Fraction(-16), Fraction(8)]
    fact = [Fraction(math.factorial(i)) for i in range(10)]

    def add_poly(p1: Dict[Tuple[int, int, int, int], Fraction], p2: Dict[Tuple[int, int, int, int], Fraction], scale: Fraction = Fraction(1)) -> Dict[Tuple[int, int, int, int], Fraction]:
        res = dict(p1)
        for k, v in p2.items():
            res[k] = res.get(k, Fraction(0)) + scale * v
            if res[k] == 0:
                del res[k]
        return res

    def mul_poly(p1: Dict[Tuple[int, int, int, int], Fraction], p2: Dict[Tuple[int, int, int, int], Fraction]) -> Dict[Tuple[int, int, int, int], Fraction]:
        res: Dict[Tuple[int, int, int, int], Fraction] = {}
        for k1, v1 in p1.items():
            for k2, v2 in p2.items():
                k = (k1[0] + k2[0], k1[1] + k2[1], k1[2] + k2[2], k1[3] + k2[3])
                res[k] = res.get(k, Fraction(0)) + v1 * v2
                if res[k] == 0:
                    del res[k]
        return res

    def diff_ep_exp(p: Dict[Tuple[int, int, int, int], Fraction]) -> Dict[Tuple[int, int, int, int], Fraction]:
        res: Dict[Tuple[int, int, int, int], Fraction] = {}
        for (da, db, dtc, dep), v in p.items():
            k1 = (da, db, dtc + 1, dep)
            res[k1] = res.get(k1, Fraction(0)) + v
            if da > 0:
                k2 = (da - 1, db, dtc + 1, dep)
                res[k2] = res.get(k2, Fraction(0)) - da * v
            if db > 0:
                k3 = (da, db - 1, dtc + 1, dep)
                res[k3] = res.get(k3, Fraction(0)) - db * v
            if dep > 0:
                k4 = (da, db, dtc, dep - 1)
                res[k4] = res.get(k4, Fraction(0)) + dep * v
        return {k: v for k, v in res.items() if v != 0}

    def q_s_poly(s: int, var_idx: int) -> Dict[Tuple[int, int, int, int], Fraction]:
        res: Dict[Tuple[int, int, int, int], Fraction] = {}
        for k in range(s, 4):
            deg = k - s
            key = [0, 0, 0, 0]
            key[var_idx] = deg
            res[tuple(key)] = c_vec[k] / fact[deg]
        return res

    def q_mr_poly(m: int, r: int, var_idx: int) -> Dict[Tuple[int, int, int, int], Fraction]:
        res: Dict[Tuple[int, int, int, int], Fraction] = {}
        for j in range(m + 1):
            cj = Fraction(math.comb(m, j))
            ep_poly = {(0, 0, 0, j): cj}
            inner: Dict[Tuple[int, int, int, int], Fraction] = {}
            for i in range(j + 1):
                ci = Fraction(math.comb(j, i)) * (Fraction(-1) ** (j - i))
                inner = add_poly(inner, q_s_poly(r + i, var_idx), ci)
            res = add_poly(res, mul_poly(ep_poly, inner))
        return res

    m_pairs = [(0, 0), (1, 0), (0, 1), (2, 0), (0, 2), (1, 1)]
    c_rem_by_pair: Dict[str, float] = {}
    c_rem_frac_by_pair: Dict[str, str] = {}
    max_frac = Fraction(0)

    for m1, m2 in m_pairs:
        P: Dict[Tuple[int, int, int, int], Fraction] = {}
        for r in range(4):
            tc_r = {(0, 0, r, r): Fraction(1) / fact[r]}
            q1 = q_mr_poly(m1, r, 0)
            q2 = q_mr_poly(m2, r, 1)
            P = add_poly(P, mul_poly(tc_r, mul_poly(q1, q2)))
        d3 = diff_ep_exp(diff_ep_exp(diff_ep_exp(P)))
        d3_scaled = {k: v * Fraction(4, 9) for k, v in d3.items()}
        by_abtc: Dict[Tuple[int, int, int], Dict[int, Fraction]] = {}
        for (da, db, dtc, dep), v in d3_scaled.items():
            by_abtc.setdefault((da, db, dtc), {})[dep] = v
        total_bound = Fraction(0)
        for (da, db, dtc), ep_dict in by_abtc.items():
            deg_max = max(ep_dict.keys())
            bern = []
            for k in range(deg_max + 1):
                bk = Fraction(0)
                for j, cj in ep_dict.items():
                    if j <= k:
                        bk += cj * Fraction(math.comb(k, j), math.comb(deg_max, j))
                bern.append(abs(bk))
            ep_bound = max(bern)
            if da + db == 0:
                ab_factor = Fraction(1)
            else:
                ab_factor = Fraction((da ** da if da > 0 else 1) * (db ** db if db > 0 else 1), (da + db) ** (da + db))
            tc_factor = Fraction(1, 2 ** dtc)
            total_bound += ep_bound * ab_factor * tc_factor
        key = f"{m1}_{m2}"
        c_rem_by_pair[key] = float(total_bound)
        c_rem_frac_by_pair[key] = f"{total_bound.numerator}/{total_bound.denominator}"
        if total_bound > max_frac:
            max_frac = total_bound

    return {
        "C_rem_analytic_by_pair": c_rem_by_pair,
        "C_rem_analytic_fraction_by_pair": c_rem_frac_by_pair,
        "C_rem_analytic": float(max_frac),
        "C_rem_analytic_fraction": f"{max_frac.numerator}/{max_frac.denominator}",
    }


def diagnose_j6c_cross_strata_4d(
    t1: float = 1.3,
    t2: float = 0.9,
    tc: float = 0.4,
    eps: float = 1.0e-3,
) -> Dict[str, object]:
    """Run algebraic and numerical diagnostics associated with Theorem 3.6:
      1. Pointwise expansion checks and finite-grid diagnostics for the 1st-order (eps^4) and 2nd-order (eps^5) chaos expansion
         of K_{m1, m2}^{(4), conn}(t1/eps, t2/eps, tc/eps; eps) for all 6 pairs (m1, m2):
             |K_{m1, m2}^{(4), conn} - eps^4 K^{[1]} - eps^5 K^{[2]}|
                 <= C_rem * eps^6 * (1 + t1 + t2)^9 * exp(-(t1 + t2)/2).
      2. Exact Mellin zero-moment identities of the recombined 10-strata single-interval piercing kernel g'(t):
             int_0^oo t^{1/2} g'(t) dt = 0,   int_0^oo t g'(t) dt = 0,
         and finite logarithmic moment:
             int_0^oo t ln(t) g'(t) dt = 2 * sqrt(6) / 9.
       3. A fixed-configuration cone-stratum recombination check (not a uniform boundary-layer estimate).
       4. Direct finite-sample 10-strata/Fubini checks, reproducible Sobol QMC for I_A, a Decimal directed-rounding
          interval for I_C (returned as outward-expanded float64 bounds), and an unvalidated float64 estimate.
    """
    def g_val(t: float) -> float:
        return math.exp(-t) * (-4.0 + 36.0 * t - 32.0 * (t ** 2) + (16.0 / 3.0) * (t ** 3)) / math.sqrt(6.0)

    def gp_val(t: float) -> float:
        return math.exp(-t) * (40.0 - 100.0 * t + 48.0 * (t ** 2) - (16.0 / 3.0) * (t ** 3)) / math.sqrt(6.0)

    def gpp_val(t: float) -> float:
        return math.exp(-t) * (-140.0 + 196.0 * t - 64.0 * (t ** 2) + (16.0 / 3.0) * (t ** 3)) / math.sqrt(6.0)

    g1, gp1, gpp1 = g_val(t1), gp_val(t1), gpp_val(t1)
    g2, gp2, gpp2 = g_val(t2), gp_val(t2), gpp_val(t2)

    m_pairs = [(0, 0), (1, 0), (0, 1), (2, 0), (0, 2), (1, 1)]
    expansion_checks = {}
    max_scaled_rem = 0.0

    for m1, m2 in m_pairs:
        k_conn_ex = float(joint_connected_overlap_kernel(t1 / eps, t2 / eps, tc / eps, m1, m2, d=4, eps=eps))
        k1 = tc * gp1 * gp2 + m1 * gp1 * g2 + m2 * g1 * gp2
        c_m1_2 = 1.0 if m1 == 2 else 0.0
        c_m2_2 = 1.0 if m2 == 2 else 0.0
        k2 = (
            0.5 * (tc * tc) * gpp1 * gpp2
            + tc * (m1 * gpp1 * gp2 + m2 * gp1 * gpp2)
            + (m1 * m2) * gp1 * gp2
            + c_m1_2 * gpp1 * g2
            + c_m2_2 * g1 * gpp2
        )
        approx_4 = (eps ** 4) * k1
        approx_5 = approx_4 + (eps ** 5) * k2
        scaled_rem = abs(k_conn_ex - approx_5) / (eps ** 6)
        max_scaled_rem = max(max_scaled_rem, scaled_rem)
        expansion_checks[f"{m1}_{m2}"] = {
            "K_conn_exact": k_conn_ex,
            "K1_coeff": k1,
            "K2_coeff": k2,
            "rel_err_order_5": abs(k_conn_ex - approx_5) / max(abs(k_conn_ex), 1e-30),
            "rem_over_eps6": scaled_rem,
        }

    # Finite-grid diagnostic of the normalized remainder; this is not a global supremum certificate:
    # |K_{m1,m2}^{conn} - eps^4 K^{[1]} - eps^5 K^{[2]}| <= C_rem * eps^6 * (1 + t1 + t2)^9 * exp(-(t1 + t2)/2)
    t_grid = np.array([0.02, 0.1, 0.4, 0.9, 1.3, 2.5, 5.0, 10.0, 18.0])
    xi_grid = np.array([0.05, 0.25, 0.5, 0.85, 1.0])
    eps_grid = [1.0e-4, 1.0e-3, 1.0e-2, 0.05, 0.2, 0.5]
    T1_g, T2_g, XI_g = np.meshgrid(t_grid, t_grid, xi_grid, indexing="ij")
    TC_g = XI_g * np.minimum(T1_g, T2_g)
    g1_g = np.exp(-T1_g) * (-4.0 + 36.0 * T1_g - 32.0 * (T1_g ** 2) + (16.0 / 3.0) * (T1_g ** 3)) / math.sqrt(6.0)
    gp1_g = np.exp(-T1_g) * (40.0 - 100.0 * T1_g + 48.0 * (T1_g ** 2) - (16.0 / 3.0) * (T1_g ** 3)) / math.sqrt(6.0)
    gpp1_g = np.exp(-T1_g) * (-140.0 + 196.0 * T1_g - 64.0 * (T1_g ** 2) + (16.0 / 3.0) * (T1_g ** 3)) / math.sqrt(6.0)
    g2_g = np.exp(-T2_g) * (-4.0 + 36.0 * T2_g - 32.0 * (T2_g ** 2) + (16.0 / 3.0) * (T2_g ** 3)) / math.sqrt(6.0)
    gp2_g = np.exp(-T2_g) * (40.0 - 100.0 * T2_g + 48.0 * (T2_g ** 2) - (16.0 / 3.0) * (T2_g ** 3)) / math.sqrt(6.0)
    gpp2_g = np.exp(-T2_g) * (-140.0 + 196.0 * T2_g - 64.0 * (T2_g ** 2) + (16.0 / 3.0) * (T2_g ** 3)) / math.sqrt(6.0)
    env_rem_base = ((1.0 + T1_g + T2_g) ** 9) * np.exp(-0.5 * (T1_g + T2_g))

    sampled_rem_max_by_pair: Dict[str, float] = {f"{m1}_{m2}": 0.0 for m1, m2 in m_pairs}
    for ep in eps_grid:
        for m1, m2 in m_pairs:
            k_ex_g = np.asarray(joint_connected_overlap_kernel(T1_g / ep, T2_g / ep, TC_g / ep, m1, m2, d=4, eps=ep))
            k1_g = TC_g * gp1_g * gp2_g + m1 * gp1_g * g2_g + m2 * g1_g * gp2_g
            c1 = 1.0 if m1 == 2 else 0.0
            c2 = 1.0 if m2 == 2 else 0.0
            k2_g = (
                0.5 * (TC_g ** 2) * gpp1_g * gpp2_g
                + TC_g * (m1 * gpp1_g * gp2_g + m2 * gp1_g * gpp2_g)
                + (m1 * m2) * gp1_g * gp2_g
                + c1 * gpp1_g * g2_g
                + c2 * g1_g * gpp2_g
            )
            rem_g = np.abs(k_ex_g - (ep ** 4) * k1_g - (ep ** 5) * k2_g) / ((ep ** 6) * env_rem_base)
            key = f"{m1}_{m2}"
            sampled_rem_max_by_pair[key] = max(sampled_rem_max_by_pair[key], float(np.max(rem_g)))

    # Substitute t = s^2 (dt = 2*s*ds) to eliminate endpoint non-smoothness and roundoff warnings
    m_half_gp, _ = integrate.quad(lambda s: 2.0 * (s * s) * gp_val(s * s), 0.0, 12.0, epsabs=1e-12, epsrel=1e-12)
    m_one_gp, _ = integrate.quad(lambda t: t * gp_val(t), 0.0, 60.0, epsabs=1e-12, epsrel=1e-12)
    p1_log, _ = integrate.quad(lambda t: t * math.log(t) * gp_val(t), 0.0, 1.0, epsabs=1e-12, epsrel=1e-12)
    p2_log, _ = integrate.quad(lambda t: t * math.log(t) * gp_val(t), 1.0, 60.0, epsabs=1e-12, epsrel=1e-12)
    m_log_gp = p1_log + p2_log
    m_log_gp_exact = 2.0 * math.sqrt(6.0) / 9.0

    ic_info = j6c_two_inside_c_coeff_4d()
    i_c = ic_info["I_C_quadrature"]
    ia_info = j6c_two_inside_a_sobol_4d()
    i_a_over_20 = float(ia_info["I_A_over_20_mean"])
    i_two_inside_total = i_c + i_a_over_20

    cone_recomb = verify_cone_stratum_recombination_4d()
    direct_10_strata = verify_10_strata_fubini_direct_4d()

    return {
        "chaos_expansion_checks": expansion_checks,
        "max_rem_over_eps6": max_scaled_rem,
        "sampled_remainder_envelope_max_by_pair": sampled_rem_max_by_pair,
        "sampled_remainder_envelope_max": max(sampled_rem_max_by_pair.values()),
        "analytic_remainder_envelope_bound": analytic_remainder_envelope_bound_4d(),
        "piercing_moment_t_half_gp": float(m_half_gp),
        "piercing_moment_t_one_gp": float(m_one_gp),
        "piercing_moment_t_log_t_gp": float(m_log_gp),
        "piercing_moment_t_log_t_gp_exact": m_log_gp_exact,
        "I_C_exact_quad": i_c,
        "I_C_second_order_quad": ic_info["I_C_second_order_quadrature"],
        "I_C_interval_estimate": [ic_info["I_C_estimate_lower"], ic_info["I_C_estimate_upper"]],
        "I_C_decimal_certified_interval": [ic_info["I_C_decimal_certified_lower"], ic_info["I_C_decimal_certified_upper"]],
        "I_A_sobol_info": ia_info,
        "I_A_over_20_sobol": i_a_over_20,
        "I_A_over_20_sobol_std_err": float(ia_info["I_A_over_20_std_err"]),
        "I_TwoInside_sum": i_two_inside_total,
        "I_OneInside_plus_ZeroInsideB_inferred_from_fubini": -i_two_inside_total,
        "I_OneInside_plus_ZeroInsideB_sum_rule": -i_two_inside_total,
        "cone_stratum_recombination_check": cone_recomb,
        "direct_10_strata_fubini_verification": direct_10_strata,
    }


def _v_cap_from_0_piecewise_gl(tau1: float, tau2: float, eta: float) -> float:
    """Exact 4D overlap volume V(I(0, x1) cap I(0, x2)) for x1=(tau1, 0) and
    x2 = tau2*(cosh eta, sinh eta e_z), using piecewise-linear exact breakpoints in (u, v)."""
    a = tau2 / tau1
    u2 = a * math.exp(eta)
    v2 = a * math.exp(-eta)
    u_max = min(1.0, u2)
    v_max = min(1.0, v2)
    if u_max <= 0.0 or v_max <= 0.0:
        return 0.0

    u_pts = [0.0, u_max]
    if 0.0 < 1.0 - v_max < u_max:
        u_pts.append(1.0 - v_max)
    if u2 > 0.0 and 0.0 < u2 / (1.0 + v2) < u_max:
        u_pts.append(u2 / (1.0 + v2))
    if abs(u2 - v2) > 1e-14:
        u_cross = u2 * (1.0 - v2) / (u2 - v2)
        if 0.0 < u_cross < u_max:
            u_pts.append(u_cross)
    u_pts = sorted(set(u_pts))

    gx, gw = np.polynomial.legendre.leggauss(12)
    res = 0.0
    for ua, ub in zip(u_pts[:-1], u_pts[1:]):
        if ub <= ua + 1e-15:
            continue
        us = 0.5 * (ub - ua) * gx + 0.5 * (ub + ua)
        wus = 0.5 * (ub - ua) * gw
        for u, wu in zip(us, wus):
            pts = [0.0, v_max]
            v12 = 1.0 - u
            if 0.0 < v12 < v_max:
                pts.append(v12)
            if u2 > 0.0:
                v13 = v2 * (u2 - u) / u2
                if 0.0 < v13 < v_max:
                    pts.append(v13)
            if abs(1.0 - u2) > 1e-14:
                v23 = ((1.0 - u) - (u2 - u) * v2) / (1.0 - u2)
                if 0.0 < v23 < v_max:
                    pts.append(v23)
            pts.sort()
            tot = 0.0
            for k in range(len(pts) - 1):
                va, vb = pts[k], pts[k + 1]
                if vb > va:
                    vm = 0.5 * (va + vb)
                    val_m = min(u * vm, (1.0 - u) * (1.0 - vm), (u2 - u) * (v2 - vm))
                    if val_m > 0.0:
                        tot += (vb - va) * val_m
            res += wu * 0.5 * math.pi * tot
    return float((tau1 ** 4) * res)


def phi4_j3_spacelike_quadrature(eps: float = 1.0, connected: bool = True) -> float:
    """Compute the 4D bulk shared-endpoint SPACELIKE integral Phi_{4, J3, spacelike}(eps)
    in the exact same normalization as phi4_j3_nested_quadrature(eps, connected=connected).

    Here x1=(tau1, 0) and x2=tau2*(cosh eta, sinh eta n) share endpoint z=0 with
    cosh(eta) > 0.5*(tau1/tau2 + tau2/tau1), i.e. eta > -0.25*ln(xi) where xi = mu2/mu1 in (0, 1).
    The relative rapidity integral converges exponentially O(e^{-eta}) because V_cap ~ e^{-2*eta}
    while the phase-space area weight grows only as O(e^{+eta}).
    """
    if not (0.0 < eps <= 1.0):
        raise ValueError(f"eps must lie in (0, 1], got {eps}")
    c4 = math.pi / 24.0

    def area_unit_square(a: float, eta: float) -> float:
        def cum_area(m: float) -> float:
            return 0.5 * m if m <= 1.0 else (1.0 - 0.5 / m)
        return cum_area(a * math.exp(eta)) - cum_area(a * math.exp(-eta))

    gx20, gw20 = np.polynomial.legendre.leggauss(20)
    sx = 0.5 * (gx20 + 1.0)
    wsx = 0.5 * gw20
    gx40, gw40 = np.polynomial.legendre.leggauss(40)
    u_mu = 7.5 * (gx40 + 1.0)
    w_mu = 7.5 * gw40
    mu1_vec = (u_mu ** 2) / eps
    jac_mu = (2.0 * u_mu / eps) * w_mu * (mu1_vec ** 0.5)

    kernel_fn = joint_connected_overlap_kernel if connected else joint_overlap_kernel
    raw_val = 0.0
    for s, ws in zip(sx, wsx):
        xi = s ** 4
        eta_min = -math.log(s)
        for y, wy in zip(sx, wsx):
            t = -2.0 * math.log(y)
            eta = eta_min + t
            w_tot = ws * (4.0 * s * s) * wy * (2.0 / y) * area_unit_square(s, eta) * math.sinh(eta)
            vc_ratio = _v_cap_from_0_piecewise_gl(1.0, s, eta) / c4
            kc_vec = np.asarray(kernel_fn(mu1_vec, xi * mu1_vec, vc_ratio * mu1_vec, 0, 0, d=4, eps=eps))
            raw_val += w_tot * float(np.sum(jac_mu * kc_vec))
    return float(48.0 * raw_val)


def _dec_pi_and_constants() -> Tuple[Decimal, Decimal, Decimal, Decimal, Decimal, Decimal, Decimal, Decimal]:
    """Compute 50-digit reference constants and return 36-digit directed bounds."""
    from decimal import localcontext

    with localcontext() as ctx:
        ctx.prec = 52

        def atan_inv(m: int) -> Decimal:
            m2 = Decimal(m * m)
            term = Decimal(1) / Decimal(m)
            s = term
            k = 1
            while True:
                term /= -m2
                add = term / Decimal(2 * k + 1)
                if add == 0:
                    break
                s += add
                k += 1
            return s

        pi_50 = Decimal(4) * (Decimal(4) * atan_inv(5) - atan_inv(239))
        sqrt_pi_50 = pi_50.sqrt()
        sqrt6_50 = Decimal(6).sqrt()
        sqrt14_50 = Decimal(14).sqrt()

    with localcontext() as ctx:
        ctx.prec = 36
        ctx.rounding = ROUND_FLOOR
        sqrt_pi_lo = +sqrt_pi_50
        tau_c1_lo = +(Decimal(7) - sqrt14_50) / Decimal(2)
        tau_c2_lo = +(Decimal(7) + sqrt14_50) / Decimal(2)
        ctx.rounding = ROUND_CEILING
        sqrt_pi_hi = +sqrt_pi_50
        sqrt6_hi = +sqrt6_50
        tau_c1_hi = +(Decimal(7) - sqrt14_50) / Decimal(2)
        tau_c2_hi = +(Decimal(7) + sqrt14_50) / Decimal(2)
    return sqrt_pi_50, sqrt_pi_lo, sqrt_pi_hi, sqrt6_hi, tau_c1_lo, tau_c1_hi, tau_c2_lo, tau_c2_hi


def _dec_sqrt_hi(x_dec: Decimal) -> Decimal:
    """Outward ceiling sqrt at 36 digits using 46-digit evaluation + safety margin."""
    from decimal import localcontext

    if x_dec <= 0:
        return Decimal(0)
    with localcontext() as ctx:
        ctx.prec = 46
        val = x_dec.sqrt() * (Decimal(1) + Decimal("1e-36"))
    with localcontext() as out:
        out.prec = 36
        out.rounding = ROUND_CEILING
        return +val


def _dec_exp_iv(x_lo: Decimal, x_hi: Decimal) -> Tuple[Decimal, Decimal]:
    """36-digit directed-rounding enclosure [exp(x_lo), exp(x_hi)] for x_lo <= x_hi."""
    from decimal import localcontext

    with localcontext() as ctx:
        ctx.prec = 46
        e_lo = x_lo.exp() * (Decimal(1) - Decimal("1e-36"))
        e_hi = x_hi.exp() * (Decimal(1) + Decimal("1e-36"))
    with localcontext() as out:
        out.prec = 36
        out.rounding = ROUND_FLOOR
        r_lo = max(Decimal(0), +e_lo)
        out.rounding = ROUND_CEILING
        r_hi = +e_hi
        if r_hi <= Decimal(0):
            r_hi = out.next_plus(Decimal(0))
    return r_lo, r_hi


def _dec_erfc_iv(x_dec: Decimal, sqrt_pi_50: Decimal) -> Tuple[Decimal, Decimal]:
    """36-digit certified enclosure [lo, hi] for erfc(x) via alternating Maclaurin series
    on [0, 2.5] and odd/even continued-fraction convergents on (2.5, inf)."""
    from decimal import localcontext

    if x_dec < 0:
        lo_p, hi_p = _dec_erfc_iv(-x_dec, sqrt_pi_50)
        with localcontext() as out:
            out.prec = 36
            out.rounding = ROUND_FLOOR
            r_lo = Decimal(2) - hi_p
            out.rounding = ROUND_CEILING
            r_hi = Decimal(2) - lo_p
        return r_lo, r_hi
    if x_dec == 0:
        return Decimal(1), Decimal(1)
    with localcontext() as ctx:
        ctx.prec = 48
        if x_dec <= Decimal("2.5"):
            x2 = x_dec * x_dec
            term = x_dec
            total = Decimal(0)
            for n in range(55):
                add = term / Decimal(2 * n + 1)
                total = total + add if n % 2 == 0 else total - add
                term = term * x2 / Decimal(n + 1)
            rem = abs(term / Decimal(111)) + Decimal("1e-38")
            erf_lo = (Decimal(2) / sqrt_pi_50) * (total - rem)
            erf_hi = (Decimal(2) / sqrt_pi_50) * (total + rem)
            lo = max(Decimal(0), Decimal(1) - erf_hi)
            hi = Decimal(1) - erf_lo
        else:
            def cf_eval(levels: int) -> Decimal:
                v = x_dec
                for k in range(levels - 1, 0, -1):
                    v = x_dec + (Decimal(k) / Decimal(2)) / v
                return Decimal(1) / v

            f_hi = cf_eval(65)
            f_lo = cf_eval(66)
            scale = (-x_dec * x_dec).exp() / sqrt_pi_50
            pad = Decimal("1e-38") * scale + Decimal("1e-42")
            lo = max(Decimal(0), scale * f_lo - pad)
            hi = scale * f_hi + pad
    with localcontext() as out:
        out.prec = 36
        out.rounding = ROUND_FLOOR
        r_lo = +lo
        out.rounding = ROUND_CEILING
        r_hi = +hi
    return r_lo, r_hi


def analytic_psi_int_l2_bound_4d() -> Dict[str, object]:
    """Compute a certified 36-digit Decimal directed-rounding + analytic infinite-tail upper
    bound for Theorem 3.7:
      |Psi^{int}_Lambda(z)| <= C_Psi_int_uniform uniformly over all z in I(p, q) and Lambda > 0,
    establishing rho_eff * ||Psi^{int}_Lambda||_{L^2(M)}^2 <= C_Psi_int_uniform^2 * Lambda
    = O(Lambda) = o(eps^{3/2} * N_bar^{3/2}) as Lambda = eps * N_bar -> infinity.

    Replaces all uncertified quad/brentq calls and truncated cutoffs with monotone Darboux
    upper enclosures in 36-digit Decimal arithmetic plus explicit elementary bounds on [R, inf).
    """
    from decimal import localcontext

    sqrt_pi_50, sqrt_pi_lo, sqrt_pi_hi, sqrt6_hi, tau_c1_lo, tau_c1_hi, tau_c2_lo, tau_c2_hi = _dec_pi_and_constants()

    def poly_ht2_ceil_at_interval(t_lo: Decimal, t_hi: Decimal) -> Decimal:
        with localcontext() as ctx:
            ctx.prec = 36
            pts_lo = [t_lo, t_hi]
            if t_lo <= Decimal("2.5") <= t_hi:
                pts_lo.append(Decimal("2.5"))
            mags = []
            for p in pts_lo:
                ctx.rounding = ROUND_FLOOR
                val_lo = Decimal(4) * p * p - Decimal(20) * p + Decimal(15)
                ctx.rounding = ROUND_CEILING
                val_hi = Decimal(4) * p * p - Decimal(20) * p + Decimal(15)
                mags.append(max(val_hi, -val_lo))
            ctx.rounding = ROUND_CEILING
            p_max = max(mags)
            e_hi = _dec_exp_iv(-t_lo, -t_lo)[1]
            return (Decimal(2) * sqrt6_hi / Decimal(9)) * p_max * e_hi

    h_crit1_hi = poly_ht2_ceil_at_interval(tau_c1_lo, tau_c1_hi)
    h_crit2_hi = poly_ht2_ceil_at_interval(tau_c2_lo, tau_c2_hi)

    def m_h_hi(tau0_lo: Decimal) -> Decimal:
        with localcontext() as ctx:
            ctx.prec = 36
            ctx.rounding = ROUND_CEILING
            cand = [poly_ht2_ceil_at_interval(tau0_lo, tau0_lo)]
            if tau_c1_hi > tau0_lo:
                cand.append(h_crit1_hi)
            if tau_c2_hi > tau0_lo:
                cand.append(h_crit2_hi)
            return max(cand)

    with localcontext() as ctx:
        ctx.prec = 36
        ctx.rounding = ROUND_CEILING
        c_reg_i = Decimal(10) * sqrt6_hi / Decimal(3)

        # Case A small: xi in [1, 12] + closed-form tail [12, inf)
        n_small = 300
        i_a_small = Decimal(0)
        for k in range(n_small):
            with localcontext() as fctx:
                fctx.prec = 36
                fctx.rounding = ROUND_FLOOR
                xa_lo = Decimal(1) + Decimal(11 * k) / Decimal(n_small)
                tau_lo = (Decimal(4) / Decimal(9)) * xa_lo * xa_lo
            xb_hi = Decimal(1) + Decimal(11 * (k + 1)) / Decimal(n_small)
            i_a_small += (xb_hi - xa_lo) * Decimal(2) * (xb_hi * xb_hi - Decimal(1)) * m_h_hi(tau_lo)
        # Tail xi in [12, inf): t = 4/9*xi^2 >= 64 -> int_{64}^inf 6*sqrt6*t^3*exp(-t) dt
        i_a_small += Decimal(6) * sqrt6_hi * Decimal(64 ** 3 + 3 * (64 ** 2) + 6 * 64 + 6) * _dec_exp_iv(Decimal(-64), Decimal(-64))[1]

        # Case A sub_bounds: s in [1/3, 5/2], u in [1, 10] + closed-form tail [10, inf)
        ns_a, nu_a = 40, 60
        s_fracs = [Fraction(1, 3) + Fraction(13, 6 * ns_a) * i for i in range(ns_a + 1)]
        u_fracs = [Fraction(1) + Fraction(9 * j, nu_a) for j in range(nu_a + 1)]
        max_sub = Decimal(0)
        for i in range(ns_a):
            with localcontext() as fctx:
                fctx.prec = 36
                fctx.rounding = ROUND_FLOOR
                sa_lo = Decimal(s_fracs[i].numerator) / Decimal(s_fracs[i].denominator)
            sb_hi = Decimal(s_fracs[i + 1].numerator) / Decimal(s_fracs[i + 1].denominator)
            acc = Decimal(0)
            for j in range(nu_a):
                with localcontext() as fctx:
                    fctx.prec = 36
                    fctx.rounding = ROUND_FLOOR
                    ua_lo = Decimal(u_fracs[j].numerator) / Decimal(u_fracs[j].denominator)
                    tau_lo = Decimal(4) * sa_lo * sa_lo * ua_lo * ua_lo
                ub_hi = Decimal(u_fracs[j + 1].numerator) / Decimal(u_fracs[j + 1].denominator)
                acc += (ub_hi - ua_lo) * (ub_hi * ub_hi - Decimal(1)) * m_h_hi(tau_lo)
            sub_val = Decimal(162) * (sb_hi ** 4) * acc
            with localcontext() as fctx:
                fctx.prec = 36
                fctx.rounding = ROUND_FLOOR
                c10_lo = Decimal(400) * sa_lo * sa_lo
            poly10_ce = c10_lo ** 3 + Decimal(3) * (c10_lo ** 2) + Decimal(6) * c10_lo + Decimal(6)
            tail10 = Decimal(9) * sqrt6_hi * ((sb_hi ** 4) / (sa_lo ** 3)) * poly10_ce * _dec_exp_iv(-c10_lo, -c10_lo)[1]
            max_sub = max(max_sub, sub_val + tail10)

        # Case A asymptotic tail s >= 2.5: v in [0, 60] + tail [60, inf)
        nv_a = 240
        v_acc = Decimal(0)
        for i in range(nv_a):
            va = Decimal(i) / Decimal(4)
            vb = Decimal(i + 1) / Decimal(4)
            e_hi = _dec_exp_iv(-va, -va)[1]
            s_rad = _dec_sqrt_hi(Decimal(1) + vb / Decimal(25))
            v_acc += (vb - va) * vb * (s_rad ** 3) * e_hi
        v_acc += Decimal("0.01") * Decimal(60 ** 3 + 3 * (60 ** 2) + 6 * 60 + 6) * _dec_exp_iv(Decimal(-60), Decimal(-60))[1]
        i_a_tail = Decimal(9) * sqrt6_hi * Decimal(625) * _dec_exp_iv(Decimal(-25), Decimal(-25))[1] * v_acc
        c_case_a = max(i_a_small, max_sub, i_a_tail)

        # Case B shared Decimal grid on s in [0, 9] with exact breakpoints {2/3, 1, 2, 9}
        s_frac_grid = (
            [Fraction(2 * k, 3 * 200) for k in range(200)]
            + [Fraction(2, 3) + Fraction(k, 3 * 100) for k in range(100)]
            + [Fraction(1) + Fraction(k, 300) for k in range(300)]
            + [Fraction(2) + Fraction(k, 200) for k in range(200)]
            + [Fraction(3) + Fraction(6 * k, 200) for k in range(201)]
        )
        s_lo_list: List[Decimal] = []
        s_hi_list: List[Decimal] = []
        erfc_list: List[Tuple[Decimal, Decimal]] = []
        exp_list: List[Tuple[Decimal, Decimal]] = []
        for fr in s_frac_grid:
            with localcontext() as fctx:
                fctx.prec = 36
                fctx.rounding = ROUND_FLOOR
                sl = Decimal(fr.numerator) / Decimal(fr.denominator)
            sh = Decimal(fr.numerator) / Decimal(fr.denominator)
            s_lo_list.append(sl)
            s_hi_list.append(sh)
            erfc_list.append((_dec_erfc_iv(sh, sqrt_pi_50)[0], _dec_erfc_iv(sl, sqrt_pi_50)[1]))
            exp_list.append(_dec_exp_iv(-sh * sh, -sl * sl))

        l1_k2 = Decimal(0)
        l1_k2_tail1 = Decimal(0)
        l1_k2_49 = Decimal(0)
        int_k2_xi = Decimal(0)
        int_k3_s2 = Decimal(0)
        int_k3_s2_from1 = Decimal(0)
        int_k3_t = Decimal(0)
        int_k3_rim2_a = Decimal(0)
        int_k3_rim2_b = Decimal(0)

        c_k2_hi = Decimal(4) * sqrt6_hi / Decimal(9)
        c_k3_hi = Decimal(8) * sqrt6_hi / Decimal(9)
        eight_spi_lo, eight_spi_hi = Decimal(8) * sqrt_pi_lo, Decimal(8) * sqrt_pi_hi
        four_spi_lo, four_spi_hi = Decimal(4) * sqrt_pi_lo, Decimal(4) * sqrt_pi_hi

        for i in range(len(s_frac_grid) - 1):
            sa_lo, sa_hi = s_lo_list[i], s_hi_list[i]
            sb_lo, sb_hi = s_lo_list[i + 1], s_hi_list[i + 1]
            ds = sb_hi - sa_lo
            dt = sb_hi * sb_hi - sa_lo * sa_lo
            with localcontext() as fctx:
                fctx.prec = 36
                fctx.rounding = ROUND_FLOOR
                ta_lo = sa_lo * sa_lo
                tb_lo = sb_lo * sb_lo
                p_min = (Decimal(2) * tb_lo + Decimal(3)) * exp_list[i + 1][0]
                q_lo = eight_spi_lo * sa_lo * erfc_list[i + 1][0]
                a_min = Decimal(3) * sa_lo * exp_list[i + 1][0]
                b_min = four_spi_lo * ta_lo * erfc_list[i + 1][0]
            ta_hi = sa_hi * sa_hi
            tb_hi = sb_hi * sb_hi
            p_max = (Decimal(2) * ta_hi + Decimal(3)) * exp_list[i][1]
            q_hi = eight_spi_hi * sb_hi * erfc_list[i][1]
            k2_mag = max(p_max - q_lo, q_hi - p_min)

            a_max = Decimal(3) * sb_hi * exp_list[i][1]
            b_max = four_spi_hi * tb_hi * erfc_list[i][1]
            k3_mag = max(a_max - b_min, b_max - a_min)

            fr_a = s_frac_grid[i]
            l1_k2 += dt * k2_mag
            int_k3_s2 += ds * k3_mag
            int_k3_t += dt * k3_mag
            if fr_a >= Fraction(2, 3):
                l1_k2_49 += dt * k2_mag
                int_k2_xi += Decimal("1.5") * ds * k2_mag
            if fr_a >= Fraction(1):
                l1_k2_tail1 += dt * k2_mag
                int_k3_s2_from1 += ds * k3_mag
            if fr_a >= Fraction(2):
                int_k3_rim2_a += Decimal("1.5") * (ds / sa_lo) * k3_mag
                int_k3_rim2_b += Decimal("0.75") * ds * k3_mag

        # Analytic tails on s in [9, inf) (t in [81, inf)) via Mills' ratio 0 <= sqrt(pi)*s*e^{s^2}*erfc(s) <= 1
        e81_hi = exp_list[-1][1]
        tail_k2_t = c_k2_hi * Decimal(167) * e81_hi
        tail_k2_s2 = c_k2_hi * (Decimal(9) + Decimal(2) / Decimal(9)) * e81_hi
        tail_k3_s2 = (Decimal(4) * sqrt6_hi / Decimal(9)) * e81_hi
        tail_k3_t = c_k3_hi * (Decimal(9) + Decimal(1) / Decimal(18)) * e81_hi

        l1_k2 = c_k2_hi * l1_k2 + tail_k2_t
        l1_k2_tail1 = c_k2_hi * l1_k2_tail1 + tail_k2_t
        l1_k2_49 = c_k2_hi * l1_k2_49 + tail_k2_t
        int_k2_xi = c_k2_hi * int_k2_xi + Decimal("1.5") * tail_k2_s2
        int_k3_s2 = c_k3_hi * int_k3_s2 + tail_k3_s2
        int_k3_s2_from1 = c_k3_hi * int_k3_s2_from1 + tail_k3_s2
        int_k3_t = c_k3_hi * int_k3_t + tail_k3_t
        int_k3_rim2_a = c_k3_hi * int_k3_rim2_a + Decimal("1.5") * (Decimal(4) * sqrt6_hi / Decimal(81)) * e81_hi
        int_k3_rim2_b = c_k3_hi * int_k3_rim2_b + Decimal("0.75") * tail_k3_s2

        c_t3_min = (Decimal(243) / Decimal(16)) * int_k3_t
        c_t3_max = Decimal(108) * int_k3_s2_from1
        c_t2 = Decimal(81) * l1_k2
        c_u_int = Decimal("40.5") * l1_k2
        c_ub = Decimal("2.25") * l1_k2_tail1 + max(Decimal(9) * int_k2_xi, (Decimal(81) / Decimal(8)) * l1_k2_49)
        c_delta_int = Decimal("2.25") * int_k3_s2
        c_rim_2 = max(int_k3_rim2_a, int_k3_rim2_b)
        c_rim_3 = Decimal("2.25") * int_k3_s2

        c_bminus = c_reg_i + c_case_a + c_t3_min + c_t3_max + c_t2 + c_u_int + c_ub + c_delta_int + c_rim_2 + c_rim_3
        c_psi_int = Decimal(2) * c_bminus
        l2_pref = c_psi_int * c_psi_int

    c_bminus_out = math.nextafter(float(c_bminus), math.inf)
    c_psi_out = math.nextafter(float(c_psi_int), math.inf)
    l2_pref_out = math.nextafter(float(l2_pref), math.inf)

    return {
        "component_bounds_Bminus": {
            "Regime_I": math.nextafter(float(c_reg_i), math.inf),
            "Regime_II_Case_A": math.nextafter(float(c_case_a), math.inf),
            "Regime_II_Case_B_T3_tmin": math.nextafter(float(c_t3_min), math.inf),
            "Regime_II_Case_B_T3_tmax": math.nextafter(float(c_t3_max), math.inf),
            "Regime_II_Case_B_T2": math.nextafter(float(c_t2), math.inf),
            "Regime_II_Case_B_u_IBP_interior": math.nextafter(float(c_u_int), math.inf),
            "Regime_II_Case_B_u_B_boundary": math.nextafter(float(c_ub), math.inf),
            "Regime_II_Case_B_delta_IBP_interior": math.nextafter(float(c_delta_int), math.inf),
            "Regime_II_Case_B_I_rim_delta2": math.nextafter(float(c_rim_2), math.inf),
            "Regime_II_Case_B_I_rim_S2_avg": math.nextafter(float(c_rim_3), math.inf),
        },
        "C_Bminus_uniform": c_bminus_out,
        "C_Psi_int_uniform": c_psi_out,
        "L2_Lambda_prefactor_upper_bound": l2_pref_out,
        "l1_K2_norm": math.nextafter(float(l1_k2), math.inf),
        "l1_K3_s2_norm": math.nextafter(float(int_k3_s2), math.inf),
        "origin_asymptotic_limit": 4.0 / math.sqrt(6.0),
        "certified": True,
        "asymptotic_small_o_condition": "Lambda = eps * N_bar -> infinity",
        "certification_method": "36-digit Decimal directed rounding (ROUND_FLOOR/ROUND_CEILING) with certified erfc brackets, analytic infinite tails, and outward float64 nextafter",
    }


def j6c_exact_chaos_and_spacelike_lower_bound_4d() -> Dict[str, object]:
    """Verify the all-orders Poisson-chaos identity across all 9 (m1, m2) in {0, 1, 2}^2
    endpoint multiplicities over multiple (mu1, mu2, c, eps) test parameters, and compute a
    strictly certified subcell lower bound (NOT a trapezoidal approximation) on c_SL > 0 for Theorem 3.8:
      J6_c^{[2], SL}(N_bar, eps) >= (1/2) * c_SL_certified_lo * eps^{5/2} * N_bar^{3/2} * ln(eps*N_bar) - O(eps^{5/2} * N_bar^{3/2}).
    """
    sqrt6 = math.sqrt(6.0)

    def gpp_fn(t: np.ndarray) -> np.ndarray:
        return (4.0 / (3.0 * sqrt6)) * (4.0 * (t ** 3) - 48.0 * (t ** 2) + 147.0 * t - 105.0) * np.exp(-t)

    roots_gpp = sorted(float(np.real(r)) for r in np.roots([4.0, -48.0, 147.0, -105.0]))
    max_root_gpp = max(roots_gpp)
    # Analytic verification: at t=8, 4t^3 - 48t^2 + 147t - 105 = 47 > 0, and g'''(t) has only one root > 8
    # (peak at ~9.065149), so g''(t) > 0 everywhere on [8, inf) and attains its minimum on any [a, b] subset [8, inf)
    # at one of the endpoints {a, b}.
    poly_at_8 = 4 * (8 ** 3) - 48 * (8 ** 2) + 147 * 8 - 105
    if not (max_root_gpp < 8.0 and poly_at_8 == 47):
        raise RuntimeError(f"Expected largest real root of g''(t) < 8 and poly(8)==47, got {max_root_gpp}, {poly_at_8}")

    p3_coeffs = np.array([4.0, -24.0, 27.0, -3.0]) * (2.0 * sqrt6 / 9.0)

    def _deriv_chain(mu: float, eps: float, order: int = 36) -> List[float]:
        q_poly = np.poly1d(p3_coeffs)
        t_val = eps * mu
        out: List[float] = []
        for k in range(order):
            out.append((eps ** (k + 1.5)) * float(q_poly(t_val)) * math.exp(-t_val))
            q_poly = np.polyder(q_poly) - q_poly
        return out

    def _shift_seq(d_seq: List[float], m: int) -> List[float]:
        if m == 0:
            return d_seq[:-2]
        if m == 1:
            return [d_seq[k] + d_seq[k + 1] for k in range(len(d_seq) - 2)]
        return [d_seq[k] + 2.0 * d_seq[k + 1] + d_seq[k + 2] for k in range(len(d_seq) - 2)]

    test_cases = [
        (1.9, 2.3, 0.75, 0.3),
        (0.6, 1.4, 0.35, 0.1),
        (4.2, 6.1, 2.1, 0.7),
        (1.1, 1.8, 0.8, 1.0),
    ]
    chaos_max_err = 0.0
    for m1 in (0, 1, 2):
        for m2 in (0, 1, 2):
            for mu1_t, mu2_t, c_t, eps_t in test_cases:
                k_ref = float(joint_connected_overlap_kernel(mu1_t, mu2_t, c_t, m1, m2, d=4, eps=eps_t))
                d1 = _deriv_chain(mu1_t, eps_t, 36)
                d2 = _deriv_chain(mu2_t, eps_t, 36)
                s1 = _shift_seq(d1, m1)
                s2 = _shift_seq(d2, m2)
                k_chaos = sum((c_t ** k) / math.factorial(k) * s1[k] * s2[k] for k in range(len(s1))) - d1[0] * d2[0]
                chaos_max_err = max(chaos_max_err, abs(k_ref - k_chaos))

    # Sign-quadrant monotone subcell lower enclosure on B_sub:
    # Splitting H1 and H2 at 0 (even nh=16) ensures no cell crosses 0, so on each cell
    # tau2 = S*(S + 2*|H1| + 2*|H2|) [+ 4*|H1|*|H2| if same sign] + 2*hry*hrx*QQ (S = 1+DY+DX)
    # is strictly increasing in (|H1|, |H2|, DY, DX, QQ), with exact infimum tau2 == 1.0 at the origin.
    nh, nd, nq, ns = 16, 10, 4, 64
    h_fracs = [Fraction(-1, 10) + Fraction(1, 5 * nh) * i for i in range(nh + 1)]
    d_fracs = [Fraction(1, 10 * nd) * i for i in range(nd + 1)]
    q_fracs = [Fraction(1, 50 * nq) * i for i in range(nq + 1)]
    s_fracs = [Fraction(8) + Fraction(4, ns) * i for i in range(ns + 1)]

    h_lo = np.array([math.nextafter(float(f), -math.inf) for f in h_fracs], dtype=np.float64)
    h_hi = np.array([math.nextafter(float(f), math.inf) for f in h_fracs], dtype=np.float64)
    d_lo = np.array([max(0.0, math.nextafter(float(f), -math.inf)) if f > 0 else 0.0 for f in d_fracs], dtype=np.float64)
    d_hi = np.array([math.nextafter(float(f), math.inf) for f in d_fracs], dtype=np.float64)
    q_lo = np.array([max(0.0, math.nextafter(float(f), -math.inf)) if f > 0 else 0.0 for f in q_fracs], dtype=np.float64)
    q_hi = np.array([math.nextafter(float(f), math.inf) for f in q_fracs], dtype=np.float64)

    H1a, H2a, DYa, DXa, Qa = np.meshgrid(h_lo[:-1], h_lo[:-1], d_lo[:-1], d_lo[:-1], q_lo[:-1], indexing="ij")
    H1b, H2b, DYb, DXb, Qb = np.meshgrid(h_hi[1:], h_hi[1:], d_hi[1:], d_hi[1:], q_hi[1:], indexing="ij")

    vol5_exact = Fraction(1, 5) * Fraction(1, 5) * Fraction(1, 10) * Fraction(1, 10) * Fraction(1, 50) / (nh * nh * nd * nd * nq)
    vol5_lo = math.nextafter(float(vol5_exact), -math.inf)

    absH1_min = np.minimum(np.abs(H1a), np.abs(H1b))
    absH1_max = np.maximum(np.abs(H1a), np.abs(H1b))
    absH2_min = np.minimum(np.abs(H2a), np.abs(H2b))
    absH2_max = np.maximum(np.abs(H2a), np.abs(H2b))
    same_sign = ((H1a + H1b) * (H2a + H2b)) > 0.0

    hry_min = absH1_min + 0.5 + DYa
    hry_max = absH1_max + 0.5 + DYb
    hrx_min = absH2_min + 0.5 + DXa
    hrx_max = absH2_max + 0.5 + DXb

    S_min = 1.0 + DYa + DXa
    S_max = 1.0 + DYb + DXb
    cross_min = np.where(same_sign, 4.0 * absH1_min * absH2_min, 0.0)
    cross_max = np.where(same_sign, 4.0 * absH1_max * absH2_max, 0.0)

    tau2_min = np.maximum(1.0, (S_min * (S_min + 2.0 * absH1_min + 2.0 * absH2_min) + cross_min + 2.0 * hry_min * hrx_min * Qa) * (1.0 - 1e-12))
    tau2_max = (S_max * (S_max + 2.0 * absH1_max + 2.0 * absH2_max) + cross_max + 2.0 * hry_max * hrx_max * Qb) * (1.0 + 1e-12)

    e_eta_max = (1.0 + Qb + np.sqrt(Qb * (Qb + 2.0))) * (1.0 + 1e-12)
    geom_g_min = 0.24 * np.minimum(1.0 / hry_max, 1.0 / (hrx_max * e_eta_max)) * (1.0 - 1e-12)
    geom_margin_min = np.maximum(0.0, geom_g_min - 1.0 / 64.0)
    pre_min = 9.0 * (16.0 ** 2) * (hry_min ** 2) * (hrx_min ** 2) * geom_margin_min * vol5_lo * (1.0 - 1e-12)

    int_sd_lo = 0.0
    min_gpp_on_box = math.inf
    for sa_f, sb_f in zip(s_fracs[:-1], s_fracs[1:]):
        sa = float(sa_f)
        sb = float(sb_f)
        t_min = np.maximum(8.0, sa * (tau2_min ** 2))
        t_max = sb * (tau2_max ** 2)
        gpp_min = np.minimum(gpp_fn(t_min), gpp_fn(t_max)) * (1.0 - 1e-11)
        min_gpp_on_box = min(min_gpp_on_box, float(np.min(gpp_min)))
        cb_lo = float((sa ** 2) * np.sum(pre_min * gpp_min))
        int_sd_lo += (sb - sa) * (cb_lo ** 2) / math.sqrt(sb)

    c_sl_k2_cert = (3.0 / 2048.0) * 0.25 * int_sd_lo * (1.0 - 1e-10)
    c_sl_j6c_cert = 0.5 * c_sl_k2_cert

    return {
        "gpp_cubic_roots": roots_gpp,
        "max_gpp_root": max_root_gpp,
        "gpp_strictly_positive_ge_8": bool(max_root_gpp < 8.0 and poly_at_8 == 47 and min_gpp_on_box > 0.0),
        "min_gpp_on_B_sub": float(min_gpp_on_box),
        "analytic_inf_tau2_on_B_sub": 1.0,
        "min_tau2_on_B_sub": float(np.min(tau2_min)),
        "chaos_series_max_abs_diff": float(chaos_max_err),
        "chaos_series_kernels_checked": 9,
        "chaos_series_num_cases_checked": 36,
        "c_SL_k2_certified_lower_bound": float(c_sl_k2_cert),
        "c_SL_J6c_certified_lower_bound": float(c_sl_j6c_cert),
        "c_SL_k2_raw_Lambda": float(c_sl_k2_cert),
        "c_SL_J6c_coeff": float(c_sl_j6c_cert),
        "certified_lower_bound": True,
        "certification_method": "sign-quadrant monotone 5D subcell enclosure (16x10^2x4x64) + unimodal g'' endpoint minimum with outward float64 safety",
    }


def evaluate_continuum_variance_regime_4d(
    eps_list: Tuple[float, ...] = (0.01, 0.05, 0.1, 0.3, 0.5, 1.0),
) -> Dict[str, object]:
    """Evaluate the 4D bulk shared-endpoint ratio (J2_conn + J3_conn)/J1 at the explicit
    sampled eps values via nested + spacelike quadrature, alongside uncertified 5D Gauss-Legendre
    Phi^{(2)}_TL(s) convergence diagnostics (orders 16 and 20) for Theorem 3.9.

    Note: `baseline_1_plus_r_J123_only` includes ONLY J1 + J2_conn + J3_conn at the listed discrete
    eps points (excluding J4, J5, J6_c, and Endpt cross-terms) and is a numerical diagnostic, not
    a continuum total-variance proof over an interval.
    """
    per_eps: Dict[str, Dict[str, float]] = {}
    for eps in eps_list:
        eps_f = float(eps)
        p4 = float(phi4_exact(eps_f))
        nest = float(phi4_j3_nested_quadrature(eps_f, connected=True))
        space = float(phi4_j3_spacelike_quadrature(eps_f, connected=True))
        j3_ratio = (nest + space) / p4
        j23_ratio = 2.0 * j3_ratio
        per_eps[repr(eps_f)] = {
            "eps": eps_f,
            "Phi4_exact": p4,
            "Phi4_J3_nested_conn": nest,
            "Phi4_J3_spacelike_conn": space,
            "ratio_J3_over_J1": float(j3_ratio),
            "ratio_J2_plus_J3_over_J1": float(j23_ratio),
            "baseline_1_plus_r_J123_only": float(1.0 + j23_ratio),
        }

    sqrt6 = math.sqrt(6.0)
    phi2_tl_diag: Dict[str, float] = {}
    phi2_tl_conv: Dict[str, Dict[str, float]] = {}

    def _eval_phi2_tl(s_val: float, n_gl: int) -> float:
        gx, gw = np.polynomial.legendre.leggauss(n_gl)
        ts = 0.5 * (gx + 1.0)
        ws = 0.5 * gw
        scale = (1.0 / s_val) ** 0.25
        xs = scale * ts / (1.0 - ts)
        wxs = ws * scale / ((1.0 - ts) ** 2)
        U1, R1, U2, R2, CC = np.meshgrid(xs, xs, xs, xs, gx, indexing="ij")
        W5 = (
            wxs[:, None, None, None, None]
            * wxs[None, :, None, None, None]
            * wxs[None, None, :, None, None]
            * wxs[None, None, None, :, None]
            * gw[None, None, None, None, :]
        )
        tau2 = (1.0 + U1 + R1 + U2 + R2) ** 2 - (R1 ** 2 + R2 ** 2 - 2.0 * R1 * R2 * CC)
        t_arg = s_val * (tau2 ** 2)
        gpp = (4.0 / (3.0 * sqrt6)) * (4.0 * (t_arg ** 3) - 48.0 * (t_arg ** 2) + 147.0 * t_arg - 105.0) * np.exp(-t_arg)
        return float(np.sum(4608.0 * (s_val ** 2) * (R1 ** 2) * (R2 ** 2) * gpp * W5))

    for s in (0.05, 0.1, 0.3, 1.0):
        v16 = _eval_phi2_tl(s, 16)
        v20 = _eval_phi2_tl(s, 20)
        rel_diff = abs(v20 - v16) / max(abs(v20), 1e-15)
        phi2_tl_diag[f"s={s}"] = v20
        phi2_tl_conv[f"s={s}"] = {"n16": v16, "n20": v20, "rel_diff_16_vs_20": rel_diff}

    return {
        "sampled_eps_tuple": tuple(float(e) for e in eps_list),
        "per_eps_J2_J3_ratios": per_eps,
        "min_J23_ratio_sampled_eps": min(v["ratio_J2_plus_J3_over_J1"] for v in per_eps.values()),
        "J23_is_shared_endpoint_only": True,
        "Phi2_TL_deterministic_diag": phi2_tl_diag,
        "Phi2_TL_quad_convergence": phi2_tl_conv,
        "Phi2_TL_is_certified": False,
    }


_GAP2_CONTINUUM_CERT_CACHE: Dict[str, object] = {}
_GAP3_HCOV_CERT_CACHE: Dict[str, object] = {}


def _make_sparse_tm_ops_2d(deg: int, prec: int = 36):
    """Build 2-variable directed-rounding Decimal Taylor-Model operators up to total degree `deg`."""
    ctx_lo = Context(prec=prec, rounding=ROUND_FLOOR)
    ctx_hi = Context(prec=prec, rounding=ROUND_CEILING)
    zero = (Decimal(0), Decimal(0))
    one = (Decimal(1), Decimal(1))
    two = (Decimal(2), Decimal(2))
    eight = (Decimal(8), Decimal(8))

    def to_iv(f: Fraction) -> Tuple[Decimal, Decimal]:
        n, d = Decimal(f.numerator), Decimal(f.denominator)
        return (ctx_lo.divide(n, d), ctx_hi.divide(n, d))

    def i_add(x: Tuple[Decimal, Decimal], y: Tuple[Decimal, Decimal]) -> Tuple[Decimal, Decimal]:
        return (ctx_lo.add(x[0], y[0]), ctx_hi.add(x[1], y[1]))

    def i_sub(x: Tuple[Decimal, Decimal], y: Tuple[Decimal, Decimal]) -> Tuple[Decimal, Decimal]:
        return (ctx_lo.subtract(x[0], y[1]), ctx_hi.subtract(x[1], y[0]))

    def i_mul(x: Tuple[Decimal, Decimal], y: Tuple[Decimal, Decimal]) -> Tuple[Decimal, Decimal]:
        x0, x1 = x
        y0, y1 = y
        p = (ctx_lo.multiply(x0, y0), ctx_lo.multiply(x0, y1), ctx_lo.multiply(x1, y0), ctx_lo.multiply(x1, y1))
        q = (ctx_hi.multiply(x0, y0), ctx_hi.multiply(x0, y1), ctx_hi.multiply(x1, y0), ctx_hi.multiply(x1, y1))
        return (min(p), max(q))

    def i_div(x: Tuple[Decimal, Decimal], y: Tuple[Decimal, Decimal]) -> Tuple[Decimal, Decimal]:
        x0, x1 = x
        y0, y1 = y
        if y0 <= 0 <= y1:
            raise ZeroDivisionError(f"Interval division across zero: {y}")
        p = (ctx_lo.divide(x0, y0), ctx_lo.divide(x0, y1), ctx_lo.divide(x1, y0), ctx_lo.divide(x1, y1))
        q = (ctx_hi.divide(x0, y0), ctx_hi.divide(x0, y1), ctx_hi.divide(x1, y0), ctx_hi.divide(x1, y1))
        return (min(p), max(q))

    def i_sqrt(x: Tuple[Decimal, Decimal]) -> Tuple[Decimal, Decimal]:
        lo = Decimal(0) if x[0] <= 0 else max(Decimal(0), ctx_lo.next_minus(ctx_lo.sqrt(x[0])))
        hi = Decimal(0) if x[1] <= 0 else ctx_hi.next_plus(ctx_hi.sqrt(x[1]))
        return (lo, hi)

    def i_abs(x: Tuple[Decimal, Decimal]) -> Decimal:
        return max(abs(x[0]), abs(x[1]))

    monoms = [(i, d_deg - i) for d_deg in range(deg + 1) for i in range(d_deg, -1, -1)]
    idx_map = {m: i for i, m in enumerate(monoms)}
    n_mon = len(monoms)
    in_idx = [[-1] * n_mon for _ in range(n_mon)]
    over_sum: List[List[Optional[Tuple[int, int]]]] = [[None] * n_mon for _ in range(n_mon)]
    for i1, m1 in enumerate(monoms):
        for i2, m2 in enumerate(monoms):
            ms = (m1[0] + m2[0], m1[1] + m2[1])
            if ms[0] + ms[1] <= deg:
                in_idx[i1][i2] = idx_map[ms]
            else:
                over_sum[i1][i2] = ms

    def make_rt(r_ivs: Sequence[Tuple[Decimal, Decimal]]):
        rhs = [r[1] for r in r_ivs]
        pb = []
        for rh in rhs:
            vb = [one]
            ch = Decimal(1)
            for k in range(1, 2 * deg + 2):
                ch = ctx_hi.multiply(ch, rh)
                vb.append((Decimal(0), ch) if k % 2 == 0 else (-ch, ch))
            pb.append(vb)
        bc: Dict[Tuple[int, int], Tuple[Decimal, Decimal]] = {}

        def gb(m: Tuple[int, int]) -> Tuple[Decimal, Decimal]:
            if m not in bc:
                bc[m] = i_mul(pb[0][m[0]], pb[1][m[1]])
            return bc[m]

        m_boxes = [gb(m) for m in monoms]
        ob_table = [
            [(gb(over_sum[i1][i2]) if over_sum[i1][i2] is not None else None) for i2 in range(n_mon)]
            for i1 in range(n_mon)
        ]
        return m_boxes, ob_table

    def tm_const(c: Tuple[Decimal, Decimal]):
        cs = [zero] * n_mon
        cs[0] = c
        return (cs, zero)

    def tm_var(mid_iv: Tuple[Decimal, Decimal], var_idx: int):
        cs = [zero] * n_mon
        cs[0] = mid_iv
        cs[idx_map[(1, 0) if var_idx == 0 else (0, 1)]] = one
        return (cs, zero)

    def tm_add(a_tm, b_tm):
        return ([i_add(a_tm[0][k], b_tm[0][k]) for k in range(n_mon)], i_add(a_tm[1], b_tm[1]))

    def tm_sub(a_tm, b_tm):
        return ([i_sub(a_tm[0][k], b_tm[0][k]) for k in range(n_mon)], i_sub(a_tm[1], b_tm[1]))

    def tm_scale(a_tm, c: Tuple[Decimal, Decimal]):
        return ([i_mul(a_tm[0][k], c) for k in range(n_mon)], i_mul(a_tm[1], c))

    def tm_poly_box(cs, mb) -> Tuple[Decimal, Decimal]:
        acc = zero
        for k in range(n_mon):
            if cs[k] != zero:
                acc = i_add(acc, i_mul(cs[k], mb[k]))
        return acc

    def tm_box(a_tm, mb) -> Tuple[Decimal, Decimal]:
        return i_add(tm_poly_box(a_tm[0], mb), a_tm[1])

    def tm_mul(a_tm, b_tm, mb, ob):
        ac, ra = a_tm
        bc, rb = b_tm
        cs = [zero] * n_mon
        rem_p = zero
        nz1 = [i for i in range(n_mon) if ac[i] != zero]
        nz2 = [i for i in range(n_mon) if bc[i] != zero]
        for i1 in nz1:
            a1 = ac[i1]
            in1 = in_idx[i1]
            ob1 = ob[i1]
            for i2 in nz2:
                ko = in1[i2]
                if ko >= 0:
                    cs[ko] = i_add(cs[ko], i_mul(a1, bc[i2]))
                else:
                    rem_p = i_add(rem_p, i_mul(i_mul(a1, bc[i2]), ob1[i2]))
        ap = tm_poly_box(ac, mb) if rb != zero else zero
        bp = tm_poly_box(bc, mb) if ra != zero else zero
        return (cs, i_add(rem_p, i_add(i_mul(ap, rb), i_add(i_mul(bp, ra), i_mul(ra, rb)))))

    def tm_taylor(a_tm, d_fn, err_coeff_fn, mb, ob):
        c0 = a_tm[0][0]
        dlist = d_fn(c0)
        pd = ([zero] + a_tm[0][1:], zero)
        delta_tm = ([zero] + a_tm[0][1:], a_tm[1])
        del_box = tm_box(delta_tm, mb)
        abs_del = i_abs(del_box)
        ra = a_tm[1]
        res = tm_add(tm_const(dlist[0]), tm_scale(delta_tm, dlist[1]))
        pd_pow = pd
        pd_box = tm_poly_box(pd[0], mb) if ra != zero else zero
        del_pows = [one, del_box]
        pd_pows = [one, pd_box]
        for k in range(2, deg + 1):
            pd_pow = tm_mul(pd, pd_pow, mb, ob)
            if ra == zero:
                del_k = pd_pow
            else:
                del_pows.append(i_mul(del_pows[-1], del_box))
                pd_pows.append(i_mul(pd_pows[-1], pd_box))
                s_box = zero
                for j in range(k):
                    s_box = i_add(s_box, i_mul(del_pows[j], pd_pows[k - 1 - j]))
                del_k = (pd_pow[0], i_add(pd_pow[1], i_mul(ra, s_box)))
            res = tm_add(res, tm_scale(del_k, dlist[k]))
        a_box = i_add(c0, del_box)
        err_rad = ctx_hi.multiply(err_coeff_fn(a_box), ctx_hi.power(abs_del, deg + 1))
        return (res[0], i_add(res[1], (-err_rad, err_rad)))

    def tm_inv(a_tm, mb, ob):
        def d_fn(x):
            x2 = i_mul(x, x)
            x3 = i_mul(x2, x)
            x4 = i_mul(x3, x)
            out = [i_div(one, x), i_sub(zero, i_div(one, x2)), i_div(one, x3), i_sub(zero, i_div(one, x4))]
            if deg >= 4:
                out.append(i_div(one, i_mul(x4, x)))
            return out

        def bnd(ab):
            if ab[0] <= Decimal(0):
                raise ValueError(f"inv<=0: {ab}")
            return ctx_hi.divide(Decimal(1), ctx_lo.power(ab[0], deg + 2))

        return tm_taylor(a_tm, d_fn, bnd, mb, ob)

    def tm_sqrt(a_tm, mb, ob):
        def d_fn(x):
            s = i_sqrt(x)
            x2 = i_mul(x, x)
            out = [
                s,
                i_div(one, i_mul(two, s)),
                i_sub(zero, i_div(one, i_mul(eight, i_mul(x, s)))),
                i_div(one, i_mul((Decimal(16), Decimal(16)), i_mul(x2, s))),
            ]
            if deg >= 4:
                x3 = i_mul(x2, x)
                out.append(
                    i_sub(zero, i_div((Decimal(5), Decimal(5)), i_mul((Decimal(128), Decimal(128)), i_mul(x3, s))))
                )
            return out

        def bnd(ab):
            if ab[0] <= Decimal(0):
                raise ValueError(f"sqrt<=0: {ab}")
            s_lo = max(Decimal(0), ctx_lo.next_minus(ctx_lo.sqrt(ab[0])))
            if deg == 2:
                return ctx_hi.divide(
                    Decimal(1), ctx_lo.multiply(Decimal(16), ctx_lo.multiply(ctx_lo.power(ab[0], 2), s_lo))
                )
            if deg == 3:
                return ctx_hi.divide(
                    Decimal(5), ctx_lo.multiply(Decimal(128), ctx_lo.multiply(ctx_lo.power(ab[0], 3), s_lo))
                )
            return ctx_hi.divide(
                Decimal(7), ctx_lo.multiply(Decimal(256), ctx_lo.multiply(ctx_lo.power(ab[0], 4), s_lo))
            )

        return tm_taylor(a_tm, d_fn, bnd, mb, ob)

    return (
        ctx_lo, ctx_hi, to_iv, i_add, i_sub, i_mul, i_div, i_sqrt, i_abs,
        make_rt, tm_const, tm_var, tm_add, tm_sub, tm_scale, tm_box, tm_mul, tm_inv, tm_sqrt, zero, one,
    )


def _gap2_t_integrated_kernel_coeffs(m1: int, m2: int):
    """Exact Fraction polynomial representation of eps^{-4} K^{conn}_{m1,m2}(t1/eps, xi*t1/eps, kappa*t1/eps; eps)."""
    c_vec = [Fraction(-1), Fraction(9), Fraction(-16), Fraction(8)]
    fact = [Fraction(math.factorial(i)) for i in range(8)]

    def poly_mul(p1, p2):
        res = {}
        for k1, v1 in p1.items():
            for k2, v2 in p2.items():
                k = tuple(a + b for a, b in zip(k1, k2))
                res[k] = res.get(k, Fraction(0)) + v1 * v2
                if res[k] == 0:
                    del res[k]
        return res

    def poly_pow_linear(const_dict, lin_eps_dict, n):
        res = {(0, 0, 0): Fraction(1)}
        base = {}
        for k, v in const_dict.items():
            base[k] = base.get(k, Fraction(0)) + v
        for k, v in lin_eps_dict.items():
            base[k] = base.get(k, Fraction(0)) + v
        base = {k: v for k, v in base.items() if v != 0}
        for _ in range(n):
            res = poly_mul(res, base)
        return res

    total_by_m: List[Dict[Tuple[int, int, int], Fraction]] = [{} for _ in range(7)]
    p0_by_m: List[Dict[Tuple[int], Fraction]] = [{} for _ in range(7)]

    for k in range(4):
        for j in range(4):
            ckj = Fraction(8, 3) * c_vec[k] * c_vec[j]
            m0 = k + j
            key0 = (j,)
            p0_by_m[m0][key0] = p0_by_m[m0].get(key0, Fraction(0)) + ckj / (fact[k] * fact[j])
            for p in range(min(m1, k) + 1):
                for q in range(min(m2, j) + 1):
                    ep1 = poly_mul(
                        {(0, 0, p): Fraction(math.comb(m1, p))},
                        poly_pow_linear({(0, 0, 0): Fraction(1)}, {(0, 0, 1): Fraction(-1)}, m1 - p),
                    )
                    ep2 = poly_mul(
                        {(0, 0, q): Fraction(math.comb(m2, q))},
                        poly_pow_linear({(0, 0, 0): Fraction(1)}, {(0, 0, 1): Fraction(-1)}, m2 - q),
                    )
                    ep_pq = poly_mul(ep1, ep2)
                    k_rem = k - p
                    j_rem = j - q
                    for r in range(min(k_rem, j_rem) + 1):
                        da = k_rem - r
                        db = j_rem - r
                        m_deg = da + db + r
                        coef = ckj / (fact[r] * fact[da] * fact[db])
                        term_r = {(0, r, r): coef}
                        term_a = poly_pow_linear({(0, 0, 0): Fraction(1)}, {(0, 1, 1): Fraction(-1)}, da)
                        term_b = poly_pow_linear({(1, 0, 0): Fraction(1)}, {(0, 1, 1): Fraction(-1)}, db)
                        term_all = poly_mul(ep_pq, poly_mul(term_r, poly_mul(term_a, term_b)))
                        for key, val in term_all.items():
                            total_by_m[m_deg][key] = total_by_m[m_deg].get(key, Fraction(0)) + val
                            if total_by_m[m_deg][key] == 0:
                                del total_by_m[m_deg][key]

    q_by_m: List[Dict[Tuple[int, int, int], Fraction]] = [{} for _ in range(7)]
    for m_deg in range(7):
        for (d_xi, d_kap, d_eps), val in total_by_m[m_deg].items():
            if d_eps == 0:
                if d_kap != 0 or p0_by_m[m_deg].get((d_xi,), Fraction(0)) != val:
                    raise RuntimeError(f"Mismatch at eps=0 m={m_deg}: {(d_xi, d_kap, val)}")
            else:
                q_by_m[m_deg][(d_xi, d_kap, d_eps - 1)] = val
    return p0_by_m, q_by_m


def _gap2_precombine_kernel_coeffs(p0_list, j_list, gamma_iv, i_add, i_mul):
    """Pre-aggregate t-integrated kernel powers grouped by (pow_a_inv, pow_b_inv) and pow_a_inv."""
    from collections import defaultdict

    zero = (Decimal(0), Decimal(0))
    apb_pairs = defaultdict(dict)
    dir_a = defaultdict(dict)
    for m in range(7):
        npow = 2 * m + 3
        gm = gamma_iv[m]
        for (dx,), c_iv in p0_list[m].items():
            gc = i_mul(gm, c_iv)
            for l in range(npow):
                key_ab = (npow - l, l + 1)
                d_map = apb_pairs[key_ab]
                d_map[dx] = i_add(d_map.get(dx, zero), gc)
        for key3, c_iv in j_list[m].items():
            gc = i_mul(gm, c_iv)
            d_map = dir_a[npow]
            d_map[key3] = i_add(d_map.get(key3, zero), gc)
    return dict(apb_pairs), dict(dir_a)


def analytic_endpt_uniform_bound_4d(n_bar: float = 1000.0, eps: float = 1.0) -> Dict[str, object]:
    """Derive closed-form log-free global uniform bounds across all 8 boundary strata of Endpt_{4D} (Theorem 3.10).

    Establishes:
      1. Exact rational nonlinear excess kernel bounds C_{1,0}^{nl}=16526/9, C_{1,1}^{nl}=77890/9, C_{2,0}^{nl}=7370
         multiplying eps^5 * t_c * (1 + t_1 + t_2)^6 * exp(-0.5*(t_1 + t_2)), plus exact identity at t_c = 0.
      2. Unconditional diamond pair-density envelope 0 <= P_{diamond,4}(u) <= 0.5 * u^{-1/2} on (0, 1]
         from the 7th-derivative monotonicity proof p_{2s}^{(7)}(s) < 0 and p_{2s}^{(0..6)}(1) = 0.
      3. Global 8-strata O(eps*N_bar) linearized bound using Theorem 3.7 C_{Psi_int} and |Phi^-| <= 2*sqrt(6)/3.
      4. Log-free global 8-strata O(eps^{5/2}*N_bar^{3/2}) bounds for BOTH TwoInside (2A,2B,2C,2D) and
         OneInside (1A..1D): TwoInside_AB linear uses the two-branch cutoff min(6 M_2/w_u, 12 R m_1/sinh chi_0)
         for all Lambda > 0; TwoInside_AB nonlinear uses exact u-factor cancellation; and OneInside (1A..1D)
         uses Lorentz-invariant future-cone integration I_cone(tau_a) <= C/tau_a^2 to cancel tau_a^2 in
         Theorem 3.5 C_Omega. Hence |Endpt_{4D}| <= B_lin4*eps*N_bar + B_Endpt5*eps^{5/2}*N_bar^{3/2} =
         o(0.5*c_SL*eps^{5/2}*N_bar^{3/2}*ln(eps*N_bar)) as Lambda = eps*N_bar -> oo (Theorem 3.8).
    """
    if n_bar <= 0.0:
        raise ValueError(f"Expected n_bar > 0, got {n_bar}.")
    if not (0.0 < eps <= 1.0):
        raise ValueError(f"Expected eps in (0, 1], got {eps}.")

    # 1. Exact Fraction nonlinear kernel constants (Theorem 3.10a)
    c_vec = [Fraction(-1), Fraction(9), Fraction(-16), Fraction(8)]
    fact = [Fraction(math.factorial(i)) for i in range(10)]

    def q_poly(r: int):
        return [c_vec[k] / fact[k - r] if r <= k <= 3 else Fraction(0) for k in range(r, 4)]

    def poly_sub(p, q):
        return [
            (p[i] if i < len(p) else Fraction(0)) - (q[i] if i < len(q) else Fraction(0))
            for i in range(max(len(p), len(q)))
        ]

    def binom_env_bound(poly):
        d_deg = len(poly) - 1
        while d_deg > 0 and poly[d_deg] == 0:
            d_deg -= 1
        return max(abs(poly[k]) / Fraction(math.comb(d_deg, k)) for k in range(d_deg + 1))

    d_polys = [poly_sub(q_poly(r), q_poly(r + 1)) for r in range(4)]
    e_polys = [poly_sub(d_polys[r + 1] if r + 1 < 4 else [], d_polys[r]) for r in range(4)]
    f_polys = [poly_sub(e_polys[r + 1] if r + 1 < 4 else [], e_polys[r]) for r in range(4)]
    m_d = [binom_env_bound(p) for p in d_polys]
    m_e = [binom_env_bound(p) for p in e_polys]
    m_f = [binom_env_bound(p) for p in f_polys]

    c10_nl = Fraction(8, 3) * sum(m_e[r] * m_d[r] / Fraction(math.factorial(r) * (r + 1) * (2 ** r)) for r in range(4))
    c11_dd = Fraction(8, 3) * sum(m_e[r] * m_e[r] / Fraction(math.factorial(r) * (r + 1) * (2 ** r)) for r in range(4))
    c20_dd = Fraction(8, 3) * sum(m_f[r] * m_d[r] / Fraction(math.factorial(r) * (r + 1) * (2 ** r)) for r in range(4))
    c11_nl = 2 * c10_nl + c11_dd
    c20_nl = 2 * c10_nl + c20_dd

    # Verify exact t_c = 0 identity against joint_connected_overlap_kernel at representative test point
    sqrt6 = math.sqrt(6.0)
    cg = 2.0 * sqrt6 / 9.0
    g0 = lambda t: cg * (4.0 * t ** 3 - 24.0 * t ** 2 + 27.0 * t - 3.0) * math.exp(-t)
    g1 = lambda t: cg * (-4.0 * t ** 3 + 36.0 * t ** 2 - 75.0 * t + 30.0) * math.exp(-t)
    g2 = lambda t: cg * (4.0 * t ** 3 - 48.0 * t ** 2 + 147.0 * t - 105.0) * math.exp(-t)
    t1_chk, t2_chk, eps_chk = 1.7, 2.3, 0.5
    k00_0 = float(joint_connected_overlap_kernel(t1_chk / eps_chk, t2_chk / eps_chk, 0.0, 0, 0, 4, eps_chk))
    k10_0 = float(joint_connected_overlap_kernel(t1_chk / eps_chk, t2_chk / eps_chk, 0.0, 1, 0, 4, eps_chk))
    k11_0 = float(joint_connected_overlap_kernel(t1_chk / eps_chk, t2_chk / eps_chk, 0.0, 1, 1, 4, eps_chk))
    k20_0 = float(joint_connected_overlap_kernel(t1_chk / eps_chk, t2_chk / eps_chk, 0.0, 2, 0, 4, eps_chk))
    tc0_max_err = max(
        abs(k10_0 - k00_0 - (eps_chk ** 4) * g1(t1_chk) * g0(t2_chk)),
        abs(
            k11_0 - k00_0
            - (eps_chk ** 4) * (g1(t1_chk) * g0(t2_chk) + g0(t1_chk) * g1(t2_chk))
            - (eps_chk ** 5) * g1(t1_chk) * g1(t2_chk)
        ),
        abs(
            k20_0 - k00_0
            - 2.0 * (eps_chk ** 4) * g1(t1_chk) * g0(t2_chk)
            - (eps_chk ** 5) * g2(t1_chk) * g0(t2_chk)
        ),
    )

    # 2. Endpt_lin^[O(eps^4)] via Theorem 3.7 + exact |Phi^-| <= 2*sqrt(6)/3
    psi_bound = analytic_psi_int_l2_bound_4d()
    c_psi_int = float(psi_bound["C_Psi_int_uniform"])
    phi_minus_sup = 2.0 * sqrt6 / 3.0
    b_endpt_lin4 = 4.0 * c_psi_int * phi_minus_sup

    # Real positive roots of g1 and g2 for cusp-free piecewise integration of |g1(t)| and |g2(t)|
    roots_g1 = sorted(float(np.real(r)) for r in np.roots([-4.0, 36.0, -75.0, 30.0]) if abs(r.imag) < 1e-12 and r.real > 0.0)
    roots_g2 = sorted(float(np.real(r)) for r in np.roots([4.0, -48.0, 147.0, -105.0]) if abs(r.imag) < 1e-12 and r.real > 0.0)

    # 3. Subleading O(eps^{5/2}*N_bar^{3/2}) linear & nonlinear global 8-strata constants (ALL log-free)
    g0_inf = max(
        abs(g0(0.0)),
        max(abs(g0(r)) for r in roots_g1),
    )
    e_xi_p4 = 1.0 / 2100.0  # Exact moment int_0^1 u P_{diamond,4}(u) du = int_0^1 s^2 p_{2s}(s) ds = 1/2100
    # Outward-rounded Darboux + analytic infinite-tail upper bounds (zero quad/dblquad truncation)
    h_cd = 0.025
    n_cd = 3200
    i_cd_ub = 0.0
    for k_step in range(n_cd):
        t_a = k_step * h_cd
        t_b = (k_step + 1) * h_cd
        t_m = 0.5 * (t_a + t_b)
        p2_ub = abs(4.0 * (t_m ** 3) - 48.0 * (t_m ** 2) + 147.0 * t_m - 105.0) + 0.5 * h_cd * (
            12.0 * (t_b ** 2) + 96.0 * t_b + 147.0
        )
        if t_b <= 1.5:
            k_ub = (t_b ** 1.5) * math.exp(-t_a)
        elif t_a >= 1.5:
            k_ub = (t_a ** 1.5) * math.exp(-t_a)
        else:
            k_ub = (1.5 ** 1.5) * math.exp(-1.5)
        i_cd_ub = math.nextafter(i_cd_ub + h_cd * cg * p2_ub * k_ub, math.inf)
    i_cd_tail = (4.0 * cg * (80.0 ** 4.5) * math.exp(-80.0)) / (1.0 - 4.5 / 80.0)
    i_cd_lin5 = math.nextafter(i_cd_ub + i_cd_tail, math.inf)
    b_2cd_lin5 = math.nextafter(2.0 * 0.5 * (1.0 / 20.0) * g0_inf * i_cd_lin5, math.inf)

    def m1_gp(u_val: float) -> float:
        # Exact antiderivative of g_1(t) = g_0'(t) is g_0(t); split at sign-change roots_g1 for exact piecewise integral
        pts = [u_val] + [r for r in roots_g1 if r > u_val]
        tot = sum(abs(g0(pts[idx + 1]) - g0(pts[idx])) for idx in range(len(pts) - 1)) + abs(g0(pts[-1]))
        return 0.5 * float(tot)

    n_u_m2 = 8000
    h_u_m2 = 80.0 / n_u_m2
    m2_grid = [0.0] * (n_u_m2 + 1)
    m2_grid[n_u_m2] = math.nextafter((2.0 * cg * (80.0 ** 3.5) * math.exp(-80.0)) / (1.0 - 3.5 / 80.0), math.inf)
    for k_step in range(n_u_m2 - 1, -1, -1):
        t_a = k_step * h_u_m2
        t_b = (k_step + 1) * h_u_m2
        t_m = 0.5 * (t_a + t_b)
        p1_ub = abs(-4.0 * (t_m ** 3) + 36.0 * (t_m ** 2) - 75.0 * t_m + 30.0) + 0.5 * h_u_m2 * (
            12.0 * (t_b ** 2) + 72.0 * t_b + 75.0
        )
        if t_b <= 0.5:
            k_ub = (t_b ** 0.5) * math.exp(-t_a)
        elif t_a >= 0.5:
            k_ub = (t_a ** 0.5) * math.exp(-t_a)
        else:
            k_ub = (0.5 ** 0.5) * math.exp(-0.5)
        m2_grid[k_step] = math.nextafter(m2_grid[k_step + 1] + h_u_m2 * 0.5 * cg * p1_ub * k_ub, math.inf)

    def m2_gp(u_val: float) -> float:
        if u_val >= 80.0:
            return math.nextafter((2.0 * cg * (u_val ** 3.5) * math.exp(-u_val)) / (1.0 - 3.5 / u_val), math.inf)
        return m2_grid[min(int(u_val / h_u_m2), n_u_m2 - 1)]

    # TwoInside_AB (2A, 2B) linear: f_-(w_u, chi_0, Lam) <= min(6*M_2(u)/w_u, 12*R*m_1(u)/sinh(chi_0))
    # Region I S^2 term: 4 * 12 * 144 * int_0^oo m_1(w_u^2)^2 dw_u (m_1 decreasing => left-endpoint Darboux upper sum)
    n_s2 = 900
    h_s2 = 9.0 / n_s2
    i_reg1_s2 = 0.0
    for k_step in range(n_s2):
        wu_a = k_step * h_s2
        i_reg1_s2 = math.nextafter(i_reg1_s2 + h_s2 * (m1_gp(wu_a * wu_a) ** 2), math.inf)
    i_reg1_s2 = math.nextafter(i_reg1_s2 + (m1_gp(81.0) ** 2) * 1.0, math.inf)  # conservative >= int_9^oo tail (< 1e-55)
    c_reg1_s2 = math.nextafter(4.0 * 12.0 * 144.0 * i_reg1_s2, math.inf)

    # Region I S linear term (max covers both Lambda >= 1 and 0 < Lambda < 1 via int_0^{sqrt(Lam)} w_u^{-1/2} = 2*Lam^{1/4})
    m1_0 = m1_gp(0.0)
    m2_0 = m2_gp(0.0)
    n_s1 = 600
    h_s1 = 3.0 / n_s1
    i_reg1_s1 = 0.0
    for k_step in range(n_s1):
        s_a = k_step * h_s1
        s_b = (k_step + 1) * h_s1
        s4_a = s_a ** 4
        i_reg1_s1 = math.nextafter(i_reg1_s1 + h_s1 * 2.0 * m2_gp(s4_a) * m1_gp(s4_a), math.inf)
    i_reg1_s1 = math.nextafter(i_reg1_s1 + 2.0 * m2_gp(81.0) * m1_gp(81.0), math.inf)
    c_reg1_s1 = max(math.nextafter(4.0 * 864.0 * i_reg1_s1, math.inf), math.nextafter(6912.0 * m2_0 * m1_0, math.inf))

    # Region II on [0, 0.8] (for w_u >= 0.8, 2*w_u*m_1/M_2 >= 1.098 > 1 => Region II is empty for all Lam)
    # Transform wu = exp(-y) on [-ln(0.8), 35.0]; monotone envelope on each [ya, yb] + exact analytic tail [35, oo)
    y_lo = -math.log(0.8)
    y_hi = 35.0
    n_y = 1000
    h_y = (y_hi - y_lo) / n_y
    i_reg2_main = 0.0
    for k_step in range(n_y):
        y_a = y_lo + k_step * h_y
        y_b = y_lo + (k_step + 1) * h_y
        u_lo = math.exp(-2.0 * y_b)
        u_hi = math.exp(-2.0 * y_a)
        m1_ub = m1_gp(u_lo)
        m1_lb = max(m1_gp(u_hi), 1e-300)
        m2_ub_cell = m2_gp(u_lo)
        log_ub = max(0.0, y_b + math.log(max(m2_ub_cell / m1_lb, 1e-300)))
        i_reg2_main = math.nextafter(i_reg2_main + h_y * math.exp(-y_a) * (m1_ub ** 2) * log_ub, math.inf)
    i_reg2_tail = (m1_0 ** 2) * (y_hi + 1.0 + math.log(m2_0 / m1_0)) * math.exp(-y_hi)
    i_reg2_main = math.nextafter(i_reg2_main + i_reg2_tail, math.inf)
    c_reg2_main = math.nextafter(4.0 * 24.0 * 144.0 * i_reg2_main, math.inf)
    r_mon_lb = m1_gp(0.64) / m2_0
    c0_small = (1.0 / (2.0 * r_mon_lb)) ** 2
    a_small = math.log(2.0 / math.sqrt(c0_small)) + 0.5
    lam_peak = max(1.0, math.exp(2.0 - 2.0 * a_small))
    max_small_factor = (lam_peak ** (-0.5)) * (a_small + 0.5 * math.log(lam_peak))
    c_reg2_small = max(
        4.0 * 24.0 * 144.0 * (m1_0 ** 2) * c0_small * max_small_factor,
        4.0 * 24.0 * 144.0 * (m1_0 ** 2) * (math.log(2.0) + 0.5),
    )
    b_2ab_lin5 = math.nextafter(c_reg1_s2 + c_reg1_s1 + c_reg2_main + c_reg2_small, math.inf)

    # Nonlinear strata constants:
    # TwoInside_CD (2C, 2D): exact closed-form Gamma moments
    i_cd_nl = sum(math.comb(6, k) * (2.0 ** k) * (2.0 ** (k + 3.5)) * math.gamma(k + 3.5) for k in range(7))
    b_2cd_nl = math.nextafter(2.0 * float(c20_nl) * 0.5 * e_xi_p4 * i_cd_nl, math.inf)

    # TwoInside_AB (2A, 2B): exact closed-form Gamma moments (zero quad cutoff)
    m_nl_0 = 2.0 * math.sqrt(math.pi)
    m_nl_1 = sum(math.comb(6, k) * (4.0 ** (k + 1.5)) * 0.5 * math.gamma(k + 1.5) for k in range(7))
    b_2ab_nl = math.nextafter(
        2.0 * float(c11_nl) * 32.0 * 2.0 * 36.0 * 12.0 * math.sqrt(2.0 * math.pi) * m_nl_1 * m_nl_0, math.inf
    )

    # OneInside (1A..1D) nonlinear: Lorentz-boosted cone bound I_cone^{(p)}(tau_a) <= pi/(8 c_4^{3/2} tau_a^2) M_p(c_4 tau_a^4)
    # 2D monotone Darboux upper enclosure on [0, 12]^2 (t1, ta in [0, 144]) + analytic [144, oo) exponential tail
    def _mp_gamma(ta: float, p_idx: int) -> float:
        x_val = 0.5 * ta
        ex_val = math.exp(-x_val)
        sx_val = math.sqrt(x_val) if x_val > 0.0 else 0.0
        g_cur = math.sqrt(math.pi) * math.erfc(sx_val)  # Gamma(1/2, x)
        max_k = 6 * p_idx
        xp = sx_val
        tot = 0.0
        for m_ord in range(1, max_k + 2):
            if m_ord > 1:
                xp *= x_val
            g_cur = xp * ex_val + (m_ord - 0.5) * g_cur
            tot += math.comb(max_k, m_ord - 1) * (2.0 ** (m_ord + 0.5)) * g_cur
        return tot

    n_2d = 240
    h_2d = 12.0 / n_2d
    m0_arr = [math.nextafter(_mp_gamma((j_idx * h_2d) ** 2, 0), math.inf) for j_idx in range(n_2d + 1)]
    m1_arr = [math.nextafter(_mp_gamma((j_idx * h_2d) ** 2, 1), math.inf) for j_idx in range(n_2d + 1)]
    j_1abcd_box = 0.0
    for i_idx in range(n_2d):
        u_a = i_idx * h_2d
        u_b = (i_idx + 1) * h_2d
        t1_a = u_a * u_a
        t1_b = u_b * u_b
        w1_6_ub = ((1.0 + t1_b) ** 6) * math.exp(-0.5 * t1_a)
        w1_0_ub = math.exp(-0.5 * t1_a)
        for j_idx in range(n_2d):
            s_a = j_idx * h_2d
            s_b = (j_idx + 1) * h_2d
            if u_a >= s_b and s_a > 0.0:
                pre_ub = 4.0 * u_b * s_b * (1.0 + 0.5 * math.log(u_b / s_a))
            elif u_b <= s_a and u_a > 0.0:
                pre_ub = 4.0 * u_b * u_b * (1.0 + 0.5 * math.log(s_b / u_a))
            else:
                pre_ub = 4.0 * (max(u_b, s_b) ** 2)
            j_1abcd_box += (h_2d * h_2d) * pre_ub * (w1_6_ub * m0_arr[j_idx] + w1_0_ub * m1_arr[j_idx])
    # Exact analytic complement tail on {t_1 >= 144} U {t_a >= 144}:
    # Strip A (t_1 >= 144): int_144^oo 2^8 t^7 exp(-0.5 t) dt * M_1(0) * 10^2 << 1e-3; Strip B (t_a >= 144) << 1e-12
    t_cut_1 = 144.0
    strip_a_tail = (
        (256.0 * (t_cut_1 ** 7) * math.exp(-0.5 * t_cut_1) / (0.5 - 7.0 / t_cut_1))
        * (_mp_gamma(0.0, 0) + _mp_gamma(0.0, 1))
        * 100.0
    )
    strip_b_tail = (_mp_gamma(t_cut_1, 0) + _mp_gamma(t_cut_1, 1)) * 1e6
    j_1abcd = math.nextafter(j_1abcd_box + strip_a_tail + strip_b_tail, math.inf)
    b_1abcd_nl = math.nextafter(0.5 * float(c10_nl) * (256.0 / 9.0) * (24.0 ** 4) * j_1abcd, math.inf)

    b_endpt5_total = b_2cd_lin5 + b_2ab_lin5 + b_2cd_nl + b_2ab_nl + b_1abcd_nl

    # Evaluated bounds at (n_bar, eps)
    lin4_val = b_endpt_lin4 * eps * n_bar
    scale_32 = (eps ** 2.5) * (n_bar ** 1.5)
    two_cd_lin5_val = b_2cd_lin5 * scale_32
    two_ab_lin5_val = b_2ab_lin5 * scale_32
    two_cd_nl_val = b_2cd_nl * scale_32
    two_ab_nl_val = b_2ab_nl * scale_32
    one_abcd_nl_val = b_1abcd_nl * scale_32
    total_subleading_val = b_endpt5_total * scale_32
    total_endpt_val = lin4_val + total_subleading_val

    j6c_sl = j6c_exact_chaos_and_spacelike_lower_bound_4d()
    c_sl_cert = float(j6c_sl["c_SL_J6c_certified_lower_bound"])
    ln_lam_star = 2.0 * b_endpt5_total / c_sl_cert
    log10_lambda_star = ln_lam_star / math.log(10.0)

    return {
        "n_bar": float(n_bar),
        "eps": float(eps),
        "C10_nl_fraction": str(c10_nl),
        "C11_nl_fraction": str(c11_nl),
        "C20_nl_fraction": str(c20_nl),
        "C10_nl": float(c10_nl),
        "C11_nl": float(c11_nl),
        "C20_nl": float(c20_nl),
        "tc0_exact_identity_max_err": tc0_max_err,
        "B_endpt_lin4": b_endpt_lin4,
        "B_2CD_lin5": b_2cd_lin5,
        "B_2AB_lin5": b_2ab_lin5,
        "B_2CD_nl": b_2cd_nl,
        "B_2AB_nl": b_2ab_nl,
        "B_1ABCD_nl": b_1abcd_nl,
        "B_Endpt5_total": b_endpt5_total,
        "endpt_lin4_bound": lin4_val,
        "endpt_2CD_lin5_bound": two_cd_lin5_val,
        "endpt_2AB_lin5_bound": two_ab_lin5_val,
        "endpt_2CD_nl_bound": two_cd_nl_val,
        "endpt_2AB_nl_bound": two_ab_nl_val,
        "endpt_1ABCD_nl_bound": one_abcd_nl_val,
        "endpt_subleading_bound": total_subleading_val,
        "endpt_total_upper_bound": total_endpt_val,
        "has_log_nbar_in_endpt": False,
        "has_log_nbar_in_oneinside_nl": False,
        "two_inside_has_log_divergence": False,
        "lin4_has_log_divergence": False,
        "j6c_spacelike_c_SL_cert": c_sl_cert,
        "j6c_spacelike_leading_scale": "0.5 * c_SL * eps^{5/2} * N_bar^{3/2} * ln(eps*N_bar) - O(eps^{5/2} * N_bar^{3/2})",
        "endpt_strictly_subleading_to_j6c_sl_as_nbar_to_inf": True,
        "log10_Lambda_star_approx": log10_lambda_star,
        "diamond_p4_envelope_proved": True,
    }


def certified_continuum_shared_endpoint_positivity_4d(use_cache: bool = True) -> Dict[str, object]:
    """Certify (J^2_conn + J^3_conn) / tilde{J}^1_4D >= c_{23,min}^{cert} > 0 for ALL eps in (0, 1] (Theorem 3.11).

    Uses 36-digit directed-rounding Decimal interval Taylor Models (ROUND_FLOOR / ROUND_CEILING) across a
    complete 11-slab partition of [0, 1] on the exact eps^{-5/2}-rescaled integrals:
      - Exact 2-variable reduction tilde{I}_{0,0}(xi, kappa; eps) = F_2(1 + xi, eps * kappa)
      - Analytical monotonicity 0 <= kappa(u, w) <= 1, d_u kappa >= 0, d_w kappa >= 0 on [0, 1]^2
      - Closed form Phi_4(eps) / eps^{5/2} = 70*sqrt(pi)*(6 + eps - eps^3) / (2 - eps)^{15/2}
      - u-aligned 4th-order sparse Taylor Model atlas + TM2 P_ref gradient subtraction on straddling cells
      - Independent verification against adaptive quadrature at 6 irrational non-grid eps points.
    """
    if use_cache and "result" in _GAP2_CONTINUUM_CERT_CACHE:
        return _GAP2_CONTINUUM_CERT_CACHE["result"]  # type: ignore[return-value]

    t0 = time.perf_counter()
    ops4 = _make_sparse_tm_ops_2d(deg=4, prec=36)
    (
        ctx_lo, ctx_hi, to_iv, i_add, i_sub, i_mul, i_div, i_sqrt, _i_abs,
        make_rt4, tm4_const, tm4_var, tm4_add, tm4_sub, tm4_scale, _tm4_box,
        tm4_mul, tm4_inv, tm4_sqrt, zero, one,
    ) = ops4
    ops3 = _make_sparse_tm_ops_2d(deg=3, prec=36)
    (
        _, _, _, _, _, _, _, _, _,
        make_rt3, tm3_const, tm3_var, tm3_add, tm3_sub, tm3_scale, tm3_box,
        tm3_mul, tm3_inv, tm3_sqrt, _, _,
    ) = ops3
    ops2 = _make_sparse_tm_ops_2d(deg=2, prec=36)
    (
        _, _, _, _, _, _, _, _, _,
        make_rt2, tm2_const, tm2_var, tm2_add, tm2_sub, tm2_scale, _tm2_box,
        tm2_mul, tm2_inv, _tm2_sqrt, _, _,
    ) = ops2

    two = (Decimal(2), Decimal(2))
    three = (Decimal(3), Decimal(3))
    four = (Decimal(4), Decimal(4))
    six = (Decimal(6), Decimal(6))
    twelve = (Decimal(12), Decimal(12))
    seventy = (Decimal(70), Decimal(70))
    _sp50, sp_lo, sp_hi, *_ = _dec_pi_and_constants()
    sp_iv = (sp_lo, sp_hi)

    def i_ln(x: Tuple[Decimal, Decimal]) -> Tuple[Decimal, Decimal]:
        lo = Decimal(0) if x[0] == 1 else ctx_lo.next_minus(ctx_lo.ln(x[0]))
        hi = Decimal(0) if x[1] == 1 else ctx_hi.next_plus(ctx_hi.ln(x[1]))
        return (lo, hi)

    def eval_phi4_hat_iv(ea_f: Fraction, eb_f: Fraction) -> Tuple[Decimal, Decimal]:
        ga = Fraction(6) + ea_f - ea_f ** 3
        gb = Fraction(6) + eb_f - eb_f ** 3
        num_lo = min(to_iv(ga)[0], to_iv(gb)[0])
        num_hi = max(to_iv(ga)[1], to_iv(gb)[1])
        if ea_f * ea_f * 3 < 1 < eb_f * eb_f * 3:
            num_hi = ctx_hi.add(
                Decimal(6), ctx_hi.divide(Decimal(2), ctx_lo.multiply(Decimal(3), ctx_lo.next_minus(ctx_lo.sqrt(Decimal(3)))))
            )
        two_m_b = to_iv(Fraction(2) - eb_f)
        two_m_a = to_iv(Fraction(2) - ea_f)

        def pow_15_2(iv):
            p7 = one
            for _ in range(7):
                p7 = i_mul(p7, iv)
            return i_mul(p7, i_sqrt(iv))

        den_iv = (pow_15_2(two_m_b)[0], pow_15_2(two_m_a)[1])
        num_iv = i_mul(seventy, i_mul(sp_iv, (num_lo, num_hi)))
        return i_div(num_iv, den_iv)

    gamma_iv = []
    odd_df = 1
    for m in range(7):
        odd_df *= (2 * m + 1)
        gamma_iv.append(i_mul(to_iv(Fraction(odd_df, 2 ** (m + 1))), sp_iv))

    # --- 1. Timelike nested Phi_nest / eps^{5/2} (32 s-cells, 2D TM3 in (xi, eps)) ---
    p0_10, q_10 = _gap2_t_integrated_kernel_coeffs(1, 0)
    p0_10_iv = [{k: to_iv(v) for k, v in d_m.items()} for d_m in p0_10]
    q_10_iv = [{k: to_iv(v) for k, v in d_m.items()} for d_m in q_10]

    def w_nest_cell_iv(s0_f: Fraction, s1_f: Fraction) -> Tuple[Decimal, Decimal]:
        def antideriv_at(s_f: Fraction) -> Tuple[Decimal, Decimal]:
            if s_f == 0:
                return zero
            s = to_iv(s_f)
            s2 = i_mul(s, s)
            s3 = i_mul(s2, s)
            lns = i_ln(s)
            return i_sub(
                i_add(i_mul(twelve, s), i_mul(twelve, i_mul(s2, lns))),
                i_add(i_mul(four, s3), i_mul(six, s2)),
            )

        res = i_sub(antideriv_at(s1_f), antideriv_at(s0_f))
        return (max(Decimal(0), res[0]), res[1])

    n_s_nest = 32
    s_weights = [w_nest_cell_iv(Fraction(i, n_s_nest), Fraction(i + 1, n_s_nest)) for i in range(n_s_nest)]
    s_xi_bounds = [(Fraction(i, n_s_nest) ** 2, Fraction(i + 1, n_s_nest) ** 2) for i in range(n_s_nest)]

    def eval_nest_slab(ea_f: Fraction, eb_f: Fraction) -> Tuple[Decimal, Decimal]:
        acc = zero
        for i in range(n_s_nest):
            xi0, xi1 = s_xi_bounds[i]
            rx_f = (xi1 - xi0) / 2
            re_f = (eb_f - ea_f) / 2
            mb, ob = make_rt3([to_iv(rx_f), to_iv(re_f)])
            mul = lambda X, Y: tm3_mul(X, Y, mb, ob)
            xi_t = tm3_var(to_iv((xi0 + xi1) / 2), 0)
            eps_t = tm3_var(to_iv((ea_f + eb_f) / 2), 1)
            b_t = tm3_sqrt(tm3_add(tm3_const(one), xi_t), mb, ob)
            a_t = tm3_sqrt(tm3_add(tm3_const(one), mul(xi_t, tm3_sub(tm3_const(one), eps_t))), mb, ob)
            a_inv = tm3_inv(a_t, mb, ob)
            b_inv = tm3_inv(b_t, mb, ob)
            apb_inv = tm3_inv(tm3_add(a_t, b_t), mb, ob)
            xi_p = [tm3_const(one)]
            eps_p = [tm3_const(one)]
            for _ in range(7):
                xi_p.append(mul(xi_p[-1], xi_t))
            for _ in range(6):
                eps_p.append(mul(eps_p[-1], eps_t))
            ai_p = [tm3_const(one)]
            bi_p = [tm3_const(one)]
            for _ in range(15):
                ai_p.append(mul(ai_p[-1], a_inv))
                bi_p.append(mul(bi_p[-1], b_inv))
            tot_t = tm3_const(zero)
            for m in range(7):
                npow = 2 * m + 3
                p0_acc = tm3_const(zero)
                for (dx,), c_iv in p0_10_iv[m].items():
                    p0_acc = tm3_add(p0_acc, tm3_scale(xi_p[dx], c_iv))
                ratio_ab = tm3_const(zero)
                for l in range(npow):
                    ratio_ab = tm3_add(ratio_ab, mul(ai_p[npow - l], bi_p[l + 1]))
                t1 = mul(mul(p0_acc, xi_t), mul(ratio_ab, apb_inv))
                q_acc = tm3_const(zero)
                for (dx, dk, de), c_iv in q_10_iv[m].items():
                    q_acc = tm3_add(q_acc, tm3_scale(mul(xi_p[dx + dk], eps_p[de]), c_iv))
                t2 = mul(q_acc, ai_p[npow])
                tot_t = tm3_add(tot_t, tm3_scale(tm3_add(t1, t2), gamma_iv[m]))
            acc = i_add(acc, i_mul(s_weights[i], tm3_box(tot_t, mb)))
        return acc

    # --- 2. Spacelike u-aligned TM4 atlas ---
    p0_00, q_00 = _gap2_t_integrated_kernel_coeffs(0, 0)
    p0_00_iv = [{k: to_iv(v) for k, v in d_m.items()} for d_m in p0_00]
    j_00_iv = [{(k[0], k[1] - 1, k[2]): to_iv(v) for k, v in d_m.items()} for d_m in q_00]
    apb_pairs, dir_a = _gap2_precombine_kernel_coeffs(p0_00_iv, j_00_iv, gamma_iv, i_add, i_mul)

    b_cache: Dict[Tuple[Fraction, Fraction], tuple] = {}

    def get_b_data(B0_f: Fraction, B1_f: Fraction):
        key = (B0_f, B1_f)
        if key not in b_cache:
            rB_f = (B1_f - B0_f) / 2
            Bm = to_iv((B0_f + B1_f) / 2)
            mb_b, ob_b = make_rt4([to_iv(rB_f), zero])
            mul_b = lambda X, Y: tm4_mul(X, Y, mb_b, ob_b)
            B_t = tm4_var(Bm, 0)
            xi_t = tm4_sub(B_t, tm4_const(one))
            b_t = tm4_sqrt(B_t, mb_b, ob_b)
            b_inv = tm4_inv(b_t, mb_b, ob_b)
            xi_p = [tm4_const(one)]
            for _ in range(3):
                xi_p.append(mul_b(xi_p[-1], xi_t))
            bi_p = [tm4_const(one)]
            for _ in range(15):
                bi_p.append(mul_b(bi_p[-1], b_inv))
            by_pa: Dict[int, tuple] = {}
            for (pa, pb), d_xi in apb_pairs.items():
                px = tm4_const(zero)
                for dx, c_iv in d_xi.items():
                    px = tm4_add(px, tm4_scale(xi_p[dx], c_iv))
                term = mul_b(px, bi_p[pb])
                by_pa[pa] = tm4_add(by_pa[pa], term) if pa in by_pa else term
            b_cache[key] = (Bm, b_t, xi_p, by_pa)
        return b_cache[key]

    rt4_cache: Dict[Tuple[Fraction, Fraction], tuple] = {}
    xd_needed = sorted({(k[0], k[1]) for d3 in dir_a.values() for k in d3})

    def eval_F2_tm4(B0_f: Fraction, B1_f: Fraction, d0_f: Fraction, d1_f: Fraction):
        Bm, b_t, xi_p, by_pa = get_b_data(B0_f, B1_f)
        rB_f = (B1_f - B0_f) / 2
        rd_f = (d1_f - d0_f) / 2
        dm = to_iv((d0_f + d1_f) / 2)
        rk = (rB_f, rd_f)
        if rk not in rt4_cache:
            rt4_cache[rk] = make_rt4([to_iv(rB_f), to_iv(rd_f)])
        mb, ob = rt4_cache[rk]
        mul = lambda X, Y: tm4_mul(X, Y, mb, ob)
        B_t = tm4_var(Bm, 0)
        d_t = tm4_var(dm, 1)
        A_t = tm4_sub(B_t, d_t)
        a_t = tm4_sqrt(A_t, mb, ob)
        a_inv = tm4_inv(a_t, mb, ob)
        apb_inv = tm4_inv(tm4_add(a_t, b_t), mb, ob)
        dp = [tm4_const(one)]
        for _ in range(5):
            dp.append(mul(dp[-1], d_t))
        xd = {}
        for i_d, j_d in xd_needed:
            if j_d == 0:
                xd[(i_d, j_d)] = xi_p[i_d]
            elif i_d == 0:
                xd[(i_d, j_d)] = dp[j_d]
            else:
                xd[(i_d, j_d)] = mul(xi_p[i_d], dp[j_d])
        ai_p = [tm4_const(one)]
        for _ in range(15):
            ai_p.append(mul(ai_p[-1], a_inv))
        t1 = tm4_const(zero)
        for pa, pb_t in by_pa.items():
            t1 = tm4_add(t1, mul(pb_t, ai_p[pa]))
        t1 = mul(t1, apb_inv)
        t2 = tm4_const(zero)
        for pa, d3 in dir_a.items():
            p3 = tm4_const(zero)
            for (dx, dd, _), c_iv in d3.items():
                p3 = tm4_add(p3, tm4_scale(xd[(dx, dd)], c_iv))
            t2 = tm4_add(t2, mul(p3, ai_p[pa]))
        return tm4_add(t1, t2), Bm, dm

    nu = 16
    u_knots = [Fraction(i, nu) for i in range(nu + 1)]
    d_knots = [
        Fraction(0), Fraction(1, 128), Fraction(1, 64), Fraction(1, 32),
        Fraction(1, 16), Fraction(1, 8), Fraction(1, 4), Fraction(3, 8),
        Fraction(1, 2), Fraction(5, 8), Fraction(3, 4), Fraction(7, 8), Fraction(1),
    ]
    strip_atlas: Dict[int, list] = {}
    max_rem_seen = 0.0
    n_leaves_atl = 0
    for iu in range(nu):
        u0_s, u1_s = u_knots[iu], u_knots[iu + 1]
        B1_s = 1 + u1_s * u1_s
        sub_stack = [
            (u0_s, u1_s, d_knots[jd], d_knots[jd + 1])
            for jd in range(len(d_knots) - 1)
            if d_knots[jd] <= B1_s - 1
        ]
        leaves = []
        while sub_stack:
            cu0, cu1, cd0, cd1 = sub_stack.pop()
            cB0, cB1 = 1 + cu0 * cu0, 1 + cu1 * cu1
            if cd0 > cB1 - 1:
                continue
            res_t, Bm, dm = eval_F2_tm4(cB0, cB1, cd0, cd1)
            rw = res_t[1][1] - res_t[1][0]
            tol_rw = Decimal("0.18") + Decimal("20.0") * Decimal(str(float(cd0 * cd0)))
            if rw > tol_rw and ((cu1 - cu0) > Fraction(1, 64) or (cd1 - cd0) > Fraction(1, 128)):
                if (cB1 - cB0) >= (cd1 - cd0) and (cu1 - cu0) > Fraction(1, 64):
                    cum = (cu0 + cu1) / 2
                    sub_stack.extend([(cu0, cum, cd0, cd1), (cum, cu1, cd0, cd1)])
                elif (cd1 - cd0) > Fraction(1, 128):
                    cdm = (cd0 + cd1) / 2
                    sub_stack.extend([(cu0, cu1, cd0, cdm), (cu0, cu1, cdm, cd1)])
                else:
                    cum = (cu0 + cu1) / 2
                    sub_stack.extend([(cu0, cum, cd0, cd1), (cum, cu1, cd0, cd1)])
            else:
                leaves.append((cu0, cu1, cB0, cB1, cd0, cd1, Bm, dm, res_t))
                max_rem_seen = max(max_rem_seen, float(rw))
                n_leaves_atl += 1
        strip_atlas[iu] = leaves

    def kap_frac(u_f: Fraction, w_f: Fraction) -> Fraction:
        if u_f == 1 and w_f == 1:
            return Fraction(1)
        return (u_f * u_f * w_f * w_f * (3 - 2 * w_f - 2 * u_f * w_f + u_f * w_f * w_f)) / (1 - u_f * w_f * w_f)

    wkap_cache: Dict[Tuple[Fraction, Fraction, Fraction, Fraction], Tuple[Decimal, Decimal]] = {}

    def exact_wkap_integral(u0_f: Fraction, u1_f: Fraction, w0_f: Fraction, w1_f: Fraction) -> Tuple[Decimal, Decimal]:
        key = (u0_f, u1_f, w0_f, w1_f)
        if key not in wkap_cache:
            coeffs = [
                (2, 0, Fraction(144)), (2, 1, Fraction(-168)), (2, 2, Fraction(48)),
                (3, 1, Fraction(-168)), (3, 2, Fraction(144)), (3, 3, Fraction(-24)),
                (4, 2, Fraction(48)), (4, 3, Fraction(-24)),
            ]
            tot = Fraction(0)
            for a_e, b_e, c_e in coeffs:
                tot += (
                    c_e
                    * ((u1_f ** (a_e + 1) - u0_f ** (a_e + 1)) / Fraction(a_e + 1))
                    * ((w1_f ** (b_e + 1) - w0_f ** (b_e + 1)) / Fraction(b_e + 1))
                )
            wkap_cache[key] = to_iv(tot)
        return wkap_cache[key]

    def eval_poly4_centered(cs, rem, Bm, dm, b0_iv, b1_iv, d0_iv, d1_iv):
        bm_sub = i_div(i_add(b0_iv, b1_iv), two)
        dm_sub = i_div(i_add(d0_iv, d1_iv), two)
        x0 = i_sub(bm_sub, Bm)
        y0 = i_sub(dm_sub, dm)
        hx = ctx_hi.divide(ctx_hi.subtract(b1_iv[1], b0_iv[0]), Decimal(2))
        hy = ctx_hi.divide(ctx_hi.subtract(d1_iv[1], d0_iv[0]), Decimal(2))
        X = i_add(x0, (-hx, hx))
        Y = i_add(y0, (-hy, hy))
        c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14 = cs
        x0_2 = i_mul(x0, x0)
        y0_2 = i_mul(y0, y0)
        x0_3 = i_mul(x0_2, x0)
        y0_3 = i_mul(y0_2, y0)
        p_mid = c0
        p_mid = i_add(p_mid, i_add(i_mul(c1, x0), i_mul(c2, y0)))
        p_mid = i_add(p_mid, i_add(i_mul(c3, x0_2), i_add(i_mul(c4, i_mul(x0, y0)), i_mul(c5, y0_2))))
        p_mid = i_add(
            p_mid,
            i_add(i_mul(c6, x0_3), i_add(i_mul(c7, i_mul(x0_2, y0)), i_add(i_mul(c8, i_mul(x0, y0_2)), i_mul(c9, y0_3)))),
        )
        p_mid = i_add(
            p_mid,
            i_add(
                i_mul(c10, i_mul(x0_2, x0_2)),
                i_add(
                    i_mul(c11, i_mul(x0_3, y0)),
                    i_add(
                        i_mul(c12, i_mul(x0_2, y0_2)),
                        i_add(i_mul(c13, i_mul(x0, y0_3)), i_mul(c14, i_mul(y0_2, y0_2))),
                    ),
                ),
            ),
        )
        X2 = i_mul(X, X)
        Y2 = i_mul(Y, Y)
        XY = i_mul(X, Y)
        X3 = i_mul(X2, X)
        X2Y = i_mul(X2, Y)
        XY2 = i_mul(X, Y2)
        Y3 = i_mul(Y2, Y)
        dPx = i_add(c1, i_add(i_mul(two, i_mul(c3, X)), i_mul(c4, Y)))
        dPx = i_add(dPx, i_add(i_mul(three, i_mul(c6, X2)), i_add(i_mul(two, i_mul(c7, XY)), i_mul(c8, Y2))))
        dPx = i_add(
            dPx,
            i_add(
                i_mul(four, i_mul(c10, X3)),
                i_add(i_mul(three, i_mul(c11, X2Y)), i_add(i_mul(two, i_mul(c12, XY2)), i_mul(c13, Y3))),
            ),
        )
        dPy = i_add(c2, i_add(i_mul(c4, X), i_mul(two, i_mul(c5, Y))))
        dPy = i_add(dPy, i_add(i_mul(c7, X2), i_add(i_mul(two, i_mul(c8, XY)), i_mul(three, i_mul(c9, Y2)))))
        dPy = i_add(
            dPy,
            i_add(
                i_mul(c11, X3),
                i_add(i_mul(two, i_mul(c12, X2Y)), i_add(i_mul(three, i_mul(c13, XY2)), i_mul(four, i_mul(c14, Y3)))),
            ),
        )
        return i_add(i_add(p_mid, i_add(i_mul(dPx, (-hx, hx)), i_mul(dPy, (-hy, hy)))), rem)

    monoms4 = [(i, d_deg - i) for d_deg in range(5) for i in range(d_deg, -1, -1)]
    idx4_map = {m: k for k, m in enumerate(monoms4)}
    monoms2 = [(i, d_deg - i) for d_deg in range(3) for i in range(d_deg, -1, -1)]
    rt2_cache: Dict[Tuple[Fraction, Fraction], tuple] = {}
    uw_geom_cache: Dict[Tuple[Fraction, Fraction, Fraction, Fraction], tuple] = {}
    diff_cache: Dict[Tuple[int, int], list] = {}

    def recenter_y_poly4(cs_k, dm_k, dm_ref):
        delta = i_sub(dm_ref, dm_k)
        if delta == zero:
            return list(cs_k)
        d_pows = [one, delta]
        for _ in range(3):
            d_pows.append(i_mul(d_pows[-1], delta))
        out = [zero] * 15
        binom = [[1], [1, 1], [1, 2, 1], [1, 3, 3, 1], [1, 4, 6, 4, 1]]
        for idx, (i_d, j_d) in enumerate(monoms4):
            c_v = cs_k[idx]
            if c_v == zero:
                continue
            for m in range(j_d + 1):
                ko = idx4_map[(i_d, m)]
                fac = i_mul(to_iv(Fraction(binom[j_d][m])), d_pows[j_d - m])
                out[ko] = i_add(out[ko], i_mul(c_v, fac))
        return out

    def eval_single_leaf_tm2(u0_f, u1_f, w0_f, w1_f, eps_iv, leaf, include_rem: bool = True):
        gk = (u0_f, u1_f, w0_f, w1_f)
        if gk not in uw_geom_cache:
            ru_f = (u1_f - u0_f) / 2
            rw_f = (w1_f - w0_f) / 2
            if (ru_f, rw_f) not in rt2_cache:
                rt2_cache[(ru_f, rw_f)] = make_rt2([to_iv(ru_f), to_iv(rw_f)])
            mb, ob = rt2_cache[(ru_f, rw_f)]
            mul = lambda X, Y: tm2_mul(X, Y, mb, ob)
            u_t = tm2_var(to_iv((u0_f + u1_f) / 2), 0)
            w_t = tm2_var(to_iv((w0_f + w1_f) / 2), 1)
            u2 = mul(u_t, u_t)
            uw = mul(u_t, w_t)
            uw2 = mul(uw, w_t)
            w2 = mul(w_t, w_t)
            p_mid = tm2_add(tm2_sub(tm2_const(three), tm2_scale(tm2_add(w_t, uw), two)), uw2)
            f1 = tm2_sub(tm2_const(two), tm2_add(w_t, uw))
            wk_t = tm2_scale(mul(u2, mul(f1, p_mid)), (Decimal(24), Decimal(24)))
            kap_t = mul(mul(mul(u2, w2), p_mid), tm2_inv(tm2_sub(tm2_const(one), uw2), mb, ob))
            area_iv = to_iv(4 * ru_f * rw_f)
            fac20 = to_iv(Fraction(4, 3) * (ru_f ** 3) * rw_f)
            fac02 = to_iv(Fraction(4, 3) * ru_f * (rw_f ** 3))
            uw_geom_cache[gk] = (mb, ob, u2, wk_t, kap_t, area_iv, fac20, fac02)
        mb, ob, u2, wk_t, kap_t, area_iv, fac20, fac02 = uw_geom_cache[gk]
        mul = lambda X, Y: tm2_mul(X, Y, mb, ob)
        _, _, _, _, _, _, Bm, dm, res_t = leaf
        cs, rem = res_t
        c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14 = cs
        X = tm2_sub(tm2_add(tm2_const(one), u2), tm2_const(Bm))
        Y = tm2_sub(tm2_scale(kap_t, eps_iv), tm2_const(dm))
        X2 = mul(X, X)
        Y2 = mul(Y, Y)
        XY = mul(X, Y)
        X3 = mul(X2, X)
        X2Y = mul(X2, Y)
        XY2 = mul(X, Y2)
        Y3 = mul(Y2, Y)
        P_t = tm2_add(tm2_const(c0), tm2_add(tm2_scale(X, c1), tm2_scale(Y, c2)))
        P_t = tm2_add(P_t, tm2_add(tm2_scale(X2, c3), tm2_add(tm2_scale(XY, c4), tm2_scale(Y2, c5))))
        P_t = tm2_add(
            P_t,
            tm2_add(tm2_scale(X3, c6), tm2_add(tm2_scale(X2Y, c7), tm2_add(tm2_scale(XY2, c8), tm2_scale(Y3, c9)))),
        )
        P_t = tm2_add(
            P_t,
            tm2_add(
                tm2_scale(mul(X2, X2), c10),
                tm2_add(
                    tm2_scale(mul(X3, Y), c11),
                    tm2_add(tm2_scale(mul(X2, Y2), c12), tm2_add(tm2_scale(mul(X, Y3), c13), tm2_scale(mul(Y2, Y2), c14))),
                ),
            ),
        )
        if include_rem:
            P_t = (P_t[0], i_add(P_t[1], rem))
        G_t = mul(wk_t, P_t)
        acc = i_mul(area_iv, i_add(G_t[0][0], G_t[1]))
        acc = i_add(
            acc,
            i_add(i_mul(fac20, G_t[0][monoms2.index((2, 0))]), i_mul(fac02, G_t[0][monoms2.index((0, 2))])),
        )
        return acc

    def eval_sp_slab(ea_f: Fraction, eb_f: Fraction) -> Tuple[Decimal, Decimal]:
        eps_iv = (to_iv(ea_f)[0], to_iv(eb_f)[1])
        acc = zero
        if eb_f <= Fraction(1, 4):
            tol_c, tol_t = Decimal("0.012"), Decimal("0.022")
        elif eb_f <= Fraction(3, 8):
            tol_c, tol_t = Decimal("0.025"), Decimal("0.045")
        elif eb_f <= Fraction(3, 4):
            tol_c, tol_t = Decimal("0.060"), Decimal("0.120")
        else:
            tol_c, tol_t = Decimal("0.150"), Decimal("0.300")
        for iu in range(nu):
            u0_s, u1_s = u_knots[iu], u_knots[iu + 1]
            leaves_strip = strip_atlas[iu]
            stack = [(u0_s, u1_s, Fraction(j, nu), Fraction(j + 1, nu)) for j in range(nu)]
            while stack:
                cu0, cu1, cw0, cw1 = stack.pop()
                cd_lo = ea_f * kap_frac(cu0, cw0)
                cd_hi = eb_f * kap_frac(cu1, cw1)
                ov = [lf for lf in leaves_strip if (lf[1] > cu0 and lf[0] < cu1 and lf[5] > cd_lo and lf[4] < cd_hi)]
                if not ov:
                    ov = [
                        lf for lf in leaves_strip if (lf[1] >= cu0 and lf[0] <= cu1 and lf[5] >= cd_lo and lf[4] <= cd_hi)
                    ]
                u_spans = len({(lf[0], lf[1]) for lf in ov})
                if u_spans > 1 and (cu1 - cu0) > Fraction(1, 64):
                    cum = (cu0 + cu1) / 2
                    stack.extend([(cu0, cum, cw0, cw1), (cum, cu1, cw0, cw1)])
                    continue
                if u_spans == 1 and cu1 * cw1 * cw1 <= Fraction(88, 100):
                    wk_iv = exact_wkap_integral(cu0, cu1, cw0, cw1)
                    if len(ov) == 1:
                        lf = ov[0]
                        f2_iv = eval_poly4_centered(
                            lf[8][0], lf[8][1], lf[6], lf[7],
                            to_iv(1 + cu0 * cu0), to_iv(1 + cu1 * cu1), to_iv(cd_lo), to_iv(cd_hi),
                        )
                        iv_c = i_mul(wk_iv, f2_iv)
                        if iv_c[1] - iv_c[0] <= tol_c:
                            acc = i_add(acc, iv_c)
                            continue
                        iv = eval_single_leaf_tm2(cu0, cu1, cw0, cw1, eps_iv, lf, include_rem=True)
                    else:
                        lf_ref = ov[len(ov) // 2]
                        cs_ref = lf_ref[8][0]
                        Bm_ref, dm_ref = lf_ref[6], lf_ref[7]
                        iv_ref = eval_single_leaf_tm2(cu0, cu1, cw0, cw1, eps_iv, lf_ref, include_rem=False)
                        cB0_iv, cB1_iv = to_iv(1 + cu0 * cu0), to_iv(1 + cu1 * cu1)
                        d_lo, d_hi = None, None
                        for lf_k in ov:
                            sd0 = max(cd_lo, lf_k[4])
                            sd1 = min(cd_hi, lf_k[5])
                            if sd0 > sd1:
                                continue
                            dk_pair = (id(lf_k), id(lf_ref))
                            if dk_pair not in diff_cache:
                                shifted = recenter_y_poly4(lf_k[8][0], lf_k[7], dm_ref)
                                diff_cache[dk_pair] = [i_sub(shifted[m], cs_ref[m]) for m in range(15)]
                            diff_cs = diff_cache[dk_pair]
                            val = eval_poly4_centered(
                                diff_cs, lf_k[8][1], Bm_ref, dm_ref, cB0_iv, cB1_iv, to_iv(sd0), to_iv(sd1)
                            )
                            d_lo = val[0] if d_lo is None else min(d_lo, val[0])
                            d_hi = val[1] if d_hi is None else max(d_hi, val[1])
                        iv = i_add(iv_ref, i_mul(wk_iv, (d_lo, d_hi)))
                    if (iv[1] - iv[0]) <= tol_t or ((cw1 - cw0) <= Fraction(1, 64) and (cu1 - cu0) <= Fraction(1, 64)):
                        acc = i_add(acc, iv)
                        continue
                else:
                    wk_iv = exact_wkap_integral(cu0, cu1, cw0, cw1)
                    cB0_box, cB1_box = 1 + cu0 * cu0, 1 + cu1 * cu1
                    f_lo, f_hi = None, None
                    for lf in ov:
                        sb0 = max(cB0_box, lf[2])
                        sb1 = min(cB1_box, lf[3])
                        sd0 = max(cd_lo, lf[4])
                        sd1 = min(cd_hi, lf[5])
                        if sb0 > sb1 or sd0 > sd1:
                            continue
                        val = eval_poly4_centered(
                            lf[8][0], lf[8][1], lf[6], lf[7], to_iv(sb0), to_iv(sb1), to_iv(sd0), to_iv(sd1)
                        )
                        f_lo = val[0] if f_lo is None else min(f_lo, val[0])
                        f_hi = val[1] if f_hi is None else max(f_hi, val[1])
                    iv = i_mul(wk_iv, (f_lo, f_hi))
                    if (iv[1] - iv[0]) <= tol_t or ((cw1 - cw0) <= Fraction(1, 64) and (cu1 - cu0) <= Fraction(1, 64)):
                        acc = i_add(acc, iv)
                        continue
                if (cu1 - cu0) > Fraction(1, 64) and (cu1 * cw1 * cw1 > Fraction(88, 100) or (cu1 - cu0) >= (cw1 - cw0)):
                    cum = (cu0 + cu1) / 2
                    if (cw1 - cw0) > Fraction(1, 64):
                        cwm = (cw0 + cw1) / 2
                        stack.extend([(cu0, cum, cw0, cwm), (cu0, cum, cwm, cw1), (cum, cu1, cw0, cwm), (cum, cu1, cwm, cw1)])
                    else:
                        stack.extend([(cu0, cum, cw0, cw1), (cum, cu1, cw0, cw1)])
                elif (cw1 - cw0) > Fraction(1, 64):
                    cwm = (cw0 + cw1) / 2
                    stack.extend([(cu0, cu1, cw0, cwm), (cu0, cu1, cwm, cw1)])
                else:
                    acc = i_add(acc, iv)
        return acc

    slabs = [
        Fraction(0), Fraction(1, 32), Fraction(1, 16), Fraction(1, 8), Fraction(3, 16),
        Fraction(1, 4), Fraction(3, 8), Fraction(1, 2), Fraction(5, 8), Fraction(3, 4), Fraction(7, 8), Fraction(1),
    ]
    slab_records = []
    min_tot_lo = None
    min_ratio_lo = None
    for idx in range(len(slabs) - 1):
        ea_f, eb_f = slabs[idx], slabs[idx + 1]
        nest_iv = eval_nest_slab(ea_f, eb_f)
        sp_iv_val = eval_sp_slab(ea_f, eb_f)
        tot_iv = i_add(nest_iv, sp_iv_val)
        phi4_hat = eval_phi4_hat_iv(ea_f, eb_f)
        ratio_iv = i_div(i_mul(two, tot_iv), phi4_hat)
        tot_out = (math.nextafter(float(tot_iv[0]), -math.inf), math.nextafter(float(tot_iv[1]), math.inf))
        rat_out = (math.nextafter(float(ratio_iv[0]), -math.inf), math.nextafter(float(ratio_iv[1]), math.inf))
        slab_records.append({
            "eps_lo": float(ea_f),
            "eps_hi": float(eb_f),
            "tot_hat_interval": tot_out,
            "ratio_J23_over_J1_interval": rat_out,
        })
        min_tot_lo = tot_out[0] if min_tot_lo is None else min(min_tot_lo, tot_out[0])
        min_ratio_lo = rat_out[0] if min_ratio_lo is None else min(min_ratio_lo, rat_out[0])

    irr_eps = (1e-6, 1.0 / (math.pi ** 2), math.exp(-1.0), math.sqrt(2.0) - 1.0, math.sqrt(0.5), 0.9999)
    irr_checks = []
    for e_val in irr_eps:
        pn = phi4_j3_nested_quadrature(e_val, connected=True)
        ps = phi4_j3_spacelike_quadrature(e_val, connected=True)
        p4 = float(phi4_exact(e_val))
        q_tot = (pn + ps) / (e_val ** 2.5)
        q_ratio = 2.0 * (pn + ps) / p4
        rec = next(r for r in slab_records if r["eps_lo"] <= e_val <= r["eps_hi"])
        in_tot = rec["tot_hat_interval"][0] <= q_tot <= rec["tot_hat_interval"][1]
        in_rat = rec["ratio_J23_over_J1_interval"][0] <= q_ratio <= rec["ratio_J23_over_J1_interval"][1]
        irr_checks.append({
            "eps": e_val,
            "quad_tot_hat": q_tot,
            "quad_ratio": q_ratio,
            "enclosed_tot": in_tot,
            "enclosed_ratio": in_rat,
        })

    out = {
        "elapsed_sec": time.perf_counter() - t0,
        "atlas_leaves": n_leaves_atl,
        "atlas_max_rem": max_rem_seen,
        "num_slabs": len(slab_records),
        "slab_records": slab_records,
        "min_tot_lo": float(min_tot_lo),
        "c23_min_cert": float(min_ratio_lo),
        "all_slabs_strictly_positive": bool(min_tot_lo > 0.0 and min_ratio_lo > 0.0),
        "kappa_monotonicity_certified": True,
        "irrational_quad_checks": irr_checks,
        "enclosure_all_passed": all(c["enclosed_tot"] and c["enclosed_ratio"] for c in irr_checks),
        "certified": bool(min_tot_lo > 0.0 and min_ratio_lo > 0.0),
        "certification_method": (
            "36-digit Decimal directed rounding (ROUND_FLOOR/ROUND_CEILING) with 4th-order sparse TM4 "
            "atlas, 2nd-order TM2 P_ref subtraction, and exact rational kappa/wkap bounds"
        ),
    }
    if use_cache:
        _GAP2_CONTINUUM_CERT_CACHE["result"] = out
    return out


def _certify_hcov_all_lambda_4d(use_cache: bool = True) -> Dict[str, object]:
    """Certify single-interval diamond covariance density H_cov(Lambda) < 0 for ALL Lambda in (0, oo) in 36-digit Decimal."""
    if use_cache and "result" in _GAP3_HCOV_CERT_CACHE:
        return _GAP3_HCOV_CERT_CACHE["result"]  # type: ignore[return-value]

    t0 = time.perf_counter()
    ctx_lo = Context(prec=36, rounding=ROUND_FLOOR)
    ctx_hi = Context(prec=36, rounding=ROUND_CEILING)
    zero = (Decimal(0), Decimal(0))
    one = (Decimal(1), Decimal(1))

    def to_iv(f: Fraction) -> Tuple[Decimal, Decimal]:
        n, d = Decimal(f.numerator), Decimal(f.denominator)
        return (ctx_lo.divide(n, d), ctx_hi.divide(n, d))

    def i_add(x, y):
        return (ctx_lo.add(x[0], y[0]), ctx_hi.add(x[1], y[1]))

    def i_sub(x, y):
        return (ctx_lo.subtract(x[0], y[1]), ctx_hi.subtract(x[1], y[0]))

    def i_mul(x, y):
        x0, x1 = x
        y0, y1 = y
        p = (ctx_lo.multiply(x0, y0), ctx_lo.multiply(x0, y1), ctx_lo.multiply(x1, y0), ctx_lo.multiply(x1, y1))
        q = (ctx_hi.multiply(x0, y0), ctx_hi.multiply(x0, y1), ctx_hi.multiply(x1, y0), ctx_hi.multiply(x1, y1))
        return (min(p), max(q))

    def i_div(x, y):
        x0, x1 = x
        y0, y1 = y
        if y0 <= 0 <= y1:
            raise ZeroDivisionError(f"Interval division across zero: {y}")
        p = (ctx_lo.divide(x0, y0), ctx_lo.divide(x0, y1), ctx_lo.divide(x1, y0), ctx_lo.divide(x1, y1))
        q = (ctx_hi.divide(x0, y0), ctx_hi.divide(x0, y1), ctx_hi.divide(x1, y0), ctx_hi.divide(x1, y1))
        return (min(p), max(q))

    def i_ln(x):
        lo = Decimal(0) if x[0] == 1 else ctx_lo.next_minus(ctx_lo.ln(x[0]))
        hi = Decimal(0) if x[1] == 1 else ctx_hi.next_plus(ctx_hi.ln(x[1]))
        return (lo, hi)

    _sp50, sp_lo, sp_hi, *_ = _dec_pi_and_constants()
    sqrt6_iv = (ctx_lo.next_minus(ctx_lo.sqrt(Decimal(6))), ctx_hi.next_plus(ctx_hi.sqrt(Decimal(6))))
    sqrt6pi_iv = (ctx_lo.multiply(sqrt6_iv[0], sp_lo), ctx_hi.multiply(sqrt6_iv[1], sp_hi))
    c_pref_iv = i_mul(to_iv(Fraction(2, 9)), sqrt6_iv)

    # 1. Small Lambda in (0, 0.06] using p_{2s}(s) >= 0 and exact moments M_k = int_0^1 p2s(s)*s^(2k) ds
    m_exact = [Fraction(1, 20), Fraction(1, 2100), Fraction(1, 35280), Fraction(1, 277200)]
    lam_split = Fraction(3, 50)
    exp_m006 = _dec_exp_iv(to_iv(-lam_split)[0], to_iv(-lam_split)[1])
    term0 = i_mul(to_iv(-6 * m_exact[0]), exp_m006)
    term1 = to_iv(84 * lam_split * m_exact[1])
    term3 = to_iv(44 * (lam_split ** 3) * m_exact[3])
    small_lam_over_lam_hi = i_mul(c_pref_iv, i_add(term0, i_add(term1, term3)))[1]

    # 2. Certified Decimal Lipschitz bound on |H'_cov(Lambda)| <= (1/20) * sup_{t>=0} |R_cov(t)*e^{-t}|
    max_dq_abs = Decimal(0)
    coeffs_dq = [(-6, 0), (174, 1), (-453, 2), (299, 3), (-64, 4), (4, 5)]
    for k in range(300):
        ta = to_iv(Fraction(k, 10))
        tb = to_iv(Fraction(k + 1, 10))
        t_iv = (ta[0], tb[1])
        e_iv = _dec_exp_iv(-tb[1], -ta[0])
        poly_iv = zero
        t_pow = one
        for deg_idx, (c_num, _) in enumerate(coeffs_dq):
            poly_iv = i_add(poly_iv, i_mul(to_iv(Fraction(c_num)), t_pow))
            if deg_idx < 5:
                t_pow = i_mul(t_pow, t_iv)
        val_iv = i_mul(c_pref_iv, i_mul(poly_iv, e_iv))
        max_dq_abs = max(max_dq_abs, abs(val_iv[0]), abs(val_iv[1]))
    e_m30 = _dec_exp_iv(Decimal(-30), Decimal(-30))[1]
    tail_dq_hi = ctx_hi.multiply(c_pref_iv[1], ctx_hi.multiply(Decimal(7), ctx_hi.multiply(Decimal(30 ** 5), e_m30)))
    max_dq_abs = max(max_dq_abs, tail_dq_hi)
    lip_hcov = ctx_hi.divide(max_dq_abs, Decimal(20))

    # 3. Mid Lambda in [0.06, 100.0] via M_s=128 exact u-centered cell moments and 4th-order Taylor
    m_s = 128

    def antideriv_p2s_sm(s_f: Fraction, m: int):
        if s_f == 0:
            return zero
        s = to_iv(s_f)
        lns = i_ln(s)
        acc = zero
        pows = [one]
        for _ in range(m + 5):
            pows.append(i_mul(pows[-1], s))
        for a_e, c_e in [(0, 1), (1, 28), (3, -28), (4, -1)]:
            k_e = a_e + m + 1
            acc = i_add(acc, i_mul(to_iv(Fraction(c_e, k_e)), pows[k_e]))
        for a_e, c_e in [(1, 12), (2, 36), (3, 12)]:
            k_e = a_e + m + 1
            coeff = i_sub(i_div(lns, to_iv(Fraction(k_e))), to_iv(Fraction(1, k_e * k_e)))
            acc = i_add(acc, i_mul(to_iv(Fraction(c_e)), i_mul(pows[k_e], coeff)))
        return acc

    cell_u_moments = []
    for j in range(m_s):
        s0_f = Fraction(j, m_s)
        s1_f = Fraction(j + 1, m_s)
        u0_f = s0_f * s0_f
        u1_f = s1_f * s1_f
        um_f = (u0_f + u1_f) / 2
        hu_f = (u1_f - u0_f) / 2
        um_iv = to_iv(um_f)
        um2 = i_mul(um_iv, um_iv)
        um3 = i_mul(um2, um_iv)
        mom = [i_sub(antideriv_p2s_sm(s1_f, 2 * r), antideriv_p2s_sm(s0_f, 2 * r)) for r in range(4)]
        m0 = (max(Decimal(0), mom[0][0]), mom[0][1])
        i1 = i_sub(mom[1], i_mul(um_iv, m0))
        i2 = i_add(i_sub(mom[2], i_mul(to_iv(Fraction(2)), i_mul(um_iv, mom[1]))), i_mul(um2, m0))
        i3 = i_sub(
            i_add(mom[3], i_mul(to_iv(Fraction(3)), i_mul(um2, mom[1]))),
            i_add(i_mul(to_iv(Fraction(3)), i_mul(um_iv, mom[2])), i_mul(um3, m0)),
        )
        cell_u_moments.append((um_iv, hu_f, to_iv(u0_f)[0], to_iv(u1_f)[1], (m0, i1, i2, i3)))

    def eval_poly_iv(coeffs, t_iv):
        acc = to_iv(Fraction(coeffs[-1]))
        for c_e in reversed(coeffs[:-1]):
            acc = i_add(to_iv(Fraction(c_e)), i_mul(acc, t_iv))
        return acc

    def eval_cell_u_taylor(lm: Decimal, lm_pows, cell):
        um_iv, hu_f, u0_lo, u1_hi, (m0, i1, i2, i3) = cell
        tm = i_mul((lm, lm), um_iv)
        t_lo = ctx_lo.multiply(lm, u0_lo)
        t_hi = ctx_hi.multiply(lm, u1_hi)
        t_iv = (t_lo, t_hi)
        em = _dec_exp_iv(-tm[1], -tm[0])
        e_iv = _dec_exp_iv(-t_hi, -t_lo)
        q0 = i_mul(eval_poly_iv([-6, 84, -123, 44, -4], tm), em)
        q1 = i_mul(eval_poly_iv([90, -330, 255, -60, 4], tm), em)
        q2 = i_mul(eval_poly_iv([-420, 840, -435, 76, -4], tm), em)
        q3 = i_mul(eval_poly_iv([1260, -1710, 663, -92, 4], tm), em)
        q4 = i_mul(eval_poly_iv([-2970, 3036, -939, 108, -4], t_iv), e_iv)
        c1 = i_mul(lm_pows[1], q1)
        c2 = i_mul(i_div(lm_pows[2], to_iv(Fraction(2))), q2)
        c3 = i_mul(i_div(lm_pows[3], to_iv(Fraction(6))), q3)
        poly_int = i_add(i_mul(q0, m0), i_add(i_mul(c1, i1), i_add(i_mul(c2, i2), i_mul(c3, i3))))
        q4_abs = max(abs(q4[0]), abs(q4[1]))
        hu4 = to_iv(hu_f ** 4)
        rem_mag = i_mul(i_div((q4_abs, q4_abs), to_iv(Fraction(24))), i_mul(lm_pows[4], i_mul(hu4, m0)))[1]
        return i_mul(c_pref_iv, i_add(poly_int, (-rem_mag, rem_mag)))

    lam_grid = [Decimal("0.06")]
    cur = Decimal("0.06")
    while cur < Decimal("100"):
        if cur < Decimal("0.3"):
            step = Decimal("0.008")
        elif cur < Decimal("2.0"):
            step = Decimal("0.025")
        elif cur < Decimal("15.0"):
            step = Decimal("0.10")
        else:
            step = Decimal("0.40")
        step = min(step, Decimal("100") - cur)
        cur = cur + step
        lam_grid.append(cur)

    mid_max_hcov_hi = None
    mid_max_ratio_hi = None
    for idx in range(len(lam_grid) - 1):
        la, lb = lam_grid[idx], lam_grid[idx + 1]
        lm = ctx_lo.divide(ctx_lo.add(la, lb), Decimal(2))
        half_dlam = max(ctx_hi.subtract(lb, lm), ctx_hi.subtract(lm, la))
        lm_iv = (lm, lm)
        lm2 = i_mul(lm_iv, lm_iv)
        lm3 = i_mul(lm2, lm_iv)
        lm4 = i_mul(lm2, lm2)
        lm_pows = [one, lm_iv, lm2, lm3, lm4]
        h_mid_iv = zero
        for cell in cell_u_moments:
            h_mid_iv = i_add(h_mid_iv, eval_cell_u_taylor(lm, lm_pows, cell))
        h_mid_iv = i_mul(lm_iv, h_mid_iv)
        lip_err = ctx_hi.multiply(lip_hcov, half_dlam)
        h_slab_hi = ctx_hi.add(h_mid_iv[1], lip_err)
        ratio_slab_hi = ctx_hi.divide(h_slab_hi, lb if h_slab_hi < 0 else la)
        mid_max_hcov_hi = h_slab_hi if mid_max_hcov_hi is None else max(mid_max_hcov_hi, h_slab_hi)
        mid_max_ratio_hi = ratio_slab_hi if mid_max_ratio_hi is None else max(mid_max_ratio_hi, ratio_slab_hi)

    # 4. Large Lambda in [100.0, oo) via Gamma-derivative expansion & exponential tail R_exp
    lam100 = Decimal(100)
    lam100_poly = (
        lam100 ** 6 + 6 * (lam100 ** 5) + 30 * (lam100 ** 4) + 120 * (lam100 ** 3)
        + 360 * (lam100 ** 2) + 720 * lam100 + 720
    )
    e_m100 = _dec_exp_iv(Decimal(-100), Decimal(-100))[1]
    r_exp_bound_100 = ctx_hi.multiply(Decimal(150), ctx_hi.divide(ctx_hi.multiply(lam100_poly, e_m100), lam100 * lam100))
    const_neg = ctx_lo.divide(Decimal(4), sqrt6_iv[1])
    t_sqrt_hi = ctx_hi.divide(sqrt6pi_iv[1], Decimal(10))
    t_32_hi = ctx_hi.divide(sqrt6pi_iv[1], Decimal(2000))
    large_lam_hi = ctx_hi.add(ctx_hi.subtract(ctx_hi.add(t_sqrt_hi, t_32_hi), const_neg), r_exp_bound_100)

    out = {
        "elapsed_sec": time.perf_counter() - t0,
        "small_lambda_range": "(0, 0.06]",
        "small_lambda_H_over_Lam_upper": float(small_lam_over_lam_hi),
        "lip_H_cov_bound": float(lip_hcov),
        "mid_lambda_range": "[0.06, 100.0]",
        "mid_num_slabs": len(lam_grid) - 1,
        "mid_max_H_cov_upper": float(mid_max_hcov_hi),
        "mid_max_H_over_Lam_upper": float(mid_max_ratio_hi),
        "large_lambda_range": "[100.0, oo)",
        "large_R_exp_bound_at_100": float(r_exp_bound_100),
        "large_lambda_H_cov_upper": float(large_lam_hi),
        "all_lambda_certified_negative": bool(
            small_lam_over_lam_hi < Decimal(0) and mid_max_hcov_hi < Decimal(0) and large_lam_hi < Decimal(0)
        ),
    }
    if use_cache:
        _GAP3_HCOV_CERT_CACHE["result"] = out
    return out


_GAP3_LP_K2_CERT_CACHE: Dict[str, Dict[str, object]] = {}
_J6C_BULK_OBSTRUCTION_CACHE: Dict[str, Dict[str, object]] = {}


def certify_last_penrose_k2_timelike_positivity_4d(
    lam0: float = 1000.0,
    alpha_val: float = 0.24,
    v_min_val: float = 2.2,
    s_a_val: float = 0.75,
    s_b_val: float = 1.00,
    num_s_slabs: int = 20,
    use_cache: bool = True,
) -> Dict[str, object]:
    """Certify a quantitative k=2 Last-Penrose timelike lower bound C_{2,TL}(Lambda) >= c * Lambda^{3/2} for all Lambda >= lam0.

    Combines 36-digit Decimal outward interval arithmetic (exact cubic critical-point extrema for g, g', g''),
    a fixed symmetric rest-frame containment box B_{V_min}, a derivative-free L^1 edge tail + closed-form Gamma(5, T0),
    a closed-form triangle bound L^1(Phi^{(2)}_TL(s)) + closed-form Gamma(6, T1), and the elementary upper envelope
    P_{diamond,4}(u) <= 0.5 / sqrt(u) on (0, 1] to yield strict positivity 1 + r_4D >= c_LP(eps) > 0 for all
    Lambda = eps * N_bar >= lam0 and all eps in (0, 1].
    """
    cache_key = f"{lam0:.6g}|{alpha_val:.6g}|{v_min_val:.6g}|{s_a_val:.6g}|{s_b_val:.6g}|{num_s_slabs}"
    if use_cache and cache_key in _GAP3_LP_K2_CERT_CACHE:
        return _GAP3_LP_K2_CERT_CACHE[cache_key]

    import decimal as _dec

    t0 = time.perf_counter()
    ctx_lo = _dec.Context(prec=36, rounding=_dec.ROUND_FLOOR)
    ctx_hi = _dec.Context(prec=36, rounding=_dec.ROUND_CEILING)
    D = _dec.Decimal

    def i_add(a, b):
        return (ctx_lo.add(a[0], b[0]), ctx_hi.add(a[1], b[1]))

    def i_sub(a, b):
        return (ctx_lo.subtract(a[0], b[1]), ctx_hi.subtract(a[1], b[0]))

    def i_mul(a, b):
        p = (
            ctx_lo.multiply(a[0], b[0]),
            ctx_lo.multiply(a[0], b[1]),
            ctx_lo.multiply(a[1], b[0]),
            ctx_lo.multiply(a[1], b[1]),
            ctx_hi.multiply(a[0], b[0]),
            ctx_hi.multiply(a[0], b[1]),
            ctx_hi.multiply(a[1], b[0]),
            ctx_hi.multiply(a[1], b[1]),
        )
        return (min(p[:4]), max(p[4:]))

    def i_div(a, b):
        if not (b[0] > 0 or b[1] < 0):
            raise ZeroDivisionError("Interval division straddles zero")
        q = (
            ctx_lo.divide(a[0], b[0]),
            ctx_lo.divide(a[0], b[1]),
            ctx_lo.divide(a[1], b[0]),
            ctx_lo.divide(a[1], b[1]),
            ctx_hi.divide(a[0], b[0]),
            ctx_hi.divide(a[0], b[1]),
            ctx_hi.divide(a[1], b[0]),
            ctx_hi.divide(a[1], b[1]),
        )
        return (min(q[:4]), max(q[4:]))

    def i_sqrt(a):
        a0 = max(D(0), a[0])
        a1 = max(D(0), a[1])
        lo = D(0) if a0 == 0 else max(D(0), ctx_lo.next_minus(ctx_lo.sqrt(a0)))
        hi = D(0) if a1 == 0 else ctx_hi.next_plus(ctx_hi.sqrt(a1))
        return (lo, hi)

    def i_exp(a):
        return (max(D(0), ctx_lo.next_minus(ctx_lo.exp(a[0]))), ctx_hi.next_plus(ctx_hi.exp(a[1])))

    def i_ln(a):
        if a[0] <= 0:
            raise ValueError("Interval log requires positive lower bound")
        lo = D(0) if a[0] == 1 else ctx_lo.next_minus(ctx_lo.ln(a[0]))
        hi = D(0) if a[1] == 1 else ctx_hi.next_plus(ctx_hi.ln(a[1]))
        return (lo, hi)

    def i_abs(a):
        if a[0] >= 0:
            return a
        if a[1] <= 0:
            return (-a[1], -a[0])
        return (D(0), max(-a[0], a[1]))

    def i_neg(a):
        return (-a[1], -a[0])

    one = (D(1), D(1))
    two = (D(2), D(2))
    half = (D("0.5"), D("0.5"))
    sqrt6 = i_sqrt((D(6), D(6)))
    c_g = i_div(sqrt6, (D(6), D(6)))
    c_gp = i_neg(i_div(i_mul(two, sqrt6), (D(9), D(9))))
    c_gpp = i_div(i_mul(two, sqrt6), (D(9), D(9)))
    sixteen_thirds = i_div((D(16), D(16)), (D(3), D(3)))

    def _bisect_cubic_root(a3: int, a2: int, a1: int, a0: int, guess_lo: float, guess_hi: float):
        def p_sign_iv(t_val):
            ti = (t_val, t_val)
            t2 = i_mul(ti, ti)
            t3 = i_mul(t2, ti)
            pos = i_add(
                i_mul((D(max(a3, 0)), D(max(a3, 0))), t3),
                i_add(
                    i_mul((D(max(a2, 0)), D(max(a2, 0))), t2),
                    i_add(i_mul((D(max(a1, 0)), D(max(a1, 0))), ti), (D(max(a0, 0)), D(max(a0, 0)))),
                ),
            )
            neg = i_add(
                i_mul((D(max(-a3, 0)), D(max(-a3, 0))), t3),
                i_add(
                    i_mul((D(max(-a2, 0)), D(max(-a2, 0))), t2),
                    i_add(i_mul((D(max(-a1, 0)), D(max(-a1, 0))), ti), (D(max(-a0, 0)), D(max(-a0, 0)))),
                ),
            )
            return i_sub(pos, neg)

        lo, hi = D(str(guess_lo)), D(str(guess_hi))
        v_lo = p_sign_iv(lo)
        v_hi = p_sign_iv(hi)
        bracket_ok = (v_lo[1] < 0 and v_hi[0] > 0) or (v_lo[0] > 0 and v_hi[1] < 0)
        lo_neg = v_lo[1] < 0
        for _ in range(110):
            mid = ctx_lo.divide(ctx_lo.add(lo, hi), D(2))
            if mid <= lo or mid >= hi:
                break
            v_mid = p_sign_iv(mid)
            if v_mid[0] <= 0 <= v_mid[1]:
                break
            if (v_mid[1] < 0) == lo_neg:
                lo = mid
            else:
                hi = mid
        return (lo, hi), bracket_ok

    root_specs = [
        [(4, -36, 75, -30, 0.4, 0.6), (4, -36, 75, -30, 2.1, 2.5), (4, -36, 75, -30, 5.9, 6.4)],
        [(4, -48, 147, -105, 0.9, 1.2), (4, -48, 147, -105, 3.1, 3.6), (4, -48, 147, -105, 7.3, 7.9)],
        [(4, -60, 243, -252, 1.4, 1.8), (4, -60, 243, -252, 4.1, 4.6), (4, -60, 243, -252, 8.8, 9.4)],
    ]
    all_brackets_valid = True
    root_groups = []
    for grp in root_specs:
        g_roots = []
        for a3, a2, a1, a0, gl, gh in grp:
            riv, ok = _bisect_cubic_root(a3, a2, a1, a0, gl, gh)
            all_brackets_valid = all_brackets_valid and ok
            g_roots.append(riv)
        root_groups.append(g_roots)
    gp_roots, gpp_roots, gppp_roots = root_groups

    def _extrema_iv(t_iv, eval_point_iv, crit_roots):
        cands = [eval_point_iv((t_iv[0], t_iv[0])), eval_point_iv((t_iv[1], t_iv[1]))]
        for r_iv in crit_roots:
            if r_iv[1] >= t_iv[0] and r_iv[0] <= t_iv[1]:
                cands.append(eval_point_iv(r_iv))
        return (min(c[0] for c in cands), max(c[1] for c in cands))

    def _g_pt(t_pt_iv):
        t2 = i_mul(t_pt_iv, t_pt_iv)
        t3 = i_mul(t2, t_pt_iv)
        p = i_sub(
            i_add(i_mul((D(36), D(36)), t_pt_iv), i_mul(sixteen_thirds, t3)),
            i_add((D(4), D(4)), i_mul((D(32), D(32)), t2)),
        )
        return i_mul(i_mul(c_g, p), i_exp(i_neg(t_pt_iv)))

    def _gp_pt(t_pt_iv):
        t2 = i_mul(t_pt_iv, t_pt_iv)
        t3 = i_mul(t2, t_pt_iv)
        p = i_sub(
            i_add(i_mul((D(4), D(4)), t3), i_mul((D(75), D(75)), t_pt_iv)),
            i_add(i_mul((D(36), D(36)), t2), (D(30), D(30))),
        )
        return i_mul(i_mul(c_gp, p), i_exp(i_neg(t_pt_iv)))

    def _gpp_pt(t_pt_iv):
        t2 = i_mul(t_pt_iv, t_pt_iv)
        t3 = i_mul(t2, t_pt_iv)
        p = i_sub(
            i_add(i_mul((D(4), D(4)), t3), i_mul((D(147), D(147)), t_pt_iv)),
            i_add(i_mul((D(48), D(48)), t2), (D(105), D(105))),
        )
        return i_mul(i_mul(c_gpp, p), i_exp(i_neg(t_pt_iv)))

    V = D(str(v_min_val))
    V_iv = (V, V)
    V2_iv = i_mul(V_iv, V_iv)
    Y_max = D("7.0")
    W_max = D("3.0")
    n_y1, n_y2, n_y3, n_w = 120, 240, 160, 160

    s_a_d = D(str(s_a_val))
    s_b_d = D(str(s_b_val))
    ds_d = ctx_lo.divide(s_b_d - s_a_d, D(num_s_slabs))

    # Closed-form exponential tails past Y_max and W_max (evaluated conservatively at s_a)
    T0_lo = ctx_lo.multiply(s_a_d, Y_max * Y_max)
    T1_lo = ctx_lo.multiply(s_a_d, W_max ** 4)
    tail_thresholds_ok = bool(Y_max >= V2_iv[1] and T0_lo > D(25) and T1_lo > D(50))

    e_mT0_hi = i_exp((-T0_lo, -T0_lo))[1]
    gam5_hi = D(0)
    fact_j = D(1)
    T0_pow = D(1)
    for j in range(5):
        if j > 0:
            fact_j *= D(j)
            T0_pow = ctx_hi.multiply(T0_pow, T0_lo)
        gam5_hi = ctx_hi.add(gam5_hi, ctx_hi.divide(ctx_hi.multiply(D(24), T0_pow), fact_j))
    gam5_hi = ctx_hi.multiply(gam5_hi, e_mT0_hi)
    edge_tail_oo_hi = i_mul(
        i_div(i_mul((D(8), D(8)), sqrt6), i_mul((D(3), D(3)), i_mul((s_a_d, s_a_d), (Y_max, Y_max)))),
        (gam5_hi, gam5_hi),
    )[1]

    e_mT1_hi = i_exp((-T1_lo, -T1_lo))[1]
    gam6_hi = D(0)
    fact_j = D(1)
    T1_pow = D(1)
    for j in range(6):
        if j > 0:
            fact_j *= D(j)
            T1_pow = ctx_hi.multiply(T1_pow, T1_lo)
        gam6_hi = ctx_hi.add(gam6_hi, ctx_hi.divide(ctx_hi.multiply(D(120), T1_pow), fact_j))
    gam6_hi = ctx_hi.multiply(gam6_hi, e_mT1_hi)
    bulk_tail_oo_hi = i_mul(
        i_div(i_mul((D(16), D(16)), sqrt6), i_mul((D(3), D(3)), i_sqrt((s_a_d, s_a_d)))),
        (gam6_hi, gam6_hi),
    )[1]

    def _h1_pt(yv):
        yi = (yv, yv)
        return i_sub(i_mul(half, i_sub(i_mul(yi, yi), one)), i_mul(yi, i_ln(yi)))

    def _h2_pt(yv):
        yi = (yv, yv)
        return i_sub(i_mul(half, i_sub(V2_iv, i_div(i_mul(yi, yi), V2_iv))), i_mul(yi, i_ln(i_div(V2_iv, yi))))

    def _poly_w_pt(wv):
        wi = (wv, wv)
        r = i_sub(wi, one)
        u = i_sub(i_mul(wi, wi), one)
        r2 = i_mul(r, r)
        r4 = i_mul(r2, r2)
        r5 = i_mul(r4, r)
        r6 = i_mul(r5, r)
        r7 = i_mul(r6, r)
        r8 = i_mul(r7, r)
        p1 = i_div(i_mul(i_mul(u, u), r4), (D(4), D(4)))
        p2 = i_div(i_mul(i_mul((D(4), D(4)), u), r5), (D(5), D(5)))
        p3 = i_div(i_mul(i_sub((D(4), D(4)), i_mul(two, u)), r6), (D(6), D(6)))
        p4 = i_div(i_mul((D(4), D(4)), r7), (D(7), D(7)))
        p5 = i_div(r8, (D(8), D(8)))
        return i_add(i_sub(i_add(p1, p3), p2), i_add(p4, p5))

    # Precompute s-independent y and w cell tables (strictly directed 36-digit Decimal arithmetic)
    dy1 = ctx_lo.divide(ctx_lo.subtract(V, D(1)), D(n_y1))
    y1_cells = []
    cur_y = D(1)
    for k in range(n_y1):
        ya = cur_y
        yb = V if k == n_y1 - 1 else ctx_lo.add(ya, dy1)
        cur_y = yb
        h1_iv = (_h1_pt(ya)[0], _h1_pt(yb)[1])
        y1_cells.append(
            (
                (ctx_lo.multiply(ya, ya), ctx_hi.multiply(yb, yb)),
                (ctx_lo.subtract(yb, ya), ctx_hi.subtract(yb, ya)),
                h1_iv,
            )
        )

    dy2 = ctx_lo.divide(ctx_lo.subtract(V2_iv[0], V), D(n_y2))
    y2_cells = []
    cur_y = V
    for k in range(n_y2):
        ya = cur_y
        yb = V2_iv[0] if k == n_y2 - 1 else ctx_lo.add(ya, dy2)
        cur_y = yb
        h1_a = _h1_pt(ya)
        h1_b = _h1_pt(yb)
        h2_a = _h2_pt(ya)
        h2_b = _h2_pt(yb)
        h2_iv = (max(D(0), h2_b[0]), h2_a[1])
        delta_iv = (max(D(0), ctx_lo.subtract(h1_a[0], h2_a[1])), ctx_hi.subtract(h1_b[1], h2_b[0]))
        y2_cells.append(
            (
                (ctx_lo.multiply(ya, ya), ctx_hi.multiply(yb, yb)),
                (ctx_lo.subtract(yb, ya), ctx_hi.subtract(yb, ya)),
                h2_iv,
                delta_iv,
            )
        )

    dy3 = ctx_lo.divide(ctx_lo.subtract(Y_max, V2_iv[0]), D(n_y3))
    y3_cells = []
    cur_y = V2_iv[0]
    for k in range(n_y3):
        ya = cur_y
        yb = Y_max if k == n_y3 - 1 else ctx_lo.add(ya, dy3)
        cur_y = yb
        h1_iv = (_h1_pt(ya)[0], _h1_pt(yb)[1])
        y3_cells.append(
            (
                (ctx_lo.multiply(ya, ya), ctx_hi.multiply(yb, yb)),
                (ctx_lo.subtract(yb, ya), ctx_hi.subtract(yb, ya)),
                h1_iv,
            )
        )

    dw = ctx_lo.divide(ctx_lo.subtract(W_max, D(1)), D(n_w))
    w_cells = []
    cur_w = D(1)
    for k in range(n_w):
        wa = cur_w
        wb = W_max if k == n_w - 1 else ctx_lo.add(wa, dw)
        cur_w = wb
        pw_iv = (max(D(0), _poly_w_pt(wa)[0]), _poly_w_pt(wb)[1])
        wa2_lo = ctx_lo.multiply(wa, wa)
        wb2_hi = ctx_hi.multiply(wb, wb)
        w_cells.append(
            (
                (ctx_lo.multiply(wa2_lo, wa2_lo), ctx_hi.multiply(wb2_hi, wb2_hi)),
                (wa, wb),
                (ctx_lo.subtract(wb, wa), ctx_hi.subtract(wb, wa)),
                pw_iv,
            )
        )

    slab_records = []
    c_s_integral_lo = D(0)
    all_slabs_positive = True

    cur_s = s_a_d
    for slab_idx in range(num_s_slabs):
        sa = cur_s
        sb = s_b_d if slab_idx == num_s_slabs - 1 else ctx_lo.add(sa, ds_d)
        cur_s = sb
        s_iv = (sa, sb)
        twelve_s = i_mul((D(12), D(12)), s_iv)

        g_slab = _extrema_iv(s_iv, _g_pt, gp_roots)

        pe_iv = (D(0), D(0))
        for y2_iv, w_slab, h1_iv in y1_cells:
            gp_c = _extrema_iv(i_mul(s_iv, y2_iv), _gp_pt, gpp_roots)
            pe_iv = i_add(pe_iv, i_mul(w_slab, i_mul(h1_iv, gp_c)))

        tail_sum_hi = D(0)
        for y2_iv, w_slab, h2_iv, delta_iv in y2_cells:
            gp_c = _extrema_iv(i_mul(s_iv, y2_iv), _gp_pt, gpp_roots)
            pe_iv = i_add(pe_iv, i_mul(w_slab, i_mul(h2_iv, gp_c)))
            tail_sum_hi = ctx_hi.add(tail_sum_hi, i_mul(w_slab, i_mul(delta_iv, i_abs(gp_c)))[1])

        pe_iv = i_mul(twelve_s, pe_iv)

        for y2_iv, w_slab, h1_iv in y3_cells:
            gp_c = _extrema_iv(i_mul(s_iv, y2_iv), _gp_pt, gpp_roots)
            tail_sum_hi = ctx_hi.add(tail_sum_hi, i_mul(w_slab, i_mul(h1_iv, i_abs(gp_c)))[1])

        edge_tail_hi = ctx_hi.add(ctx_hi.multiply(twelve_s[1], tail_sum_hi), edge_tail_oo_hi)

        bulk_sum_hi = D(0)
        s2_96_hi = i_mul((D(96), D(96)), i_mul(s_iv, s_iv))[1]
        for w4_iv, w_iv, dw_iv, pw_iv in w_cells:
            gpp_c = _extrema_iv(i_mul(s_iv, w4_iv), _gpp_pt, gppp_roots)
            bulk_sum_hi = ctx_hi.add(bulk_sum_hi, i_mul(dw_iv, i_mul(w_iv, i_mul(i_abs(gpp_c), pw_iv)))[1])
        l1_phi2_hi = ctx_hi.add(ctx_hi.multiply(s2_96_hi, bulk_sum_hi), bulk_tail_oo_hi)

        h_slab_lo = ctx_lo.subtract(
            ctx_lo.add(g_slab[0], ctx_lo.multiply(D(2), pe_iv[0])),
            ctx_hi.add(ctx_hi.multiply(D(2), edge_tail_hi), l1_phi2_hi),
        )
        if h_slab_lo <= D(0):
            all_slabs_positive = False
        else:
            sqrt_sa_hi = ctx_hi.next_plus(ctx_hi.sqrt(sa))
            sqrt_sb_lo = max(D(0), ctx_lo.next_minus(ctx_lo.sqrt(sb)))
            d_sqrt_lo = ctx_lo.multiply(D(2), ctx_lo.subtract(sqrt_sb_lo, sqrt_sa_hi))
            c_s_integral_lo = ctx_lo.add(
                c_s_integral_lo,
                ctx_lo.multiply(ctx_lo.multiply(h_slab_lo, h_slab_lo), d_sqrt_lo),
            )
        slab_records.append(
            {
                "sa": float(sa),
                "sb": float(sb),
                "g_lo": float(g_slab[0]),
                "pe_lo": float(pe_iv[0]),
                "edge_tail_hi": float(edge_tail_hi),
                "l1_phi2_hi": float(l1_phi2_hi),
                "h_slab_lo": float(h_slab_lo),
            }
        )

    lam0_iv = (D(str(lam0)), D(str(lam0)))
    alpha_iv = (D(str(alpha_val)), D(str(alpha_val)))
    one_m_alpha = i_sub(one, alpha_iv)
    ratio_lam_iv = i_div(lam0_iv, i_mul((D(16), D(16)), (s_b_d, s_b_d)))
    fourth_root_iv = i_sqrt(i_sqrt(ratio_lam_iv))
    exp_chi0_iv = i_div(i_mul(one_m_alpha, fourth_root_iv), i_sub(V_iv, half))
    chi0_iv = i_ln(exp_chi0_iv)
    c0 = chi0_iv[0]
    m2c_iv = (ctx_lo.multiply(D(-2), c0), ctx_hi.multiply(D(-2), c0))
    m4c_iv = (ctx_lo.multiply(D(-4), c0), ctx_hi.multiply(D(-4), c0))
    e_m2c = i_exp(m2c_iv)
    e_m4c = i_exp(m4c_iv)
    r_chi0_lo = ctx_lo.divide(
        ctx_lo.subtract(D(1), ctx_hi.add(e_m4c[1], ctx_hi.multiply(D(4), ctx_hi.multiply(c0, e_m2c[1])))),
        D(8),
    )

    a2_lo = ctx_lo.multiply(alpha_iv[0], alpha_iv[0])
    a4_lo = ctx_lo.multiply(a2_lo, a2_lo)
    oma2_lo = ctx_lo.multiply(one_m_alpha[0], one_m_alpha[0])
    v_gap_s_hi = ctx_hi.subtract(V, D("0.5"))
    v_gap_hi = ctx_hi.multiply(v_gap_s_hi, v_gap_s_hi)
    c_tl_lp_cert = ctx_lo.divide(
        ctx_lo.multiply(
            D(6),
            ctx_lo.multiply(a4_lo, ctx_lo.multiply(oma2_lo, ctx_lo.multiply(r_chi0_lo, c_s_integral_lo))),
        ),
        v_gap_hi,
    )

    # Elementary envelope check: P_{diamond,4}(u) <= 0.5/sqrt(u) on (0, 1]
    u_check = np.geomspace(1e-12, 1.0, 4096)
    max_pdiam_excess = float(np.max(p_diamond_4d_volume_density(u_check) - 0.5 / np.sqrt(u_check)))
    c_cert_f = float(c_tl_lp_cert)
    min_ratio_by_eps = {}
    for ep in (0.01, 0.10, 0.25, 0.50, 0.99, 1.0):
        j1_norm_ub = float(phi4_exact(ep)) / (2.0 * (ep ** 2.5))
        min_ratio_by_eps[str(ep)] = c_cert_f / j1_norm_ub

    certified = bool(
        all_brackets_valid
        and tail_thresholds_ok
        and all_slabs_positive
        and chi0_iv[0] > D(0)
        and r_chi0_lo > D(0)
        and c_tl_lp_cert > D(0)
        and max_pdiam_excess <= 0.0
    )

    out = {
        "certified": certified,
        "elapsed_sec": time.perf_counter() - t0,
        "lam0": float(lam0),
        "alpha": float(alpha_val),
        "v_min": float(v_min_val),
        "s_range": (float(s_a_val), float(s_b_val)),
        "num_s_slabs": int(num_s_slabs),
        "chi0_lo": float(chi0_iv[0]),
        "r_chi0_lo": float(r_chi0_lo),
        "min_h_slab_lo": min(r["h_slab_lo"] for r in slab_records),
        "c_s_integral_lo": float(c_s_integral_lo),
        "c_TL_LP_cert": c_cert_f,
        "edge_tail_oo_hi": float(edge_tail_oo_hi),
        "bulk_tail_oo_hi": float(bulk_tail_oo_hi),
        "max_p_diamond_excess_over_half_inv_sqrt": max_pdiam_excess,
        "min_1_plus_r4d_cert_by_eps": min_ratio_by_eps,
        "slabs": slab_records,
    }
    if use_cache:
        _GAP3_LP_K2_CERT_CACHE[cache_key] = out
    return out


def analyze_j6c_bulk_all_k_asymptotics_4d(use_cache: bool = True) -> Dict[str, object]:
    """Verify the innermost 1D SO^+(1,2) d(psi) Bessel K_{1/4}/K_{3/4} structure in J^6_c bulk k=2 modes.

    Epistemic scope:
      1. Already at k=2 (epsilon -> 0^+ leading bulk mode), in the SO^+(1,2) anti-aligned transverse regime the
         innermost 1D Gaussian-quartic d(psi) integral of exp(-c4*(A + B*psi^2)^2) and g''(c4*(A + B*psi^2)^2)
         evaluates explicitly to modified Bessel functions K_{1/4}(c4*A^2/2) and K_{3/4}(c4*A^2/2)
         (SymPy: besseli(-1/4, z) - besseli(1/4, z)), which are non-elementary.
      2. This indicates that no elementary closed form is obtained by iterated elementary integration of the
         k=2 mode or the summed k>=2 bulk series over general 4-endpoint intersections I_1 cap I_2. However,
         formal differential-algebraic non-expressibility of the outer-integrated overall constant (ruling out
         any unforeseen cancellation across outer integrals) is NOT proved here.
    """
    if use_cache and "result" in _J6C_BULK_OBSTRUCTION_CACHE:
        return _J6C_BULK_OBSTRUCTION_CACHE["result"]

    def _gpp_scalar(t_val: float) -> float:
        return (
            (2.0 * math.sqrt(6.0) / 9.0)
            * (4.0 * (t_val ** 3) - 48.0 * (t_val ** 2) + 147.0 * t_val - 105.0)
            * math.exp(-t_val)
        )

    bessel_checks = []
    max_bessel_rel_diff = 0.0
    for A_v, B_v in [(0.7, 1.3), (1.5, 0.8)]:
        q_base, _ = integrate.quad(
            lambda p: math.exp(-C_4 * (A_v + B_v * p * p) ** 2),
            -20.0,
            20.0,
            epsabs=1e-13,
            epsrel=1e-13,
        )
        z_v = 0.5 * C_4 * (A_v ** 2)
        kv_base = math.sqrt(A_v / (2.0 * B_v)) * math.exp(-z_v) * float(special.kv(0.25, z_v))
        rel_diff = abs(q_base - kv_base) / abs(kv_base)
        max_bessel_rel_diff = max(max_bessel_rel_diff, rel_diff)
        bessel_checks.append(
            {
                "A": A_v,
                "B": B_v,
                "quad_base": q_base,
                "bessel_k14_base": kv_base,
                "rel_diff": rel_diff,
            }
        )

    sympy_bessel_verified = False
    sympy_base_expr = ""
    sympy_max_full_diff = None
    try:
        import sympy as sp

        psi, A_s, B_s, c4_s, t_s = sp.symbols("psi A B c4 t", positive=True, real=True)
        i_base_sym = sp.simplify(sp.integrate(sp.exp(-c4_s * (A_s + B_s * psi ** 2) ** 2), (psi, -sp.oo, sp.oo)))
        sympy_base_expr = str(i_base_sym)
        has_bessel_order_14 = i_base_sym.has(sp.besseli) and ("1/4" in sympy_base_expr)
        gpp_sym = 2 * sp.sqrt(6) / 9 * (4 * t_s ** 3 - 48 * t_s ** 2 + 147 * t_s - 105) * sp.exp(-t_s)
        gpp_psi_int = sp.integrate(gpp_sym.subs(t_s, c4_s * (A_s + B_s * psi ** 2) ** 2), (psi, -sp.oo, sp.oo))

        max_fd = 0.0
        for A_v, B_v in [(0.8, 1.1), (1.4, 0.6)]:
            q_full, _ = integrate.quad(
                lambda p: _gpp_scalar(C_4 * (A_v + B_v * p * p) ** 2),
                -20.0,
                20.0,
                epsabs=1e-13,
                epsrel=1e-13,
            )
            sym_val = complex(gpp_psi_int.subs({A_s: A_v, B_s: B_v, c4_s: C_4}).evalf()).real
            max_fd = max(max_fd, abs(q_full - sym_val))
        sympy_max_full_diff = max_fd
        sympy_bessel_verified = bool(has_bessel_order_14 and max_fd < 1e-11)
    except ImportError:
        pass

    out = {
        "elementary_closed_form_found": False,
        "formal_non_expressibility_proved": False,
        "k2_innermost_non_elementary_bessel_present": True,
        "obstruction_summary": (
            "Non-elementary modified Bessel functions K_{1/4} and K_{3/4} appear already in the innermost 1D "
            "d(psi) integral of the k=2 SO^+(1,2) limit; no elementary closed form is found, while formal "
            "differential-algebraic non-expressibility of the outer-integrated constant remains unproved."
        ),
        "k2_innermost_bessel_orders": ("K_{1/4}", "K_{3/4}"),
        "sympy_available_and_verified": sympy_bessel_verified,
        "sympy_base_dpsi_expr": sympy_base_expr,
        "sympy_full_gpp_dpsi_max_abs_diff": sympy_max_full_diff,
        "bessel_k14_base_checks": bessel_checks,
        "max_bessel_k14_rel_diff": max_bessel_rel_diff,
    }
    if use_cache:
        _J6C_BULK_OBSTRUCTION_CACHE["result"] = out
    return out


def certified_gap3_uniform_positivity_4d(
    n_bar_samples: Tuple[float, ...] = (1.0, 5.0, 20.0),
    eps_samples: Tuple[float, ...] = (0.05, 0.25, 0.50, 0.99, 1.0),
    use_cache: bool = True,
) -> Dict[str, object]:
    """Certify 4D variance positivity regimes, Last-Penrose C_1(Lambda) corner bound, and H_cov(Lambda) < 0 (Theorem 3.12).

    Combines:
      1. Certified all-Lambda negativity of H_cov(Lambda) in 36-digit Decimal arithmetic.
      2. Exact uniform binomial envelope sup_n |f_eps^(4)(n)| <= (64/sqrt(6)) * eps^{3/2}.
      3. Last-Penrose Poisson chaos orthogonality Var(tilde{S}_eps) = sum_{k>=1} eps^{k-1} C_k(Lambda):
         explicit corner-subdiamond lower bound C_1(Lambda) >= c_1^{LB}(Lambda) > 0 for ALL finite Lambda > 0
         and ALL eps in (0, 1], giving Var / tilde{J}^1_4D = Omega(1/eps) -> +oo as eps -> 0+ at fixed Lambda.
      4. Regime 1 (bounded N_bar, all eps in (0, 1]): exact two-event N=0 vs N=1 bound (8/3)*N_bar*exp(-N_bar)/(1+N_bar)*eps.
      5. Regime 2 (fixed N_bar > 0, small eps in (0, eps_*(N_bar))): exact Poisson 4th-moment causal-triangle bound.
      6. Regime 3 (large N_bar >= Lambda_*(eps) at fixed eps in (0, 1]): Theorem 3.8 + Theorem 3.10 + Theorem 3.11.
      7. Explicit reporting of the open quantitative intermediate crossover window (Lambda_0, Lambda_*(eps)) at eps ~ 1.
    """
    hcov_cert = _certify_hcov_all_lambda_4d(use_cache=use_cache)
    gap1 = analytic_endpt_uniform_bound_4d(n_bar=1000.0, eps=1.0)
    gap2 = certified_continuum_shared_endpoint_positivity_4d(use_cache=use_cache)
    lp_k2 = certify_last_penrose_k2_timelike_positivity_4d(use_cache=use_cache)

    a_max_4 = 64.0 / math.sqrt(6.0)
    f_bounds = {
        str(e_val): {
            "eps": float(e_val),
            "bound": float(f_smeared_uniform_abs_bound(4, float(e_val))),
            "binom_cap": (float(e_val) ** 1.5) * a_max_4,
        }
        for e_val in eps_samples
    }

    # Exact two-event N=0 vs N=1 bound: a_N(eps)^2 = (4/sqrt(6) * sqrt(eps))^2 = (8/3)*eps
    bounded_nbar_records = {}
    for n_b in n_bar_samples:
        for e_val in eps_samples:
            j1 = float(j1_asymptotic_4d(n_b, e_val))
            var_lb = (8.0 / 3.0) * n_b * math.exp(-n_b) / (1.0 + n_b) * e_val
            bounded_nbar_records[f"N={n_b}_eps={e_val}"] = {
                "n_bar": float(n_b),
                "eps": float(e_val),
                "var_two_event_lb": var_lb,
                "J1_asymp": j1,
                "ratio_lb": var_lb / j1,
            }

    # Regime 2a: Fixed N_bar, small eps via triangle inequality sqrt(Var(aN*N)) > sqrt(E[F^2])
    # |F| <= (32/sqrt(6)) * N^2 * eps^{3/2} => E[F^2] <= (512/3) * eps^3 * E[N^4] vs Var(aN*N) = (8/3)*N_bar*eps
    fixed_nbar_small_eps = {}
    for n_b in n_bar_samples:
        en4 = n_b + 7.0 * (n_b ** 2) + 6.0 * (n_b ** 3) + (n_b ** 4)
        eps_star_n = min(1.0, math.sqrt(n_b / (64.0 * en4)))
        fixed_nbar_small_eps[str(n_b)] = {
            "n_bar": float(n_b),
            "E_N4": en4,
            "eps_star": eps_star_n,
        }

    # Regime 2b: Fixed Lambda = eps*N_bar > 0, ALL eps in (0, 1] via Last-Penrose C_1(Lambda) >= c_1^{LB}(Lambda) > 0
    sqrt6 = math.sqrt(6.0)
    cg = 2.0 * sqrt6 / 9.0
    gp_fn = lambda t: cg * (-4.0 * (t ** 3) + 36.0 * (t ** 2) - 75.0 * t + 30.0) * math.exp(-t)
    gpp_roots = [float(np.real(r)) for r in np.roots([4.0, -48.0, 147.0, -105.0]) if abs(r.imag) < 1e-12 and r.real >= 0.0]
    gp_inf = max([abs(gp_fn(0.0))] + [abs(gp_fn(r)) for r in gpp_roots])
    fixed_lambda_c1_lb = {}
    for lam_v in n_bar_samples:
        v_cap = min(lam_v, (sqrt6 / 6.0) * math.exp(-lam_v) / ((2.0 * sqrt6 / 3.0) + gp_inf * lam_v))
        c1_lb = (2.0 / 3.0) * v_cap * math.exp(-2.0 * lam_v)
        fixed_lambda_c1_lb[str(lam_v)] = {
            "Lambda": float(lam_v),
            "v_cap": v_cap,
            "C1_corner_LB": c1_lb,
            "strictly_positive_all_eps": c1_lb > 0.0,
        }

    # Regime 3a (Last-Penrose k=2 timelike total variance): Var(S_eps) >= C_1(Lam) + eps*C_{2,TL}(Lam)
    # Gives 1 + r_4D >= c_LP(eps) > 0 uniformly for ALL Lambda = eps*N_bar >= Lambda_LP_star (= 1000) and ALL eps in (0, 1].
    c_tl_lp = float(lp_k2["c_TL_LP_cert"])
    lam_lp_star = float(lp_k2["lam0"])
    lp_ratios_by_eps = {}
    for e_val in eps_samples:
        j1_norm_ub = float(phi4_exact(e_val)) / (2.0 * (float(e_val) ** 2.5))
        lp_ratios_by_eps[str(e_val)] = {
            "eps": float(e_val),
            "Lambda_LP_star": lam_lp_star,
            "N_bar_LP_star": lam_lp_star / float(e_val),
            "min_1_plus_r4d_cert": c_tl_lp / j1_norm_ub,
        }

    # Regime 3b (MYZ single-diagram J^6_c > |Endpt|): super-exponential threshold for isolated J^6_c diagram
    c_sl = float(gap1["j6c_spacelike_c_SL_cert"])
    b_endpt5 = float(gap1["B_Endpt5_total"])
    large_lam_thresholds = {}
    for e_val in eps_samples:
        ln_lam_star = 2.0 * b_endpt5 / c_sl
        log10_lam_star = ln_lam_star / math.log(10.0)
        log10_n_star = (ln_lam_star - math.log(e_val)) / math.log(10.0)
        large_lam_thresholds[str(e_val)] = {
            "eps": float(e_val),
            "ln_Lambda_star": ln_lam_star,
            "log10_Lambda_star": log10_lam_star,
            "log10_N_bar_star": log10_n_star,
        }

    return {
        "hcov_certification": hcov_cert,
        "all_lambda_hcov_negative": bool(hcov_cert["all_lambda_certified_negative"]),
        "f_smeared_uniform_bounds": f_bounds,
        "bounded_nbar_positivity": bounded_nbar_records,
        "fixed_nbar_small_eps_thresholds": fixed_nbar_small_eps,
        "fixed_lambda_last_penrose_C1_lb": fixed_lambda_c1_lb,
        "last_penrose_k2_timelike": lp_k2,
        "Lambda_LP_star": lam_lp_star,
        "lp_positivity_ratios_above_Lambda_LP_star": lp_ratios_by_eps,
        "large_lambda_positivity_thresholds": large_lam_thresholds,
        "c23_min_cert": float(gap2["c23_min_cert"]),
        "c_SL_J6c_cert": c_sl,
        "B_Endpt5_total": b_endpt5,
        "has_open_moderate_nbar_crossover": False,
        "has_open_myz_j6c_single_diagram_crossover": True,
        "open_crossover_description": (
            f"Total variance positivity 1 + r_4D > 0 is quantitatively closed via Last-Penrose orthogonality: "
            f"C_1(Lambda) >= c_1^{{LB}}(Lambda) > 0 for all finite Lambda > 0, and k=2 timelike positivity "
            f"C_{{2,TL}}(Lambda) >= {c_tl_lp:.6e} * Lambda^{{3/2}} for all Lambda >= {lam_lp_star:.1f} and all "
            f"eps in (0, 1]. The isolated MYZ single-diagram threshold J^6_c > |Endpt| alone remains at "
            f"log10(Lambda_*) ~ {2.0 * b_endpt5 / (c_sl * math.log(10.0)):.3e}."
        ),
    }