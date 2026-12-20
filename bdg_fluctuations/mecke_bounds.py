# Analytic bounds for the t-cutoff tail in the 1D Mecke integrator.
# These bound only truncation of the transformed outer integral at t=T. They do
# not bound Gauss-Legendre discretization or nested interval-density quadrature.
from __future__ import annotations
import math
from typing import Dict
from scipy.special import gamma, gammaincc
from bdg_fluctuations.kernels import get_bdg_coefficients

_P_U_SQRT_BOUNDS = {
    "diamond_2d": 4.0 / math.e,
    "diamond_4d": 29.0 + 17.0 / math.e,
    "cone_4d": 18.0 / math.sqrt(8.0),
}

def mecke_outer_cutoff_tail_bounds(geometry: str, n_bar: float, eps: float, t_cut: float = 3.1) -> Dict[str, float]:
    """Bound absolute omitted tails in F_mean and J1 for the 1D Mecke route.

    Uses analytic P(u)<=C/sqrt(u) envelopes. Results bound the exact target
    integral's cutoff tail only, not quadrature discretization or tabulation
    error in P(u).
    """
    if geometry not in _P_U_SQRT_BOUNDS:
        raise ValueError(f"Unsupported geometry for this bound: {geometry}")
    if not (n_bar > 0.0 and 0.0 < eps <= 1.0 and t_cut > 0.0):
        raise ValueError("Require n_bar>0, eps in (0,1], and t_cut>0")
    u_max = 0.125 if geometry == "cone_4d" else 1.0
    if (eps * n_bar * u_max) ** 0.25 <= t_cut:
        return {"F_mean_abs_tail_bound": 0.0, "J1_abs_tail_bound": 0.0}
    d = 2 if geometry == "diamond_2d" else 4
    _, a = get_bdg_coefficients(d, eps=eps)
    C = _P_U_SQRT_BOUNDS[geometry]
    x0 = t_cut ** 4
    lam32 = float(n_bar) ** 1.5
    Fpoly = sum(abs(float(ak)) / math.factorial(k) * float(gamma(k + 0.5) * gammaincc(k + 0.5, x0)) for k, ak in enumerate(a))
    Fbound = C * lam32 * (eps ** (0.5 + 2.0 / d)) * Fpoly
    beta = 2.0 - eps
    Jpoly = 0.0
    for k, ak in enumerate(a):
        for j, aj in enumerate(a):
            for r in range(min(k, j) + 1):
                power = k + j - r
                coeff = (abs(float(ak * aj)) * (eps ** (k + j)) * ((1.0 - eps) ** (k + j - 2 * r)) / (math.factorial(r) * math.factorial(k - r) * math.factorial(j - r)))
                shape = power + 0.5
                Jpoly += coeff * (beta ** (-shape)) * float(gamma(shape) * gammaincc(shape, beta * x0))
    Jbound = C * lam32 * (eps ** (1.5 + 4.0 / d)) * Jpoly
    return {"F_mean_abs_tail_bound": float(Fbound), "J1_abs_tail_bound": float(Jbound)}
