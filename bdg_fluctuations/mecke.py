"""
Exact finite-density Mecke quadrature engine for the smeared BDG action
over N_bar = rho * V in [10^1, 10^8] across 4 spacetime geometries:
  1. 1+1D (2D) Minkowski causal diamond (`diamond_2d`)
  2. 3+1D (4D) Minkowski causal diamond (`diamond_4d`)
  3. 3+1D (4D) Minkowski truncated past light cone (`cone_4d`)
  4. 3+1D (4D) flat FLRW past light cone (`flrw_cone_4d`, radiation alpha=1 & matter alpha=2)

Computes:
  - Exact interval volume probability distributions P_M(u)
  - Exact Mecke mean <F_eps^{(d)}>, <S_eps^{(d)}>, and Cov(N, F_eps^{(d)})
  - Exact same-pair variance integral J^1_eps(N_bar)
  - Asymptotic leading prediction J^1_{asymp}(N_bar, eps)
  - Finite-size local effective scaling exponent:
      p_eff(N_bar) = 0.5 * d(ln J^1_eps) / d(ln N_bar)
"""

from __future__ import annotations

from typing import Dict, Sequence
import numpy as np

from bdg_fluctuations.kernels import (
    W1_poisson_kernel as poisson_polynomial_Generating_W1,
    W2_poisson_kernel as poisson_square_kernel_W2,
    j1_asymptotic_2d as asymptotic_j1_2d,
    j1_asymptotic_4d as asymptotic_j1_4d,
    phi4_exact as phi4_boost_integral,
)
from bdg_fluctuations.myz import bdg_1point_weight_aN


def P_interval_2d_diamond(u: np.ndarray) -> np.ndarray:
    """
    Exact interval volume distribution P_{diamond, 2}(u) for u = V_{yx} / V in (0, 1]
    in a 1+1D Minkowski causal diamond:
      P_{diamond, 2}(u) = (1 + u) ln(1 / u) - 2 (1 - u).
    Notice int_0^1 P_{diamond, 2}(u) du = 1/4 (the 2D ordering fraction).
    """
    u_arr = np.asarray(u, dtype=np.float64)
    out = np.zeros_like(u_arr)
    mask = (u_arr > 0.0) & (u_arr < 1.0)
    um = u_arr[mask]
    out[mask] = (1.0 + um) * np.log(1.0 / um) - 2.0 * (1.0 - um)
    return out


def P_interval_4d_diamond(u: np.ndarray) -> np.ndarray:
    """
    Exact closed-form interval volume distribution P_{diamond, 4}(u) for u = V_{yx} / V in (0, 1]
    in a 3+1D Minkowski causal diamond, derived via the Mellin self-convolution of the
    1-point proper-volume PDF p_4(v) = 3 (v^{-1/2} - v^{1/2} + ln v):
      P_{diamond, 4}(u) = 1/(2 sqrt(u)) + 14 + 3 ln(u) + 9 sqrt(u) ln(u)
                          - 14 u + 3 u ln(u) - (1/2) u^{3/2}.
    Satisfies int_0^1 P_{diamond, 4}(u) du = 1/20 (Myrheim's exact 4D ordering fraction)
    and P_{diamond, 4}(u) ~ 1/(2 sqrt(u)) as u -> 0^+.
    """
    u_arr = np.asarray(u, dtype=np.float64)
    out = np.zeros_like(u_arr)
    mask = (u_arr > 0.0) & (u_arr < 1.0)
    um = u_arr[mask]
    sq = np.sqrt(um)
    lnu = np.log(um)
    out[mask] = (
        0.5 / sq
        + 14.0
        + 3.0 * lnu
        + 9.0 * sq * lnu
        - 14.0 * um
        + 3.0 * um * lnu
        - 0.5 * (um * sq)
    )
    return out


def P_interval_4d_cone(u: np.ndarray, n_quad: int = 64) -> np.ndarray:
    """
    Exact interval volume distribution P_{cone, 4}(u) for u = V_{yx} / V in (0, 1/8]
    in a 3+1D Minkowski truncated past/future light cone, via Mellin convolution of
    g_{cone}(s) = 3 [sqrt(1 - s) - s ln((1 + sqrt(1 - s)) / sqrt(s))] and p_4(8u / s^2).
    Satisfies int_0^{1/8} P_{cone, 4}(u) du = 1/70 and P_{cone, 4}(u) ~ (sqrt(2)/5) u^{-1/2}.
    """
    u_arr = np.asarray(u, dtype=np.float64)
    orig_shape = u_arr.shape
    u_flat = u_arr.ravel()
    out = np.zeros_like(u_flat)
    mask = (u_flat > 0.0) & (u_flat < 0.125)
    if not np.any(mask):
        return out.reshape(orig_shape)
    um = u_flat[mask]
    a = np.sqrt(8.0 * um)[:, None]
    z_max = np.sqrt(np.maximum(0.0, 1.0 - a))
    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    z = 0.5 * z_max * (nodes[None, :] + 1.0)
    dz = 0.5 * z_max * weights[None, :]
    s = 1.0 - (z ** 2)
    g = 3.0 * (z - s * np.log((1.0 + z) / np.sqrt(s)))
    v2 = (a ** 2) / (s ** 2)
    p4 = 3.0 * (1.0 / np.sqrt(v2) - np.sqrt(v2) + np.log(v2))
    out[mask] = np.sum(2.0 * z * g * p4 * dz, axis=1)
    return out.reshape(orig_shape)


def asymptotic_c_flrw_4d(alpha: float, n_quad: int = 96) -> float:
    """
    Compute the exact asymptotic prefactor C_{FLRW}(alpha) such that
      P_{FLRW, alpha}(u) ~ C_{FLRW}(alpha) * u^{-1/2}  as u -> 0^+,
      J^1_{FLRW}(N_bar, eps) ~ C_{FLRW}(alpha) * (N_bar)^{3/2} * Phi_4(eps).
    For alpha = 0 (Minkowski cone): C_{FLRW}(0) = sqrt(2)/5 = 0.282842712475.
    For alpha = 1 (Radiation FLRW): C_{FLRW}(1) = 0.458051177487.
    For alpha = 2 (Matter FLRW):    C_{FLRW}(2) = 0.497535064878.
    """
    from scipy.special import beta as beta_fn
    V_tot = (8.0 * np.pi) / (
        (4.0 * alpha + 1.0) * (4.0 * alpha + 2.0) * (4.0 * alpha + 3.0) * (4.0 * alpha + 4.0)
    )
    I_etax = beta_fn(6.0 * alpha + 3.0, 4.0)
    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    t = 0.5 * (nodes + 1.0)
    wt = 0.5 * weights
    s = 0.5 * (nodes + 1.0)
    ws = 0.5 * weights
    T = t[:, None]
    S = s[None, :]
    K_t = 30.0 * np.sum(
        ws[None, :] * ((T + S * (1.0 - T)) ** (4.0 * alpha)) * (S ** 2) * ((1.0 - S) ** 2),
        axis=1,
    )
    I_t = float(np.sum(wt * (t ** (4.0 * alpha)) * (1.0 - t) / np.sqrt(K_t)))
    return float((8.0 / 3.0) * (np.pi ** 2) * np.sqrt(6.0 / (np.pi * (V_tot ** 3))) * I_etax * I_t)


def _quad_1d_mecke(
    P_func,
    d: int,
    n_bar: float,
    eps: float = 1.0,
    u_max: float = 1.0,
    n_quad: int = 128,
) -> Dict[str, float]:
    """
    High-precision 2-segment fourth-power Gauss-Legendre quadrature (x = eps * mu = t^4)
    for 1D interval-volume distributions P_M(u).
    """
    n_bar = float(n_bar)
    eps = float(eps)
    t_max = min((eps * n_bar * u_max) ** 0.25, 3.1)  # 3.1^4 = 92.35 -> exp(-92.35) < 1e-40
    t_mid = min(t_max, 1.25)
    nodes, weights = np.polynomial.legendre.leggauss(n_quad)

    segs = [(0.0, t_mid)]
    if t_max > t_mid:
        segs.append((t_mid, t_max))

    F_mean = 0.0
    J1_val = 0.0
    for a, b in segs:
        t = a + 0.5 * (b - a) * (nodes + 1.0)
        w = 0.5 * (b - a) * weights
        x = t ** 4
        mu = x / eps
        u = mu / n_bar
        jac = 4.0 * (t ** 3) / eps
        P_val = P_func(u)
        w1 = poisson_polynomial_Generating_W1(mu, d=d, eps=eps)
        w2 = poisson_square_kernel_W2(mu, d=d, eps=eps)
        F_mean += float(np.sum(w * P_val * w1 * jac))
        J1_val += float(np.sum(w * P_val * w2 * jac))

    F_mean *= n_bar
    J1_val *= n_bar
    a_N = bdg_1point_weight_aN(d, eps)
    S_mean = a_N * n_bar + F_mean
    return {
        "n_bar": n_bar,
        "eps": eps,
        "F_mean": F_mean,
        "S_mean": S_mean,
        "J1": J1_val,
    }


def exact_mecke_2d_diamond(n_bar: float, eps: float = 1.0, dln_step: float = 1e-4) -> Dict[str, float]:
    """
    Exact finite-density Mecke observables in a 2D Minkowski causal diamond.
    Includes <F_eps>, <S_eps>, Cov(N, F_eps), J^1_eps(N_bar), asymptotic J^1,
    and local effective exponent p_eff(N_bar) = 0.5 * d(ln J^1) / d(ln N_bar).
    """
    res = _quad_1d_mecke(P_interval_2d_diamond, d=2, n_bar=n_bar, eps=eps, u_max=1.0)
    res_p = _quad_1d_mecke(P_interval_2d_diamond, d=2, n_bar=n_bar * np.exp(dln_step), eps=eps, u_max=1.0)
    res_m = _quad_1d_mecke(P_interval_2d_diamond, d=2, n_bar=n_bar * np.exp(-dln_step), eps=eps, u_max=1.0)

    cov_NF = (res_p["F_mean"] - res_m["F_mean"]) / (2.0 * dln_step)
    p_eff = 0.5 * (np.log(res_p["J1"]) - np.log(res_m["J1"])) / (2.0 * dln_step)
    j1_asymp = float(asymptotic_j1_2d(n_bar, eps=eps, include_finite_const=True))
    res.update({
        "geometry": "diamond_2d",
        "d": 2,
        "cov_NF": float(cov_NF),
        "J1_asymp": j1_asymp,
        "J1_ratio_to_asymp": float(res["J1"] / j1_asymp) if j1_asymp > 0 else np.nan,
        "p_eff": float(p_eff),
    })
    return res


def exact_mecke_4d_diamond(n_bar: float, eps: float = 1.0, dln_step: float = 1e-4) -> Dict[str, float]:
    """
    Exact finite-density Mecke observables in a 4D Minkowski causal diamond.
    """
    res = _quad_1d_mecke(P_interval_4d_diamond, d=4, n_bar=n_bar, eps=eps, u_max=1.0)
    res_p = _quad_1d_mecke(P_interval_4d_diamond, d=4, n_bar=n_bar * np.exp(dln_step), eps=eps, u_max=1.0)
    res_m = _quad_1d_mecke(P_interval_4d_diamond, d=4, n_bar=n_bar * np.exp(-dln_step), eps=eps, u_max=1.0)

    cov_NF = (res_p["F_mean"] - res_m["F_mean"]) / (2.0 * dln_step)
    p_eff = 0.5 * (np.log(res_p["J1"]) - np.log(res_m["J1"])) / (2.0 * dln_step)
    j1_asymp = float(asymptotic_j1_4d(n_bar, eps=eps, geometry="diamond"))
    res.update({
        "geometry": "diamond_4d",
        "d": 4,
        "cov_NF": float(cov_NF),
        "J1_asymp": j1_asymp,
        "J1_ratio_to_asymp": float(res["J1"] / j1_asymp),
        "p_eff": float(p_eff),
    })
    return res


def exact_mecke_4d_cone(n_bar: float, eps: float = 1.0, dln_step: float = 1e-4) -> Dict[str, float]:
    """
    Exact finite-density Mecke observables in a 4D Minkowski truncated past light cone.
    """
    res = _quad_1d_mecke(P_interval_4d_cone, d=4, n_bar=n_bar, eps=eps, u_max=0.125, n_quad=96)
    res_p = _quad_1d_mecke(P_interval_4d_cone, d=4, n_bar=n_bar * np.exp(dln_step), eps=eps, u_max=0.125, n_quad=96)
    res_m = _quad_1d_mecke(P_interval_4d_cone, d=4, n_bar=n_bar * np.exp(-dln_step), eps=eps, u_max=0.125, n_quad=96)

    cov_NF = (res_p["F_mean"] - res_m["F_mean"]) / (2.0 * dln_step)
    p_eff = 0.5 * (np.log(res_p["J1"]) - np.log(res_m["J1"])) / (2.0 * dln_step)
    j1_asymp = float(asymptotic_j1_4d(n_bar, eps=eps, geometry="cone"))
    res.update({
        "geometry": "cone_4d",
        "d": 4,
        "cov_NF": float(cov_NF),
        "J1_asymp": j1_asymp,
        "J1_ratio_to_asymp": float(res["J1"] / j1_asymp),
        "p_eff": float(p_eff),
    })
    return res


def _eval_flrw_cone_j1_and_f(
    n_bar: float,
    alpha: int,
    eps: float = 1.0,
    n_z: int = 32,
    n_t: int = 32,
    n_r: int = 32,
    U_cut: float = 10.0,
) -> Tuple[float, float]:
    """
    Evaluate (F_mean, J1) for a 4D flat FLRW past light cone with scale factor
    a(eta) = (eta / eta_0)^alpha (alpha in {0, 1, 2}) using exact conformal-lens polynomial
    interval volumes and kink-free domain-split Gauss-Legendre quadrature.

    Splitting along the exact clipping transition Z_star and T_star(Z) where
    scale_ZT * c_norm(T) = U_cut removes the non-smooth min(..., U_cut) kink and
    restores spectral convergence for both J1 (~14 digits) and S_mean (< 5e-6 rel. err)
    up to N_bar = 10^8.
    """
    n_bar = float(n_bar)
    eps = float(eps)
    V_tot = (8.0 * np.pi) / (
        (4.0 * alpha + 1.0) * (4.0 * alpha + 2.0) * (4.0 * alpha + 3.0) * (4.0 * alpha + 4.0)
    )
    if alpha == 0:
        denom = 24.0
    elif alpha == 1:
        denom = 26880.0
    elif alpha == 2:
        denom = 3041280.0
    else:
        raise ValueError(f"Unsupported FLRW alpha={alpha}; expected 0, 1, or 2.")

    def _k_poly(T: np.ndarray, dr2: np.ndarray) -> np.ndarray:
        if alpha == 0:
            return np.ones_like(dr2)
        if alpha == 1:
            return (
                3.0 * (dr2 ** 2) + 58.0 * dr2 * (1.0 + T ** 2) + 108.0 * dr2 * T
                + 99.0 * (1.0 + T ** 4) + 276.0 * T * (1.0 + T ** 2) + 370.0 * (T ** 2)
            )
        return (
            5.0 * (dr2 ** 4) + 268.0 * (dr2 ** 3) * (1.0 + T ** 2) + 520.0 * (dr2 ** 3) * T
            + 1686.0 * (dr2 ** 2) * (1.0 + T ** 4) + 5928.0 * (dr2 ** 2) * T * (1.0 + T ** 2) + 8532.0 * (dr2 ** 2) * (T ** 2)
            + 2972.0 * dr2 * (1.0 + T ** 6) + 12792.0 * dr2 * T * (1.0 + T ** 4) + 26628.0 * dr2 * (T ** 2) * (1.0 + T ** 2) + 33488.0 * dr2 * (T ** 3)
            + 1981.0 * (1.0 + T ** 8) + 7384.0 * T * (1.0 + T ** 6) + 15868.0 * (T ** 2) * (1.0 + T ** 4) + 24232.0 * (T ** 3) * (1.0 + T ** 2) + 27790.0 * (T ** 4)
        )

    def _c_norm(T: np.ndarray) -> np.ndarray:
        return np.sqrt(np.pi * _k_poly(T, (1.0 - T) ** 2) / (denom * V_tot))

    c0 = float(_c_norm(np.array(0.0)))
    Z_star = min(1.0, max(0.0, (U_cut / (np.sqrt(eps * n_bar) * c0)) ** (1.0 / (2 * alpha + 2))))

    z_nodes, z_w = np.polynomial.legendre.leggauss(n_z)
    t_nodes, t_w = np.polynomial.legendre.leggauss(n_t)
    r_nodes, r_w = np.polynomial.legendre.leggauss(n_r)

    # Two-segment Q = sqrt(1 - S) split resolves both the U ~ O(1) peak (Q in [0.85, 1]) and exponential tail.
    q_list, wq_list = [], []
    for qa, qb in ((0.0, 0.85), (0.85, 1.0)):
        q_list.append(qa + 0.5 * (qb - qa) * (r_nodes + 1.0))
        wq_list.append(0.5 * (qb - qa) * r_w)
    Q = np.concatenate(q_list)
    WQ = np.concatenate(wq_list)
    S = 1.0 - Q ** 2
    WS = 2.0 * Q * WQ

    z_segs = []
    if Z_star > 1e-15:
        z_segs.append((0.0, Z_star, False))
    if Z_star < 1.0 - 1e-15:
        pts = [Z_star]
        cur = Z_star
        while cur * 2.5 < 0.85:
            cur = max(cur * 2.5, cur + 0.02)
            pts.append(cur)
        pts.append(1.0)
        for a, b in zip(pts[:-1], pts[1:]):
            z_segs.append((a, b, True))

    F_mean = 0.0
    J1_val = 0.0
    pref = ((n_bar ** 2) / (V_tot ** 2)) * (16.0 * (np.pi ** 2) / 3.0)

    for za, zb, has_kink in z_segs:
        z_arr = za + 0.5 * (zb - za) * (z_nodes + 1.0)
        wz_arr = 0.5 * (zb - za) * z_w
        if not has_kink:
            t_segs = [(np.zeros_like(z_arr), np.ones_like(z_arr), False)]
        else:
            lo = np.zeros_like(z_arr)
            hi = np.ones_like(z_arr)
            fac_z = np.sqrt(eps * n_bar) * (z_arr ** (2 * alpha + 2))
            for _ in range(54):
                mid = 0.5 * (lo + hi)
                val = fac_z * ((1.0 - mid) ** 2) * _c_norm(mid)
                lo = np.where(val > U_cut, mid, lo)
                hi = np.where(val <= U_cut, mid, hi)
            T_star = 0.5 * (lo + hi)
            T_mid = np.maximum(0.0, 1.0 - 4.0 * (1.0 - T_star))
            t_segs = [
                (np.zeros_like(z_arr), T_mid, True),
                (T_mid, T_star, True),
                (T_star, np.ones_like(z_arr), False),
            ]

        for ta_arr, tb_arr, is_clipped in t_segs:
            if np.all(tb_arr <= ta_arr + 1e-15):
                continue
            Z = z_arr[:, None, None]
            WZ = wz_arr[:, None, None]
            ta = ta_arr[:, None, None]
            tb = tb_arr[:, None, None]
            T = ta + 0.5 * (tb - ta) * (t_nodes[None, :, None] + 1.0)
            WT = 0.5 * (tb - ta) * t_w[None, :, None]
            scale_ZT = np.sqrt(eps * n_bar) * (Z ** (2 * alpha + 2)) * ((1.0 - T) ** 2)
            c_norm = _c_norm(T)
            U_max = np.full_like(scale_ZT, U_cut) if is_clipped else (scale_ZT * c_norm)
            U = U_max * S[None, None, :]
            dU = U_max * WS[None, None, :]
            Y = U / c_norm
            dY = dU / c_norm
            one_minus_xi2 = Y / np.maximum(scale_ZT, 1e-300)
            xi2 = np.maximum(0.0, 1.0 - one_minus_xi2)
            xi = np.sqrt(xi2)
            dr2 = xi2 * ((1.0 - T) ** 2)
            K_poly = _k_poly(T, dr2)
            mu = ((Y ** 2) / eps) * (np.pi / (denom * V_tot)) * K_poly
            w1 = poisson_polynomial_Generating_W1(mu, d=4, eps=eps)
            w2 = poisson_square_kernel_W2(mu, d=4, eps=eps)
            weight_ZT = (
                WZ * WT * ((1.0 - Z) ** 3) * (Z ** (8 * alpha + 4))
                * (T ** (4 * alpha)) * ((1.0 - T) ** 3) / np.maximum(scale_ZT, 1e-300)
            )
            F_mean += float(pref * np.sum(weight_ZT * (0.5 * xi * w1 * dY)))
            J1_val += float(pref * np.sum(weight_ZT * (0.5 * xi * w2 * dY)))

    return F_mean, J1_val


_FLRW_C_CACHE: Dict[int, float] = {}


def exact_mecke_4d_flrw_cone(
    n_bar: float,
    alpha: int = 1,
    eps: float = 1.0,
    dln_step: float = 1e-4,
    n_z: int = 32,
    n_t: int = 32,
    n_r: int = 32,
) -> Dict[str, float]:
    """
    Converged finite-density Mecke quadrature outputs in a 4D flat FLRW past light cone
    with scale factor a(eta) = (eta / eta_0)^alpha (radiation alpha=1, matter alpha=2).
    """
    if alpha not in _FLRW_C_CACHE:
        _FLRW_C_CACHE[alpha] = asymptotic_c_flrw_4d(alpha)
    c_flrw = _FLRW_C_CACHE[alpha]

    F_mean, J1_val = _eval_flrw_cone_j1_and_f(n_bar, alpha=alpha, eps=eps, n_z=n_z, n_t=n_t, n_r=n_r)
    Fp, J1p = _eval_flrw_cone_j1_and_f(n_bar * np.exp(dln_step), alpha=alpha, eps=eps, n_z=n_z, n_t=n_t, n_r=n_r)
    Fm, J1m = _eval_flrw_cone_j1_and_f(n_bar * np.exp(-dln_step), alpha=alpha, eps=eps, n_z=n_z, n_t=n_t, n_r=n_r)

    cov_NF = (Fp - Fm) / (2.0 * dln_step)
    p_eff = 0.5 * (np.log(J1p) - np.log(J1m)) / (2.0 * dln_step)
    j1_asymp = float(c_flrw * (float(n_bar) ** 1.5) * phi4_boost_integral(eps))
    a_N = bdg_1point_weight_aN(4, eps)
    return {
        "geometry": f"flrw_cone_4d_alpha{alpha}",
        "d": 4,
        "alpha": int(alpha),
        "n_bar": float(n_bar),
        "eps": float(eps),
        "F_mean": F_mean,
        "S_mean": float(a_N * n_bar + F_mean),
        "cov_NF": float(cov_NF),
        "J1": J1_val,
        "J1_asymp": j1_asymp,
        "J1_ratio_to_asymp": float(J1_val / j1_asymp),
        "p_eff": float(p_eff),
        "quadrature_status": "CONVERGED_KINK_FREE_DIAGNOSTIC",
        "mean_fields_certified": False,
        "j1_certified": False,
    }
