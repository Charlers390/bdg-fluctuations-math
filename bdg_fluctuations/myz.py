"""
Single-sprinkling row/column-sum unbiased Moradi-Yazdi-Zilhao (MYZ) 6-term
variance decomposer and non-parametric Bootstrap estimator.

Implements the exact algebraic partition of F_eps^2 on each sprinkling:
  For A_{yx} = f_eps^{(d)}(n(y, x)) 1_{y prec x},
  row sum R_y = sum_{x succ y} A_{yx}, column sum C_x = sum_{y prec x} A_{yx}:
    S_1 = sum_{y prec x} A_{yx}^2                  (same pair: y1=y2, x1=x2)
    S_2 = sum_x C_x^2 - S_1                        (shared future endpoint: y1!=y2, x1=x2)
    S_3 = sum_y R_y^2 - S_1                        (shared past endpoint: y1=y2, x1!=x2)
    S_4 = sum_z C_z R_z                            (2-link causal chain: x1=y2=z or y1=x2=z)
    S_6 = F_eps^2 - (S_1 + S_2 + S_3 + 2 S_4)      (4 distinct endpoints)
So F_eps^2 == S_1 + S_2 + S_3 + 2 S_4 + S_6 identically on every sprinkling,
in O(N_pairs) time per sprinkling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence
import numpy as np

from bdg_fluctuations.kernels import f_smeared as smeared_action_weights_f, get_bdg_coefficients


def bdg_1point_weight_aN(d: int, eps: float = 1.0) -> float:
    a_n1, _ = get_bdg_coefficients(d)
    return float(a_n1 * (float(eps) ** (2.0 / d)))

@dataclass
class SingleSprinklingMYZ:
    """Exact MYZ coincidence-class sums on a single causal set sprinkling."""
    d: int
    eps: float
    N: int
    F_val: float
    S_val: float
    S1: float
    S2: float
    S3: float
    S4: float
    S6: float

    @property
    def sum_all_classes(self) -> float:
        return self.S1 + self.S2 + self.S3 + 2.0 * self.S4 + self.S6


def decompose_single_sprinkling_myz(
    N: int,
    rows: np.ndarray,
    cols: np.ndarray,
    n_vals: np.ndarray,
    d: int,
    eps: float = 1.0,
) -> SingleSprinklingMYZ:
    """
    Compute the exact 6-class MYZ partition (S1, S2, S3, S4, S6) and (F_val, S_val)
    on a single sprinkling in O(N_pairs) time using row and column sums.
    """
    a_N = bdg_1point_weight_aN(d, eps)
    if N == 0 or len(n_vals) == 0:
        s_val = a_N * float(N)
        return SingleSprinklingMYZ(
            d=d, eps=float(eps), N=int(N),
            F_val=0.0, S_val=s_val,
            S1=0.0, S2=0.0, S3=0.0, S4=0.0, S6=0.0
        )

    weights_A = smeared_action_weights_f(n_vals, d=d, eps=eps)
    F_val = float(np.sum(weights_A))
    S_val = a_N * float(N) + F_val

    S1 = float(np.sum(weights_A ** 2))
    # Row sum R_y = sum_{x succ y} A_{yx}, Column sum C_x = sum_{y prec x} A_{yx}
    R = np.bincount(rows, weights=weights_A, minlength=N)
    C_col = np.bincount(cols, weights=weights_A, minlength=N)

    # Note: in Moradi-Yazdi-Zilhao (2025) convention:
    # J^2 has y1 != y2, x1 = x2 (shared future endpoint x -> column sum C_x)
    # J^3 has y1 = y2, x1 != x2 (shared past endpoint y -> row sum R_y)
    S2 = float(np.sum(C_col ** 2)) - S1
    S3 = float(np.sum(R ** 2)) - S1
    S4 = float(np.sum(C_col * R))
    S6 = (F_val ** 2) - (S1 + S2 + S3 + 2.0 * S4)

    return SingleSprinklingMYZ(
        d=d, eps=float(eps), N=int(N),
        F_val=F_val, S_val=S_val,
        S1=S1, S2=S2, S3=S3, S4=S4, S6=S6
    )


def decompose_single_sprinkling_multi_eps(
    N: int,
    rows: np.ndarray,
    cols: np.ndarray,
    n_vals: np.ndarray,
    d: int,
    eps_list: Sequence[float],
) -> Dict[float, SingleSprinklingMYZ]:
    max_n = int(np.max(n_vals)) if len(n_vals) > 0 else 0
    out: Dict[float, SingleSprinklingMYZ] = {}
    for eps in eps_list:
        eps_f = float(eps)
        a_N = bdg_1point_weight_aN(d, eps_f)
        if N == 0 or len(n_vals) == 0:
            out[eps_f] = SingleSprinklingMYZ(
                d=d, eps=eps_f, N=int(N),
                F_val=0.0, S_val=a_N * float(N),
                S1=0.0, S2=0.0, S3=0.0, S4=0.0, S6=0.0
            )
            continue
        n_cut = 3 if eps_f >= 1.0 else min(max_n, int(55.0 / eps_f) + 4)
        f_table = smeared_action_weights_f(np.arange(n_cut + 1, dtype=np.int32), d=d, eps=eps_f)
        if n_cut < max_n:
            act = n_vals <= n_cut
            r_act = rows[act]
            c_act = cols[act]
            w_act = f_table[n_vals[act]]
        else:
            r_act = rows
            c_act = cols
            w_act = f_table[n_vals]
        F_val = float(np.sum(w_act))
        S_val = a_N * float(N) + F_val
        S1 = float(np.sum(w_act ** 2))
        R = np.bincount(r_act, weights=w_act, minlength=N)
        C_col = np.bincount(c_act, weights=w_act, minlength=N)
        S2 = float(np.sum(C_col ** 2)) - S1
        S3 = float(np.sum(R ** 2)) - S1
        S4 = float(np.sum(C_col * R))
        S6 = (F_val ** 2) - (S1 + S2 + S3 + 2.0 * S4)
        out[eps_f] = SingleSprinklingMYZ(
            d=d, eps=eps_f, N=int(N),
            F_val=F_val, S_val=S_val,
            S1=S1, S2=S2, S3=S3, S4=S4, S6=S6
        )
    return out


def compute_ensemble_myz_statistics(
    samples: Sequence[SingleSprinklingMYZ],
    n_boot: int = 1000,
    seed: int = 12345,
) -> Dict[str, float]:
    """
    Compute unbiased ensemble estimators for J^1, J^2, J^3, J^4, J^6_c, Var(F), Var(S),
    Cov(N, F), cross-term ratio r(N_bar, eps) = (Var(F) - J^1) / J^1, and 1 + r(N_bar, eps),
    along with non-parametric Bootstrap standard errors and 95% confidence intervals.
    """
    M = len(samples)
    if M < 2:
        raise ValueError("At least M >= 2 sprinklings are required for unbiased variance estimation.")
    d = samples[0].d
    eps = samples[0].eps
    N_arr = np.array([s.N for s in samples], dtype=np.float64)
    F_arr = np.array([s.F_val for s in samples], dtype=np.float64)
    S_arr = np.array([s.S_val for s in samples], dtype=np.float64)
    S1_arr = np.array([s.S1 for s in samples], dtype=np.float64)
    S2_arr = np.array([s.S2 for s in samples], dtype=np.float64)
    S3_arr = np.array([s.S3 for s in samples], dtype=np.float64)
    S4_arr = np.array([s.S4 for s in samples], dtype=np.float64)
    S6_arr = np.array([s.S6 for s in samples], dtype=np.float64)

    J1 = float(np.mean(S1_arr))
    J2 = float(np.mean(S2_arr))
    J3 = float(np.mean(S3_arr))
    J4 = float(np.mean(S4_arr))
    J6_raw = float(np.mean(S6_arr))

    var_F = float(np.var(F_arr, ddof=1))
    var_S = float(np.var(S_arr, ddof=1))
    var_N = float(np.var(N_arr, ddof=1))
    cov_NF = float(np.cov(N_arr, F_arr, ddof=1)[0, 1])

    # Unbiased estimator of <F>^2 is <F>_M^2 - var_F / M
    mean_F_sq_unbiased = float(np.mean(F_arr) ** 2) - var_F / float(M)
    J6_c = J6_raw - mean_F_sq_unbiased
    # Note: algebraically J1 + J2 + J3 + 2*J4 + J6_c == var_F identically!
    r_ratio = (var_F - J1) / J1 if J1 > 0 else 0.0
    one_plus_r = var_F / J1 if J1 > 0 else 1.0
    one_plus_r_S = var_S / J1 if J1 > 0 else 1.0

    # Non-parametric Bootstrap
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, M, size=(n_boot, M))
    F_b = F_arr[boot_idx]
    S_b = S_arr[boot_idx]
    S1_b = S1_arr[boot_idx]
    S2_b = S2_arr[boot_idx]
    S3_b = S3_arr[boot_idx]
    S4_b = S4_arr[boot_idx]
    S6_b = S6_arr[boot_idx]

    J1_b = np.mean(S1_b, axis=1)
    J2_b = np.mean(S2_b, axis=1)
    J3_b = np.mean(S3_b, axis=1)
    J4_b = np.mean(S4_b, axis=1)
    var_F_b = np.var(F_b, axis=1, ddof=1)
    var_S_b = np.var(S_b, axis=1, ddof=1)
    J6_c_b = var_F_b - (J1_b + J2_b + J3_b + 2.0 * J4_b)
    r_b = (var_F_b - J1_b) / np.maximum(J1_b, 1e-300)
    one_plus_r_b = 1.0 + r_b

    return {
        "d": int(d),
        "eps": float(eps),
        "M": int(M),
        "N_mean": float(np.mean(N_arr)),
        "var_N": var_N,
        "F_mean": float(np.mean(F_arr)),
        "F_se": float(np.std(F_arr, ddof=1) / np.sqrt(M)),
        "S_mean": float(np.mean(S_arr)),
        "S_se": float(np.std(S_arr, ddof=1) / np.sqrt(M)),
        "cov_NF": cov_NF,
        "var_F": var_F,
        "var_F_se": float(np.std(var_F_b, ddof=1)),
        "var_S": var_S,
        "var_S_se": float(np.std(var_S_b, ddof=1)),
        "J1": J1,
        "J1_se": float(np.std(J1_b, ddof=1)),
        "J2": J2,
        "J2_se": float(np.std(J2_b, ddof=1)),
        "J3": J3,
        "J3_se": float(np.std(J3_b, ddof=1)),
        "J4": J4,
        "J4_se": float(np.std(J4_b, ddof=1)),
        "J6_c": J6_c,
        "J6_c_se": float(np.std(J6_c_b, ddof=1)),
        "r_ratio": r_ratio,
        "r_ratio_se": float(np.std(r_b, ddof=1)),
        "r_ratio_ci95_low": float(np.percentile(r_b, 2.5)),
        "r_ratio_ci95_high": float(np.percentile(r_b, 97.5)),
        "one_plus_r": one_plus_r,
        "one_plus_r_se": float(np.std(one_plus_r_b, ddof=1)),
        "one_plus_r_ci95_low": float(np.percentile(one_plus_r_b, 2.5)),
        "one_plus_r_ci95_high": float(np.percentile(one_plus_r_b, 97.5)),
        "one_plus_r_S": one_plus_r_S,
        "partition_residual": float(abs(var_F - (J1 + J2 + J3 + 2.0 * J4 + J6_c))),
    }


def fit_power_law_slope_delta(
    n_bar_arr: Sequence[float],
    y_arr: Sequence[float],
    y_se_arr: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    """
    Weighted log-log linear regression to extract the residual power-law exponent delta
    in y(N_bar) ~ A * (N_bar)^delta (or for 1 + r(N_bar, eps) ~ const * N_bar^delta).
    """
    x = np.log(np.asarray(n_bar_arr, dtype=np.float64))
    y_val = np.asarray(y_arr, dtype=np.float64)
    y = np.log(np.maximum(np.abs(y_val), 1e-300))
    if y_se_arr is not None:
        se = np.asarray(y_se_arr, dtype=np.float64)
        sigma_log = np.maximum(se / np.maximum(np.abs(y_val), 1e-12), 1e-6)
        w = 1.0 / (sigma_log ** 2)
    else:
        w = np.ones_like(x)
    W = np.sum(w)
    x_bar = np.sum(w * x) / W
    y_bar = np.sum(w * y) / W
    dx = x - x_bar
    dy = y - y_bar
    Sxx = np.sum(w * (dx ** 2))
    slope = float(np.sum(w * dx * dy) / Sxx)
    intercept = float(y_bar - slope * x_bar)
    if len(x) > 2:
        resid = y - (intercept + slope * x)
        chi2_dof = float(np.sum(w * (resid ** 2)) / (len(x) - 2))
        slope_se = float(np.sqrt(max(1.0, chi2_dof) / Sxx))
    else:
        slope_se = float(1.0 / np.sqrt(max(Sxx, 1e-300)))
    return {
        "delta": slope,
        "delta_se": slope_se,
        "abs_delta": abs(slope),
        "intercept": intercept,
    }
