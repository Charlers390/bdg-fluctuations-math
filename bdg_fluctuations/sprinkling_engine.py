"""
High-performance Poisson causal set sprinkling engine and interval cardinality counters
for 1+1D (2D) and 3+1D (4D) causal diamonds and past light cones (Minkowski & flat FLRW).

Provides:
1. Rejection-free exact Poisson sprinkling in:
   - 2D Minkowski causal diamond (`sprinkle_2d_diamond`)
   - 4D Minkowski causal diamond (`sprinkle_4d_diamond`)
   - 4D Minkowski & flat FLRW past light cone (`sprinkle_4d_cone`)
2. Time-ordered upper-triangular causal matrix construction (`build_causal_matrix`).
3. Explicit 64-bit word-packed bitset representation (`pack_causal_bitsets_uint64`)
   and bitwise AND + lookup-table popcount interval counter (`count_intervals_bitset_uint64`).
4. BLAS SGEMM exact interval counter (`count_intervals_sgemm`), which uses `(C @ C)_{yx}`
   in IEEE-754 float32 (100% exact for all integers up to 2^24 = 16,777,216) and is
   mathematically identical to `count_intervals_bitset_uint64`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np

# Precomputed 16-bit popcount lookup table (65,536 entries) for fast vectorized uint64 popcount
_POPLUT16 = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint8)


@dataclass
class SprinklingSample:
    """Container for a single Poisson causal set sprinkling."""
    d: int
    geometry: str
    n_bar: float
    N: int
    L: float
    volume: float
    coords: np.ndarray  # shape (N, d), sorted by time coordinate coords[:, 0]
    null_uv: Optional[np.ndarray] = None  # shape (N, 2) for 2D diamond normalized u, v in [0, 1]


def popcount_uint64_array(arr_u64: np.ndarray) -> np.ndarray:
    """
    Compute exact popcount summed over the last axis of a uint64 array of shape (..., n_words).
    """
    if arr_u64.size == 0:
        return np.zeros(arr_u64.shape[:-1], dtype=np.int32)
    u16 = np.ascontiguousarray(arr_u64).view(np.uint16)
    new_shape = arr_u64.shape[:-1] + (arr_u64.shape[-1] * 4,)
    u16 = u16.reshape(new_shape)
    return np.sum(_POPLUT16[u16], axis=-1, dtype=np.int32)


def sprinkle_2d_diamond(
    n_bar: float,
    L: float = 1.0,
    rng: Optional[np.random.Generator] = None,
    fixed_n: bool = False,
) -> SprinklingSample:
    """
    Rejection-free exact Poisson sprinkling into a 1+1D Minkowski causal diamond
    of proper height L and spacetime volume V = L^2 / 2.

    Uses null coordinates u = (t + x)/sqrt(2), v = (t - x)/sqrt(2) in [0, L/sqrt(2)].
    """
    if rng is None:
        rng = np.random.default_rng()
    vol = 0.5 * (L ** 2)
    N = int(round(n_bar)) if fixed_n else int(rng.poisson(n_bar))
    if N == 0:
        return SprinklingSample(
            d=2, geometry="diamond_2d", n_bar=float(n_bar), N=0,
            L=float(L), volume=vol, coords=np.zeros((0, 2)), null_uv=np.zeros((0, 2))
        )
    u_norm = rng.random(N)
    v_norm = rng.random(N)
    scale = L / np.sqrt(2.0)
    u = scale * u_norm
    v = scale * v_norm
    t = (u + v) / np.sqrt(2.0)
    x = (u - v) / np.sqrt(2.0)
    order = np.argsort(t)
    coords = np.column_stack([t[order], x[order]])
    null_uv = np.column_stack([u_norm[order], v_norm[order]])
    return SprinklingSample(
        d=2, geometry="diamond_2d", n_bar=float(n_bar), N=N,
        L=float(L), volume=vol, coords=coords, null_uv=null_uv
    )


def sprinkle_4d_diamond(
    n_bar: float,
    L: float = 1.0,
    rng: Optional[np.random.Generator] = None,
    fixed_n: bool = False,
) -> SprinklingSample:
    """
    Rejection-free exact inverse-CDF Poisson sprinkling into a 3+1D Minkowski causal diamond
    of proper height L and volume V = (pi / 24) * L^4.

    In radial null coordinates p = t + r, q = t - r (0 <= q <= p <= L),
    the normalized joint density is f(p, q) = 12 (p - q)^2 / L^4:
      p = L * U_1^(1/4),   q = p * (1 - U_2^(1/3)).
    """
    if rng is None:
        rng = np.random.default_rng()
    vol = (np.pi / 24.0) * (L ** 4)
    N = int(round(n_bar)) if fixed_n else int(rng.poisson(n_bar))
    if N == 0:
        return SprinklingSample(
            d=4, geometry="diamond_4d", n_bar=float(n_bar), N=0,
            L=float(L), volume=vol, coords=np.zeros((0, 4))
        )
    u1 = rng.random(N)
    u2 = rng.random(N)
    p = L * (u1 ** 0.25)
    q = p * (1.0 - (u2 ** (1.0 / 3.0)))
    t = 0.5 * (p + q)
    r = 0.5 * (p - q)
    costh = rng.uniform(-1.0, 1.0, size=N)
    sinth = np.sqrt(np.maximum(0.0, 1.0 - costh ** 2))
    phi = rng.uniform(0.0, 2.0 * np.pi, size=N)
    x = r * sinth * np.cos(phi)
    y = r * sinth * np.sin(phi)
    z = r * costh
    order = np.argsort(t)
    coords = np.column_stack([t[order], x[order], y[order], z[order]])
    return SprinklingSample(
        d=4, geometry="diamond_4d", n_bar=float(n_bar), N=N,
        L=float(L), volume=vol, coords=coords
    )


def sprinkle_4d_cone(
    n_bar: float,
    L: float = 1.0,
    alpha: float = 0.0,
    rng: Optional[np.random.Generator] = None,
    fixed_n: bool = False,
) -> SprinklingSample:
    """
    Rejection-free exact inverse-CDF / Beta Poisson sprinkling into a 3+1D past light cone
    0 <= eta <= L, 0 <= r <= L - eta with conformal scale factor a(eta) = (eta / L)^alpha.
    - alpha = 0: 4D Minkowski truncated past light cone, V = (pi / 3) * L^4.
    - alpha = 1: 4D radiation-dominated flat FLRW past light cone.
    - alpha = 2: 4D matter-dominated flat FLRW past light cone.
    """
    if rng is None:
        rng = np.random.default_rng()
    vol = (8.0 * np.pi * (L ** 4)) / (
        (4.0 * alpha + 1.0) * (4.0 * alpha + 2.0) * (4.0 * alpha + 3.0) * (4.0 * alpha + 4.0)
    )
    geom = "cone_4d" if alpha == 0.0 else f"flrw_cone_4d_alpha{alpha:g}"
    N = int(round(n_bar)) if fixed_n else int(rng.poisson(n_bar))
    if N == 0:
        return SprinklingSample(
            d=4, geometry=geom, n_bar=float(n_bar), N=0,
            L=float(L), volume=vol, coords=np.zeros((0, 4))
        )
    if alpha == 0.0:
        u1 = rng.random(N)
        eta = L * (1.0 - (u1 ** 0.25))
    else:
        eta = L * rng.beta(4.0 * alpha + 1.0, 4.0, size=N)
    u2 = rng.random(N)
    r = (L - eta) * (u2 ** (1.0 / 3.0))
    costh = rng.uniform(-1.0, 1.0, size=N)
    sinth = np.sqrt(np.maximum(0.0, 1.0 - costh ** 2))
    phi = rng.uniform(0.0, 2.0 * np.pi, size=N)
    x = r * sinth * np.cos(phi)
    y = r * sinth * np.sin(phi)
    z = r * costh
    order = np.argsort(eta)
    coords = np.column_stack([eta[order], x[order], y[order], z[order]])
    return SprinklingSample(
        d=4, geometry=geom, n_bar=float(n_bar), N=N,
        L=float(L), volume=vol, coords=coords
    )


def build_causal_matrix(coords: np.ndarray) -> np.ndarray:
    N, d = coords.shape
    if N == 0:
        return np.zeros((0, 0), dtype=bool)
    if d == 2:
        t = coords[:, 0]
        x = coords[:, 1]
        u = t + x
        v = t - x
        C = (u[:, None] < u[None, :]) & (v[:, None] < v[None, :])
        return np.triu(C, k=1)
    else:
        t = coords[:, 0]
        xyz = coords[:, 1:]
        r2 = np.sum(xyz ** 2, axis=1)
        dx2 = (r2[:, None] + r2[None, :]) - 2.0 * (xyz @ xyz.T)
        dt = t[None, :] - t[:, None]
        C = (dt > 0.0) & ((dt ** 2) > dx2)
        return np.triu(C, k=1)


def pack_causal_bitsets_uint64(C: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Pack an (N, N) boolean causal matrix C into 64-bit word arrays:
      - `fut_bits` of shape (N, n_words) uint64: row i encodes J^+(i)
      - `past_bits` of shape (N, n_words) uint64: row j encodes J^-(j) (i.e. column j of C)
    where n_words = (N + 63) // 64.
    """
    N = C.shape[0]
    n_words = (N + 63) // 64
    if N == 0:
        empty = np.zeros((0, 0), dtype=np.uint64)
        return empty, empty
    pad_cols = n_words * 64 - N
    C_bool = np.asarray(C, dtype=bool)
    C_T_bool = np.ascontiguousarray(C_bool.T)
    if pad_cols > 0:
        C_pad = np.pad(C_bool, ((0, 0), (0, pad_cols)), constant_values=False)
        CT_pad = np.pad(C_T_bool, ((0, 0), (0, pad_cols)), constant_values=False)
    else:
        C_pad = C_bool
        CT_pad = C_T_bool
    fut_u8 = np.packbits(C_pad, axis=1, bitorder="little")
    past_u8 = np.packbits(CT_pad, axis=1, bitorder="little")
    return fut_u8.view(np.uint64).copy(), past_u8.view(np.uint64).copy()


def count_intervals_bitset_uint64(C: np.ndarray, chunk_pairs: int = 50000) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute exact interior cardinalities n(i, j) = |I(i, j)| for all causal pairs C_{ij} = 1
    using explicit 64-bit bitwise AND (`fut_bits[i] & past_bits[j]`) and lookup-table popcount.

    Returns
    -------
    rows, cols, n_vals : 1D int32 arrays of length N_pairs
    """
    rows, cols = np.nonzero(C)
    rows = rows.astype(np.int32)
    cols = cols.astype(np.int32)
    n_pairs = len(rows)
    if n_pairs == 0:
        return rows, cols, np.zeros(0, dtype=np.int32)
    fut_bits, past_bits = pack_causal_bitsets_uint64(C)
    n_vals = np.empty(n_pairs, dtype=np.int32)
    for start in range(0, n_pairs, chunk_pairs):
        end = min(n_pairs, start + chunk_pairs)
        inter = fut_bits[rows[start:end]] & past_bits[cols[start:end]]
        n_vals[start:end] = popcount_uint64_array(inter)
    return rows, cols, n_vals


def count_intervals_sgemm(
    C: np.ndarray,
    max_n: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if C.shape[0] == 0:
        empty = np.zeros(0, dtype=np.int32)
        return empty, empty, empty
    C_f32 = np.asarray(C, dtype=np.float32)
    C2 = C_f32 @ C_f32
    if max_n is not None:
        mask = C & (C2 <= float(max_n) + 0.5)
    else:
        mask = C
    rows, cols = np.nonzero(mask)
    rows = rows.astype(np.int32)
    cols = cols.astype(np.int32)
    if len(rows) == 0:
        return rows, cols, np.zeros(0, dtype=np.int32)
    n_vals = np.rint(C2[rows, cols]).astype(np.int32)
    return rows, cols, n_vals


def compute_interval_abundances(
    C: np.ndarray,
    max_k: Optional[int] = None,
    method: str = "sgemm",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute interval abundances N_k = #{(i, j) : i prec j, |I(i, j)| = k}
    along with the sparse causal pair arrays (rows, cols, n_vals).
    """
    if method == "bitset":
        rows, cols, n_vals = count_intervals_bitset_uint64(C)
    elif method == "sgemm":
        rows, cols, n_vals = count_intervals_sgemm(C)
    else:
        raise ValueError(f"Unknown method '{method}'. Expected 'sgemm' or 'bitset'.")
    if len(n_vals) == 0:
        k_len = 4 if max_k is None else (max_k + 1)
        return np.zeros(k_len, dtype=np.int64), rows, cols, n_vals
    counts = np.bincount(n_vals, minlength=(4 if max_k is None else max_k + 1))
    if max_k is not None:
        counts = counts[: max_k + 1]
    return counts.astype(np.int64), rows, cols, n_vals
