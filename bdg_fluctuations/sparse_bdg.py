"""
Large-N sparse BDG action and MYZ variance decomposition engine:
  1. `sparse_bdg_2d_diamond_top3`:
     100% exact O(N^{3/2}) null-band + running Top-3 minima algorithm for 1+1D
     causal diamonds up to N = 10^6 (zero proper-time cutoff error; finds every single
     causal pair with interior count n(y, x) in {0, 1, 2} and computes exact MYZ
     components S1, S2, S3, S4, S6 in O(N) memory). Uses Numba parallel JIT when available.
  2. `sparse_bdg_4d_proper_time`:
     Lorentz-invariant proper-time cutoff (0 < tau_{yx} <= tau_max(rho), mu <= mu_cut)
     combined with 64-bit word-packed bitsets and time-sorted word-range early stopping at
     n_4 = 4 for 3+1D causal diamonds up to N = 10^5+. Uses Numba parallel JIT when available.
"""

from __future__ import annotations

from typing import Tuple
import numpy as np

from bdg_fluctuations.sprinkling_engine import SprinklingSample, popcount_uint64_array
from bdg_fluctuations.myz import SingleSprinklingMYZ, bdg_1point_weight_aN
from bdg_fluctuations.kernels import f_smeared as smeared_action_weights_f, get_bdg_coefficients

try:
    from numba import njit, prange
    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    _HAS_NUMBA = False


def _popcnt64(x) -> int:
    """Pure-Python 64-bit population count fallback when Numba is unavailable."""
    return (int(x) & 0xFFFFFFFFFFFFFFFF).bit_count()


if _HAS_NUMBA:
    @njit(inline="always")
    def _popcnt64(x: np.uint64) -> int:
        x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
        x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
        x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
        return int((x * np.uint64(0x0101010101010101)) >> np.uint64(56))

    @njit(parallel=True)
    def _sparse_2d_top3_numba(
        v_s: np.ndarray,
        bucket_id: np.ndarray,
        b_offsets: np.ndarray,
        b_items: np.ndarray,
        B: int,
        W: int,
        f0: float,
        f1: float,
        f2: float,
    ):
        N = v_s.shape[0]
        n_chunks = 16
        R = np.zeros(N, dtype=np.float64)
        C_chunks = np.zeros((n_chunks, N), dtype=np.float64)
        cnt_chunks = np.zeros((n_chunks, 3), dtype=np.int64)

        for c_id in prange(n_chunks):
            for i in range(c_id, N - 1, n_chunks):
                vi = v_s[i]
                end_a = i + 1 + W
                if end_a > N:
                    end_a = N
                m1 = 2.0
                m2 = 2.0
                m3 = 2.0
                ri = 0.0
                for j in range(i + 1, end_a):
                    vj = v_s[j]
                    if vj <= vi or vj >= m3:
                        continue
                    if vj < m1:
                        m3 = m2; m2 = m1; m1 = vj
                        cnt_chunks[c_id, 0] += 1
                        ri += f0
                        C_chunks[c_id, j] += f0
                    elif vj < m2:
                        m3 = m2; m2 = vj
                        cnt_chunks[c_id, 1] += 1
                        ri += f1
                        C_chunks[c_id, j] += f1
                    else:
                        m3 = vj
                        cnt_chunks[c_id, 2] += 1
                        ri += f2
                        C_chunks[c_id, j] += f2

                if end_a < N and m3 > vi:
                    b_low = bucket_id[i]
                    b_high = int(m3 * B)
                    if b_high >= B:
                        b_high = B - 1
                    # Collect candidates from buckets [b_low, b_high] with index >= end_a in sorted j order
                    if b_low == b_high:
                        s0 = b_offsets[b_low]
                        s1 = b_offsets[b_low + 1]
                        # Binary search for first element >= end_a
                        lo = s0
                        hi = s1
                        while lo < hi:
                            mid = (lo + hi) >> 1
                            if b_items[mid] < end_a:
                                lo = mid + 1
                            else:
                                hi = mid
                        for p in range(lo, s1):
                            j = b_items[p]
                            vj = v_s[j]
                            if vj <= vi or vj >= m3:
                                continue
                            if vj < m1:
                                m3 = m2; m2 = m1; m1 = vj
                                cnt_chunks[c_id, 0] += 1
                                ri += f0
                                C_chunks[c_id, j] += f0
                            elif vj < m2:
                                m3 = m2; m2 = vj
                                cnt_chunks[c_id, 1] += 1
                                ri += f1
                                C_chunks[c_id, j] += f1
                            else:
                                m3 = vj
                                cnt_chunks[c_id, 2] += 1
                                ri += f2
                                C_chunks[c_id, j] += f2
                    else:
                        # Count and gather candidates across buckets, then sort by j
                        n_b = b_high - b_low + 1
                        starts = np.empty(n_b, dtype=np.int64)
                        total_c = 0
                        for kb in range(n_b):
                            b = b_low + kb
                            lo = b_offsets[b]
                            hi = b_offsets[b + 1]
                            while lo < hi:
                                mid = (lo + hi) >> 1
                                if b_items[mid] < end_a:
                                    lo = mid + 1
                                else:
                                    hi = mid
                            starts[kb] = lo
                            total_c += b_offsets[b + 1] - lo
                        if total_c > 0:
                            cands = np.empty(total_c, dtype=np.int64)
                            pos = 0
                            for kb in range(n_b):
                                b = b_low + kb
                                s1 = b_offsets[b + 1]
                                for p in range(starts[kb], s1):
                                    j = b_items[p]
                                    vj = v_s[j]
                                    if vj > vi and vj < m3:
                                        cands[pos] = j
                                        pos += 1
                            if pos > 0:
                                sub_c = cands[:pos]
                                sub_c.sort()
                                for p in range(pos):
                                    j = sub_c[p]
                                    vj = v_s[j]
                                    if vj >= m3:
                                        continue
                                    if vj < m1:
                                        m3 = m2; m2 = m1; m1 = vj
                                        cnt_chunks[c_id, 0] += 1
                                        ri += f0
                                        C_chunks[c_id, j] += f0
                                    elif vj < m2:
                                        m3 = m2; m2 = vj
                                        cnt_chunks[c_id, 1] += 1
                                        ri += f1
                                        C_chunks[c_id, j] += f1
                                    else:
                                        m3 = vj
                                        cnt_chunks[c_id, 2] += 1
                                        ri += f2
                                        C_chunks[c_id, j] += f2
                R[i] = ri
        return np.sum(cnt_chunks, axis=0), R, np.sum(C_chunks, axis=0)

    @njit(parallel=True)
    def _build_bits_4d_numba(
        t: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        fut_bits: np.ndarray,
        past_bits: np.ndarray,
    ) -> None:
        N = t.shape[0]
        for i in prange(N):
            ti = t[i]; xi = x[i]; yi = y[i]; zi = z[i]
            for j in range(i + 1, N):
                dt = t[j] - ti
                dx = x[j] - xi; dy = y[j] - yi; dz = z[j] - zi
                if dt > 0.0 and dt * dt > dx * dx + dy * dy + dz * dz:
                    fut_bits[i, j >> 6] |= (np.uint64(1) << np.uint64(j & 63))
        for j in prange(N):
            w_j = j >> 6
            mask_j = np.uint64(1) << np.uint64(j & 63)
            for i in range(j):
                if (fut_bits[i, w_j] & mask_j) != np.uint64(0):
                    past_bits[j, i >> 6] |= (np.uint64(1) << np.uint64(i & 63))

    @njit(parallel=True)
    def _count_4d_sparse_numba(
        t: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        fut_bits: np.ndarray,
        past_bits: np.ndarray,
        tau2_max: float,
        f0: float,
        f1: float,
        f2: float,
        f3: float,
    ):
        N = t.shape[0]
        R = np.zeros(N, dtype=np.float64)
        n_chunks = 16
        C_chunks = np.zeros((n_chunks, N), dtype=np.float64)
        cnt_chunks = np.zeros((n_chunks, 4), dtype=np.int64)
        f_arr = np.array([f0, f1, f2, f3], dtype=np.float64)
        for c_id in prange(n_chunks):
            for i in range(c_id, N, n_chunks):
                ti = t[i]; xi = x[i]; yi = y[i]; zi = z[i]
                wi_start = i >> 6
                ri = 0.0
                for j in range(i + 1, N):
                    dt = t[j] - ti
                    if dt <= 0.0:
                        continue
                    dx = x[j] - xi; dy = y[j] - yi; dz = z[j] - zi
                    tau2 = dt * dt - (dx * dx + dy * dy + dz * dz)
                    if tau2 > 0.0 and tau2 <= tau2_max:
                        wj_end = j >> 6
                        n_acc = 0
                        for w in range(wi_start, wj_end + 1):
                            inter = fut_bits[i, w] & past_bits[j, w]
                            if inter != np.uint64(0):
                                n_acc += _popcnt64(inter)
                                if n_acc >= 4:
                                    break
                        if n_acc < 4:
                            cnt_chunks[c_id, n_acc] += 1
                            fw = f_arr[n_acc]
                            ri += fw
                            C_chunks[c_id, j] += fw
                R[i] = ri
        return np.sum(cnt_chunks, axis=0), R, np.sum(C_chunks, axis=0)


def sparse_bdg_2d_diamond_top3(
    sample: SprinklingSample,
) -> Tuple[np.ndarray, SingleSprinklingMYZ]:
    """
    Compute the 100% exact local BDG interval abundances (N_0, N_1, N_2) and
    exact MYZ coincidence-class decomposition (S1, S2, S3, S4, S6) for a 2D causal
    diamond sprinkling of size up to N = 10^6 using the null-coordinate running Top-3
    minima + v-bucketing algorithm in O(N) memory and O(N^{3/2}) time.
    """
    N = sample.N
    a_N = bdg_1point_weight_aN(2, 1.0)
    if N == 0:
        return np.zeros(3, dtype=np.int64), SingleSprinklingMYZ(
            d=2, eps=1.0, N=0, F_val=0.0, S_val=0.0,
            S1=0.0, S2=0.0, S3=0.0, S4=0.0, S6=0.0
        )

    if sample.null_uv is not None:
        u_raw = sample.null_uv[:, 0]
        v_raw = sample.null_uv[:, 1]
    else:
        scale = sample.L / np.sqrt(2.0)
        u_raw = ((sample.coords[:, 0] + sample.coords[:, 1]) / np.sqrt(2.0)) / scale
        v_raw = ((sample.coords[:, 0] - sample.coords[:, 1]) / np.sqrt(2.0)) / scale

    order = np.argsort(u_raw)
    v_s = np.ascontiguousarray(v_raw[order], dtype=np.float64)

    B = max(1, int(2.0 * np.sqrt(N)))
    bucket_id = np.minimum(B - 1, (v_s * B).astype(np.int32))
    W = max(32, int(1.3 * np.sqrt(N)))
    _, (f0, f1, f2) = get_bdg_coefficients(2)

    if _HAS_NUMBA and N >= 64:
        # Build CSR bucket arrays (each bucket's item indices are already sorted in ascending j)
        b_counts = np.bincount(bucket_id, minlength=B)
        b_offsets = np.empty(B + 1, dtype=np.int64)
        b_offsets[0] = 0
        np.cumsum(b_counts, out=b_offsets[1:])
        b_items = np.argsort(bucket_id, kind="stable").astype(np.int64)
        counts, R, C_col = _sparse_2d_top3_numba(
            v_s, bucket_id, b_offsets, b_items, B, W, float(f0), float(f1), float(f2)
        )
        n0, n1, n2 = int(counts[0]), int(counts[1]), int(counts[2])
    else:
        buckets = [np.where(bucket_id == b)[0] for b in range(B)]
        R = np.zeros(N, dtype=np.float64)
        C_col = np.zeros(N, dtype=np.float64)
        n0 = n1 = n2 = 0
        for i in range(N - 1):
            vi = v_s[i]
            end_a = min(N, i + 1 + W)
            vj_a = v_s[i + 1 : end_a]
            rel_idx = np.flatnonzero(vj_a > vi)
            m1 = m2 = m3 = 2.0
            for r in rel_idx:
                vj = vj_a[r]
                if vj >= m3:
                    continue
                j = i + 1 + r
                if vj < m1:
                    m3 = m2; m2 = m1; m1 = vj
                    n0 += 1; R[i] += f0; C_col[j] += f0
                elif vj < m2:
                    m3 = m2; m2 = vj
                    n1 += 1; R[i] += f1; C_col[j] += f1
                else:
                    m3 = vj
                    n2 += 1; R[i] += f2; C_col[j] += f2

            if end_a < N and m3 > vi:
                b_low = bucket_id[i]
                b_high = min(B - 1, int(m3 * B))
                if b_low == b_high:
                    b_arr = buckets[b_low]
                    cand_j = b_arr[np.searchsorted(b_arr, end_a):]
                else:
                    parts = [
                        buckets[b][np.searchsorted(buckets[b], end_a):]
                        for b in range(b_low, b_high + 1)
                    ]
                    cand_j = np.sort(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int64)
                if len(cand_j) > 0:
                    vj_b = v_s[cand_j]
                    valid = (vj_b > vi) & (vj_b < m3)
                    cand_j = cand_j[valid]
                    vj_b = vj_b[valid]
                    for idx_k in range(len(cand_j)):
                        vj = vj_b[idx_k]
                        if vj >= m3:
                            continue
                        j = cand_j[idx_k]
                        if vj < m1:
                            m3 = m2; m2 = m1; m1 = vj
                            n0 += 1; R[i] += f0; C_col[j] += f0
                        elif vj < m2:
                            m3 = m2; m2 = vj
                            n1 += 1; R[i] += f1; C_col[j] += f1
                        else:
                            m3 = vj
                            n2 += 1; R[i] += f2; C_col[j] += f2
        counts = np.array([n0, n1, n2], dtype=np.int64)

    F_val = float(f0 * n0 + f1 * n1 + f2 * n2)
    S_val = float(a_N * N + F_val)
    S1 = float((f0 ** 2) * n0 + (f1 ** 2) * n1 + (f2 ** 2) * n2)
    S2 = float(np.sum(C_col ** 2)) - S1
    S3 = float(np.sum(R ** 2)) - S1
    S4 = float(np.sum(C_col * R))
    S6 = (F_val ** 2) - (S1 + S2 + S3 + 2.0 * S4)

    return counts, SingleSprinklingMYZ(
        d=2, eps=1.0, N=N, F_val=F_val, S_val=S_val,
        S1=S1, S2=S2, S3=S3, S4=S4, S6=S6
    )


def sparse_bdg_4d_proper_time(
    sample: SprinklingSample,
    mu_cut: float = 28.0,
    block_size: int = 2000,
) -> Tuple[np.ndarray, SingleSprinklingMYZ]:
    """
    Compute the local 4D BDG interval abundances (N_0, N_1, N_2, N_3) and MYZ
    decomposition (S1, S2, S3, S4, S6) using Lorentz-invariant proper-time filtering
    (0 < tau_{yx}^2 <= tau_max^2 where rho * c_4 * tau_max^4 = mu_cut) and 64-bit
    bitset intersection with early stopping at n_4 = 4.
    """
    N = sample.N
    a_N = bdg_1point_weight_aN(4, 1.0)
    if N == 0:
        return np.zeros(4, dtype=np.int64), SingleSprinklingMYZ(
            d=4, eps=1.0, N=0, F_val=0.0, S_val=0.0,
            S1=0.0, S2=0.0, S3=0.0, S4=0.0, S6=0.0
        )

    coords = sample.coords
    # Ensure time-sorted coordinates so all interior elements k satisfy i < k < j
    if N > 1 and np.any(coords[1:, 0] < coords[:-1, 0]):
        order = np.argsort(coords[:, 0])
        coords = np.ascontiguousarray(coords[order], dtype=np.float64)

    rho = max(1.0, float(N)) / sample.volume
    c4 = np.pi / 24.0
    tau2_max = float(np.sqrt(mu_cut / (rho * c4)))
    f_weights = smeared_action_weights_f(np.arange(4, dtype=np.int32), d=4, eps=1.0)
    n_words = (N + 63) // 64

    if _HAS_NUMBA and N >= 128:
        t = np.ascontiguousarray(coords[:, 0], dtype=np.float64)
        x = np.ascontiguousarray(coords[:, 1], dtype=np.float64)
        y = np.ascontiguousarray(coords[:, 2], dtype=np.float64)
        z = np.ascontiguousarray(coords[:, 3], dtype=np.float64)
        fut_bits = np.zeros((N, n_words), dtype=np.uint64)
        past_bits = np.zeros((N, n_words), dtype=np.uint64)
        _build_bits_4d_numba(t, x, y, z, fut_bits, past_bits)
        counts, R, C_col = _count_4d_sparse_numba(
            t, x, y, z, fut_bits, past_bits, tau2_max,
            float(f_weights[0]), float(f_weights[1]), float(f_weights[2]), float(f_weights[3]),
        )
    else:
        pad_cols = n_words * 64 - N
        t = coords[:, 0]
        xyz = coords[:, 1:]
        r2 = np.sum(xyz ** 2, axis=1)

        if N <= 2500:
            dx2 = (r2[:, None] + r2[None, :]) - 2.0 * (xyz @ xyz.T)
            dt = t[None, :] - t[:, None]
            tau2 = (dt ** 2) - dx2
            C_bool = np.triu((dt > 0.0) & (tau2 > 0.0), k=1)
            cand_mask = C_bool & (tau2 <= tau2_max)
            cand_i, cand_j = np.nonzero(cand_mask)
            cand_i = cand_i.astype(np.int32)
            cand_j = cand_j.astype(np.int32)

            C_T_bool = np.ascontiguousarray(C_bool.T)
            if pad_cols > 0:
                C_pad = np.pad(C_bool, ((0, 0), (0, pad_cols)), constant_values=False)
                CT_pad = np.pad(C_T_bool, ((0, 0), (0, pad_cols)), constant_values=False)
            else:
                C_pad = C_bool
                CT_pad = C_T_bool
            fut_bits = np.packbits(C_pad, axis=1, bitorder="little").view(np.uint64)
            past_bits = np.packbits(CT_pad, axis=1, bitorder="little").view(np.uint64)
        else:
            fut_bits = np.zeros((N, n_words), dtype=np.uint64)
            past_bits = np.zeros((N, n_words), dtype=np.uint64)
            cand_i_list = []
            cand_j_list = []
            for b_start in range(0, N, block_size):
                b_end = min(N, b_start + block_size)
                dt = t[None, :] - t[b_start:b_end, None]
                dx2 = (r2[b_start:b_end, None] + r2[None, :]) - 2.0 * (xyz[b_start:b_end] @ xyz.T)
                tau2 = (dt ** 2) - dx2
                C_block = (dt > 0.0) & (tau2 > 0.0)
                C_pad = np.pad(C_block, ((0, 0), (0, pad_cols)), constant_values=False) if pad_cols > 0 else C_block
                fut_bits[b_start:b_end] = np.packbits(C_pad, axis=1, bitorder="little").view(np.uint64)
                ci, cj = np.nonzero(C_block & (tau2 <= tau2_max))
                cand_i_list.append((ci + b_start).astype(np.int32))
                cand_j_list.append(cj.astype(np.int32))
            for b_start in range(0, N, block_size):
                b_end = min(N, b_start + block_size)
                dt = t[b_start:b_end, None] - t[None, :]
                dx2 = (r2[b_start:b_end, None] + r2[None, :]) - 2.0 * (xyz[b_start:b_end] @ xyz.T)
                C_col_T = (dt > 0.0) & ((dt ** 2) > dx2)
                C_pad = np.pad(C_col_T, ((0, 0), (0, pad_cols)), constant_values=False) if pad_cols > 0 else C_col_T
                past_bits[b_start:b_end] = np.packbits(C_pad, axis=1, bitorder="little").view(np.uint64)
            cand_i = np.concatenate(cand_i_list) if cand_i_list else np.empty(0, dtype=np.int32)
            cand_j = np.concatenate(cand_j_list) if cand_j_list else np.empty(0, dtype=np.int32)

        counts = np.zeros(4, dtype=np.int64)
        R = np.zeros(N, dtype=np.float64)
        C_col = np.zeros(N, dtype=np.float64)
        chunk_p = 50000
        for p_start in range(0, len(cand_i), chunk_p):
            p_end = min(len(cand_i), p_start + chunk_p)
            ii = cand_i[p_start:p_end]
            jj = cand_j[p_start:p_end]
            n_acc = np.zeros(len(ii), dtype=np.int32)
            for stride_offset in range(4):
                w_slice = slice(stride_offset, n_words, 4)
                inter_sub = fut_bits[ii, w_slice] & past_bits[jj, w_slice]
                n_acc += popcount_uint64_array(inter_sub)
                keep = n_acc < 4
                if not np.any(keep):
                    ii = ii[:0]; jj = jj[:0]; n_acc = n_acc[:0]
                    break
                if not np.all(keep):
                    ii = ii[keep]; jj = jj[keep]; n_acc = n_acc[keep]
            if len(n_acc) > 0:
                for k in range(4):
                    m_k = (n_acc == k)
                    cnt_k = int(np.sum(m_k))
                    if cnt_k > 0:
                        counts[k] += cnt_k
                        wk = f_weights[k]
                        np.add.at(R, ii[m_k], wk)
                        np.add.at(C_col, jj[m_k], wk)

    F_val = float(np.sum(counts * f_weights))
    S_val = float(a_N * N + F_val)
    S1 = float(np.sum(counts * (f_weights ** 2)))
    S2 = float(np.sum(C_col ** 2)) - S1
    S3 = float(np.sum(R ** 2)) - S1
    S4 = float(np.sum(C_col * R))
    S6 = (F_val ** 2) - (S1 + S2 + S3 + 2.0 * S4)

    return counts, SingleSprinklingMYZ(
        d=4, eps=1.0, N=N, F_val=F_val, S_val=S_val,
        S1=S1, S2=S2, S3=S3, S4=S4, S6=S6
    )
