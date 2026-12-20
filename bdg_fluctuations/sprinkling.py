"""
Alias module re-exporting all sprinkling and uint64 bitset interval counters
from `bdg_fluctuations.sprinkling_engine`.
"""

from bdg_fluctuations.sprinkling_engine import (
    SprinklingSample,
    popcount_uint64_array,
    sprinkle_2d_diamond,
    sprinkle_4d_diamond,
    sprinkle_4d_cone,
    build_causal_matrix,
    pack_causal_bitsets_uint64,
    count_intervals_bitset_uint64,
    count_intervals_sgemm,
    compute_interval_abundances,
)

__all__ = [
    "SprinklingSample",
    "popcount_uint64_array",
    "sprinkle_2d_diamond",
    "sprinkle_4d_diamond",
    "sprinkle_4d_cone",
    "build_causal_matrix",
    "pack_causal_bitsets_uint64",
    "count_intervals_bitset_uint64",
    "count_intervals_sgemm",
    "compute_interval_abundances",
]
