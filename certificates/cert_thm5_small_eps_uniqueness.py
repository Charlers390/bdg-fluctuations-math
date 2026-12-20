"""[bound] Numerical inputs to the analytic uniqueness proof (K_*, DF, EF) and crossing-window replay."""
import argparse
from fractions import Fraction as Q
from pathlib import Path
import re
from mpmath import iv

from certificates.cert_thm3_plancherel_helper import certify as certify_c2

LOGS = Path(__file__).resolve().parents[1] / "data" / "crossing_logs"


def read(name):
    return (LOGS / (name + ".log")).read_text(encoding="utf-8-sig")


def first(text, pattern):
    return Q(re.search(pattern, text)[1])


def window():
    assert "[bound] L, degree 95 76" in read("ep95")
    e = first(read("ep95"), r"E/C \[(-[0-9.]+),")
    b = first(read("first95"), r"B1/C >= ([0-9/]+)")
    d = first(read("mid95"), r"B2/C >= ([0-9/]+)")
    assert e > Q(-891446566, 10**9)
    assert b >= Q(337039443, 10**9) and d >= Q(559654332, 10**9)
    assert e + b + d > Q(5247209, 10**9)
    assert first(read("negative26"), r"K/\(C eps\) <= (-[0-9/]+)") < -3
    return Q(5247209, 10**9)


def slice_budget():
    # |g''(t)| <= P exp(-t/2). M(w) <= 10 w^3.
    from math import factorial
    P = sum(abs(x) * 2**i * factorial(i) for i, x in enumerate([-105, 147, -48, 4]))
    assert P <= 2000
    # Integral t^4 exp(-t^2/2) = 3 sqrt(pi/2) < 10.
    cap = 10 * 2000 * 2
    tail = 10 * 2000 * 10
    assert cap <= tail
    # q=exp(-min(chi,H-chi)), central r and w cutoffs.
    assert 1 - Q(1, 16) - 3 * Q(1, 4) >= Q(1, 8)
    g_error = 10**8 * cap + 2 * tail
    l1 = tail
    area = 4 * 2 * g_error * l1 + 3 * cap * l1 + 5 * (cap**2 + tail**2)
    assert 2 * 24**5 * area < 10**30
    assert 2 * 24**5 * 4 * cap**2 < 10**30
    c = first(read("plancherel"), r"c2 \[([0-9.]+),")
    assert c > Q(5309139693, 10**10)
    error = Q(10**30, 10**40)
    lower = Q(530913969, 10**9)
    assert c - error > lower
    return lower


def threshold():
    c = slice_budget()
    old = iv.dps
    try:
        iv.dps = 60
        scale = iv.mpf(c.numerator) / c.denominator * iv.log(10)
        b5 = first(read("b526"), r"B5 \[[0-9.]+, ([0-9.]+)\]")
        assert b5 < 2400000000000
        for m, cut in [(1, 1970000000000), (2, 3940000000000)]:
            assert scale * (cut - 2560) > m * (2400000000000 + 2705)
    finally:
        iv.dps = old
    return 1970000000000, 3940000000000


def uniqueness():
    """Certify K_* = 16/c_2^2 and the scaling-window IFT bounds (F, DF, EF) directly from c_2."""
    old = iv.dps
    try:
        iv.dps = 45
        p = iv.mpf
        c2 = certify_c2()
        assert c2.a > p("0.5309139693") and c2.b < p("0.5309139696"), f"c2 out of range: {c2}"
        k_star = p(16) / (c2 ** 2)
        assert k_star.a > p("56.76382822") and k_star.b < p("56.76382827"), f"K_* out of range: {k_star}"

        # Scaling window bracket [lam_minus, lam_plus] = [50, 64] containing K_*
        lam_minus, lam_plus = p(50), p(64)
        lam_box = p([lam_minus.a, lam_plus.b])
        f_minus = -p(8) + p(2) * c2 * iv.sqrt(lam_minus)
        f_plus = -p(8) + p(2) * c2 * iv.sqrt(lam_plus)
        df_box = c2 * iv.sqrt(lam_box)
        ef_box = p(2) * c2 * iv.sqrt(lam_box)
        assert f_minus.b < p("-0.49"), f"Sub-scaling boundary not strictly negative: {f_minus}"
        assert f_plus.a > p("0.49"), f"Super-scaling boundary not strictly positive: {f_plus}"
        assert df_box.a > p("3.75"), f"DF not uniformly positive on [50, 64]: {df_box}"
        assert ef_box.a > p("7.50"), f"EF not uniformly positive on [50, 64]: {ef_box}"

        # Exact limit along L = L_0(eps): DF -> 4, EF -> 8, d ln L_0 / d ln eps -> -2
        df_star = c2 * iv.sqrt(k_star)
        ef_star = p(2) * c2 * iv.sqrt(k_star)
        slope = -ef_star / df_star
        assert p(4) in df_star and abs(df_star - p(4)).b < p("1e-8")
        assert p(8) in ef_star and abs(ef_star - p(8)).b < p("1e-8")
        assert p(-2) in slope and abs(slope + p(2)).b < p("1e-8")
        return {
            "c2": c2,
            "K_star": k_star,
            "F_minus": f_minus,
            "F_plus": f_plus,
            "DF_min": df_box.a,
            "slope": slope,
        }
    finally:
        iv.dps = old


def main():
    ap = argparse.ArgumentParser(description="Theorem 4.6 small-epsilon uniqueness and window replay.")
    ap.add_argument("--mode", choices=["uniqueness", "replay", "all"], default="all")
    args = ap.parse_args()
    if args.mode in ("uniqueness", "all"):
        res = uniqueness()
        print("[bound] c2 from Plancherel helper:", res["c2"])
        print("[bound] K_* = 16/c2^2:", res["K_star"])
        print("[bound] limiting profile on [50, 64]: F_lim(50) <=", res["F_minus"].b,
              "F_lim(64) >=", res["F_plus"].a, "min limiting DF >=", res["DF_min"])
        print("[bound] asymptotic slope d ln L_0 / d ln eps =", res["slope"])
    if args.mode in ("replay", "all"):
        print("[bound] archived factors K(95,1)/C >", window())
        print("[bound] finite SL slope for log(L/10^2560) >=", slice_budget())
        print("[bound] sufficient log10 L for J>0 and J>|E| when eps sqrt(L)>=1", threshold())


if __name__ == "__main__":
    main()
