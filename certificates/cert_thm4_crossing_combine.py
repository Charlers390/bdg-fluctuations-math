"""[bound] Finite-L crossing (L=95 and L=100). Run without arguments or --L 95 to rebuild live."""
import argparse
from fractions import Fraction as Q
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "data" / "crossing_logs"


def factors_from_logs():
    """Arithmetic replay only. Reads archived L=100 factors from data/crossing_logs/."""
    def read(name):
        return (LOGS / (name + ".log")).read_text(encoding="utf-8-sig")
    e = read("endpoint100")
    b = read("bulk100")
    m = read("midpoint")
    if "[bound] L, degree 100 78" not in e or "[bound] L 100 n 18" not in b:
        raise ValueError("Unexpected certificate parameters")
    low = Q(re.search(r"E/C \[(-[0-9.]+),", e)[1])
    a = Q(re.search(r"B1/C >= ([0-9/]+)", b)[1])
    d = Q(re.search(r"B2/C >= ([0-9/]+)", m)[1])
    return low, a, d


def rebuild():
    """Live end-to-end recomputation of K(100,1)/C > 0.011 (no archived logs)."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from certificates.cert_thm4_crossing_endpoint import endpoint
    from certificates.cert_thm4_crossing_bulk import bulk1, floor_bound
    from certificates.cert_thm4_crossing_midpoint import bulk
    from mpmath import iv
    old = iv.dps
    try:
        v = sum(endpoint(100, 78))
        print("[bound] live recomputed E(100)/C", v, flush=True)
        if not v > iv.mpf("-0.78609"):
            raise ArithmeticError(v)
    finally:
        iv.dps = old
    return Q(-78609, 100000), floor_bound(bulk1(100)), floor_bound(bulk(100, 18, 13))


def rebuild95(n=23, n_mid=19, J_bulk=560):
    """Live end-to-end recomputation of K(95,1)/C > 0.005247209 (no archived logs)."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from certificates.cert_thm4_crossing_endpoint import endpoint
    from certificates.cert_thm4_crossing_bulk import bulk1, floor_bound
    from certificates.cert_thm4_crossing_midpoint import bulk
    from mpmath import iv
    old = iv.dps
    try:
        v = sum(endpoint(95, 76))
        print("[bound] live recomputed E(95)/C", v, flush=True)
        if not v > iv.mpf("-0.8914465655"):
            raise ArithmeticError(v)
    finally:
        iv.dps = old
    e = Q(-8914465655, 10**10)
    b1 = floor_bound(bulk1(95))
    b2 = floor_bound(bulk(95, n, n_mid, J_bulk))
    assert b1 >= Q(337039443, 10**9), f"B1(95)/C too small: {b1}"
    assert b2 >= Q(559654332, 10**9), f"B2(95)/C too small: {b2}"
    assert e + b1 + b2 > Q(5247209, 10**9), f"K(95,1)/C too small: {e + b1 + b2}"
    return e, b1, b2


def combine(e, a, b):
    assert e >= Q(-78609, 100000)
    assert a >= Q(296184061, 10**9) and b >= Q(500961295, 10**9)
    assert a + b + e >= Q(11055356, 10**9)
    return Q(11, 1000)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Theorem 4.5 finite-L crossing combination.")
    ap.add_argument("--from-logs", action="store_true",
                    help="Fast arithmetic replay of archived L=95 and L=100 factors from data/crossing_logs/.")
    ap.add_argument("--L", type=int, choices=[95, 100], default=100,
                    help="Live recomputation target L (95 or 100; ignored with --from-logs).")
    args = ap.parse_args()
    if args.from_logs:
        print("[diagnostic] Replay of archived L=100 factors from data/crossing_logs/{endpoint100,bulk100,midpoint}.log "
              "(run reproduce_paper_a.py --mode full for live recomputation)", flush=True)
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from certificates.cert_thm5_small_eps_uniqueness import window
        print("[bound] archived K(95,1)/C >", window())
        vals = factors_from_logs()
        combine(*vals)
        print("[bound] archived K(100,1)/C >=", sum(vals), flush=True)
    elif args.L == 95:
        e, b1, b2 = rebuild95()
        print("[bound] live K(95,1)/C >=", e + b1 + b2, ">", Q(5247209, 10**9), flush=True)
    else:
        vals = rebuild()
        combine(*vals)
        print("[bound] live K(100,1)/C >=",sum(vals),flush=True)
