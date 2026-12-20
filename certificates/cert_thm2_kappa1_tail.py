"""[exact] Schur reduction and [bound] directed Rayleigh kernel tables."""
from functools import lru_cache
import numpy as np
from mpmath import iv

UNIT = 1 << 18
GRID = 1024
END = 6 * GRID


def down(x):
    # Conversion to an integer is exact after truncation towards zero.
    return max(0, int((x * UNIT).a))


def up(x):
    return min(UNIT, int((x * UNIT).b) + 1)


@lru_cache(None)
def tables():
    """Enclose A,B,C,E at j/GRID. The last entry covers x >= 6."""
    iv.dps = 45
    tab = np.zeros((4, 2, END+1), dtype=np.int64)
    mass_hi = iv.exp(-iv.mpf(36))
    tab[:,1,END] = up(mass_hi)
    # Lower sums evaluate h(j/t) at the left endpoint of each t cell.
    # Upper sums use the right endpoint and add the whole omitted tail.
    sums = [[iv.mpf(0) for _ in range(4)] for _ in range(2)]
    tail = mass_hi
    for j in range(END-1,0,-1):
        edge = iv.exp(-(iv.mpf(j)/GRID)**2)
        mass = edge - mass_hi
        mass_hi = edge
        for side in (0,1):
            v = sums[side]
            term = mass
            for k in range(4):
                v[k] += term
                term /= j+side
            a,b,c,d = [v[k]*j**k for k in range(4)]
            for row, val in enumerate((a-3*b+3*c-d, a-3*c+2*d, a-d, edge)):
                tab[row,side,j] = up(val+tail) if side else down(val)
    tab[:,:,0] = UNIT
    assert np.all(tab[:,0] <= tab[:,1])
    return tab


def moment(u,v,k):
    """Unnormalised (u-v) V- V+ E[U^k|c] for rational u>v."""
    n = 2*k+3
    def a(x):
        return x*(1-x**(n+1)-(n+1)*x**n*(1-x)-(1-x)**(n+1))
    det = a(u)*a(1-v)-a(v)*a(1-u)
    return 144*det/((n-2)*(n-1)**2*n**2*(n+1)**2*(n+2))


if __name__ == "__main__":
    from fractions import Fraction as F
    assert moment(F(3,4), F(1,4), 0) == F(1,2)*F(3,16)**4
    print("[bound] Directed tables", tables().shape)
