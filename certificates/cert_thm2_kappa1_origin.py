"""[bound] Cache-independent rational Bernstein certificate on 0 < L <= 25."""
from fractions import Fraction as Q
from functools import lru_cache
from math import comb, factorial


@lru_cache(None)
def beta(i,j):
    return Q(1,(i+j+1)*comb(i+j,i))


def row(n):
    # (coefficient, power of x, power of 1-x)
    return ((1,1,0),(-1,n+1,0),(-n,n+1,1),(-1,1,n+1))


def inner(a,b,reverse=False):
    if reverse:
        b = [(k,q,p) for k,p,q in b]
    return sum(c*k*beta(i+p,j+q) for c,i,j in a for k,p,q in b)


def polynomial(J):
    out = [Q(0)]*(2*J-2)
    for i in range(2,J+1):
        n = 2*i-1
        a = row(n)
        c = Q(6*(-1)**i, factorial(i)*n*(n-1)*(n-2))
        for j in range(1,J+1):
            b = ((1,2*j+1,0),)
            e = ((1,2*j,0),)
            h = inner(a,b)*inner(a,e,True)-inner(a,e)*inner(a,b,True)
            out[i+j-3] += 48*c*h*Q((-1)**j, factorial(j))
            if j < i:
                continue
            m = 2*j-1
            b = row(m)
            g = inner(a,b)**2-inner(a,b,True)**2
            out[i+j-3] += (12 if j==i else 24)*c*g*Q(6*(-1)**j, factorial(j)*m*(m-1)*(m-2))
    return out


def certify_origin(J=120):
    assert J >= 100
    # Uniform errors of psi/L^2 and dw/L, using |D|<=1.
    err = 4*Q(25**J, factorial(J+1))
    # |psi/L^2| <= sum abs coefficients times sup(t^k exp(-t)) <= 100
    # |dw/L| <= 2. Both approximations deviate by at most err < 1.
    assert err < 1
    remainder = 6*(25*201+2*103)*err
    p = polynomial(J)
    deg = len(p)-1
    t = [c*25**k/comb(deg,k) for k,c in enumerate(p)]
    b = [sum(t[k]*comb(i,k) for k in range(i+1)) for i in range(deg+1)]
    if max(b)+remainder >= 0:
        raise ArithmeticError((b.index(max(b)),max(b)))
    return -((-(max(b)+remainder)*10**9).__floor__())*Q(1,10**9)


if __name__ == "__main__":
    print("[bound] 0 < L <= 25, kappa1 <=",certify_origin())

