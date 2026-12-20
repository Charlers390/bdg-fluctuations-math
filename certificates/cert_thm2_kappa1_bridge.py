"""[bound] Integer product enclosures for the signed interior functional."""
import numpy as np
from fractions import Fraction
if __package__:
    from .cert_thm2_kappa1_tail import UNIT, GRID, END, tables
else:
    from certificates.cert_thm2_kappa1_tail import UNIT, GRID, END, tables


def slab(lo, hi, n):
    """Bounds on sqrt(L) are lo/GRID and hi/GRID. None means infinity."""
    assert 0 < lo <= 2048*GRID and (hi is None or lo <= hi <= 2048*GRID)
    assert 2 <= n <= 2048 and n%2 == 0
    tab = tables()
    N = n*n
    total = 0
    for start in range(0,n//2,16):
        j,i = np.nonzero((np.arange(n)[None,:] >= np.arange(start,min(n//2,start+16))[:,None]) &
                         (np.arange(n)[None,:] + np.arange(start,min(n//2,start+16))[:,None] < n))
        j = (j+start).astype(np.int64)
        i = i.astype(np.int64)
        d0 = np.maximum(0,i-j-1)*n
        d1 = (i-j+1)*n
        p0,p1 = d0*UNIT,d1*UNIT
        m0,m1 = i*j,(i+1)*(j+1)
        f0,f1 = (n-i-1)*(n-j-1),(n-i)*(n-j)
        x0,x1 = i*(n-j-1),(i+1)*(n-j)
        y0,y1 = j*(n-i-1),(j+1)*(n-i)

        def take(l,r):
            low = np.minimum(END,l*lo//N)
            high = END if hi is None else np.minimum(END,(r*hi+N-1)//N)
            return low,high

        def term(indices,k,a,b):
            nonlocal p0,p1
            l,r = indices
            lower,upper = tab[k,0,r],tab[k,1,l]
            p0 = p0 + a*np.where(a<0,upper,lower)
            p1 = p1 + b*np.where(b<0,lower,upper)

        def pair(l,r,a,b):
            t = take(l*n,r*n)
            term(t,0,d0-b,d1-a)
            term(t,1,a,b)

        term(take(N,N),0,-d1,-d0)
        pair(n-j-1,n-j,-m1,-m0)
        pair(j,j+1,f0,f1)
        pair(i,i+1,-f1,-f0)
        pair(n-i-1,n-i,m0,m1)
        t = take(x0,x1)
        term(t,0,y0-N,y1-N)
        term(t,1,N-d1+y0,N-d0+y1)
        term(t,2,-2*y1,-2*y0)
        t = take(y0,y1)
        term(t,0,N-x1,N-x0)
        term(t,1,-N-d1-x1,-N-d0-x0)
        term(t,2,2*x0,2*x1)
        w0,w1 = 2*UNIT,2*UNIT
        for l,r in [(m0,m1),(f0,f1)]:
            t = take(l,r)
            term(t,0,-d1,-d0)
            w0 = w0-tab[3,1,t[0]]
            w1 = w1-tab[3,0,t[1]]
        # Outward divide by N, then maximize the convex quadratic at endpoints.
        a,b = p0//N,-((-p1)//N)
        low = d0*w0//N
        high = -((-d1*w1)//N)
        def upper(p):
            return p*(p-2*np.where(p<0,high,low))
        q = np.maximum(upper(a),upper(b))
        weight = np.where((i==j)|(i+j==n-1),1,2)
        # At most 16*2048 cells per chunk; bound the sum before reducing.
        assert np.max(np.abs(q)) < 1024*UNIT**2
        total += int(np.sum(q*weight,dtype=np.int64))
    return Fraction(12*total,N*UNIT**2)


def certify():
    """Contiguous cover in sqrt(L), with a direct uniform last slab."""
    edges = [5*GRID]
    while edges[-1] < 300*GRID:
        lo = edges[-1]
        edges.append(min(300*GRID,lo + lo//(16 if lo < 8*GRID else 6)))
    worst = Fraction(-100)
    for lo,hi in zip(edges,edges[1:]+[None]):
        n = 256 if lo < 12*GRID or hi is None else 128
        bound = slab(lo,hi,n)
        if bound >= 0:
            raise ArithmeticError((lo,hi,bound))
        worst = max(worst,bound)
        print(f"[bound] sqrt(L)*{GRID} in [{lo},{hi or 'inf'}], N={n}, L^3 kappa1 <= {bound}", flush=True)
    return worst


if __name__ == "__main__":
    print("[bound] L >= 25; worst upper:",certify())
