"""[bound] Enlarged displacement tests with the invariant midpoint square."""
from functools import lru_cache
from fractions import Fraction as Q
from math import comb, factorial, lcm
if __package__:
    from .cert_thm4_crossing_bulk import choose_test,space,time_like,floor_bound
else:
    from certificates.cert_thm4_crossing_bulk import choose_test,space,time_like,floor_bound


@lru_cache(None)
def centered(a,b,h):
    if a+b & 1:
        return Q(0)
    if (b+h)%2:
        return -Q(3,(a+h+2)*(b+h+2))
    return Q(3,(a+h+3)*(b+h+1))


@lru_cache(None)
def convolution(n,h,k):
    # Schur coefficients of an isotropic sum by multiplication of orbital MGFs.
    arr = [Q(0)]*(n//2+2)
    for m in range(0,n+1,2):
        for j in range(m//2+1):
            i=m-j
            left=centered(i,j,h)/factorial(i+1)/factorial(j)
            for q in range((n-m)//2+1):
                p=n-m-q
                v=left*centered(p,q,k)/factorial(p+1)/factorial(q)
                arr[j+q]+=v
                arr[j+q+min(i-j,p-q)+1]-=v
    for i in range(1,len(arr)):
        arr[i]+=arr[i-1]
    return arr


@lru_cache(None)
def full(a,b,m):
    if not m:
        return space(a,b)+time_like(a,b)
    def g(h,k):
        return convolution(a+b,h,k)[b]*factorial(a+1)*factorial(b)/2**(a+b)
    assert g(0,0)==full(a,b,0)
    if m==1:
        return (g(1,0)-full(a+1,b+1,0))/4
    assert m==2
    return (2*g(2,0)+2*g(1,1)-32*full(a+1,b+1,1)-4*full(a+2,b+2,0))/64


@lru_cache(None)
def tl(a,b,m):
    def beta(j):
        return Q(factorial(j)*factorial(m+2),factorial(j+m+3))
    return centered(0,0,m)*24*(beta(a+2)*beta(b)-beta(a+1)*beta(b+1))/4**m


def bulk(L=100,n=16,n_mid=12,J=560):
    assert 1<=L<=100 and J>=550
    rows = [(2*i-j,j,h) for i in range(n+1) for j in range(i+1) for h in range(2 if i<=n_mid else 1)]
    base = factorial(J)
    poly = [-(105+147*i+48*i*(i-1)+4*i*(i-1)*(i-2))*(-L)**i*(base//factorial(i)) for i in range(J+1)]
    error = 2*Q((105+147*(J+1)+48*(J+1)**2+4*(J+1)**3)*L**(J+1),3*factorial(J+1))
    scale = lcm(*range(1,2*J+2*n+18))**2
    @lru_cache(None)
    def raw(a,m):
        return scale*factorial(m)*factorial(a)//factorial(a+m+1)
    @lru_cache(None)
    def v(a,b,m):
        t = 0
        for i,x in enumerate(poly):
            u,w = a+4+2*i,b+4+2*i
            t += x*(raw(u+2,m)*raw(w,m)-raw(u+1,m)*raw(w+1,m))
        return Q(12*t,3*base*(a-b+1)*scale**2)
    total=0
    for timelike in [False,True]:
        @lru_cache(None)
        def F(a,b,m):
            if timelike:
                return tl(a,b,m)
            return full(a,b,m)-tl(a,b,m)
        def vector(a,b,h):
            if h:
                return F(a,b,1)*v(a+1,b+1,2)-F(a,b,0)*v(a,b,3)/12
            return F(a,b,0)*v(a,b,2)
        @lru_cache(None)
        def prefix(a,b,m):
            if b<0:
                return Q(0)
            return F(a,b,m)+prefix(a+1,b-1,m)
        def pair(a,b,h,c,d,k):
            m=min(a-b,c-d)
            return prefix(a+c-m,b+d+m,h+k)-prefix(a+c+1,b+d-1,h+k)
        G=[[pair(*i,*j) for j in rows] for i in rows]
        b=[vector(*r) for r in rows]
        z=choose_test(G,b)
        target=sum(x*y for x,y in zip(z,b))
        norm=sum(x*sum(y*v for y,v in zip(z,g)) for x,g in zip(z,G))
        delta=error*sum(abs(c)*(i-j+1) for c,(i,j,h) in zip(z,rows))
        assert norm>0 and abs(target)>delta
        part=(abs(target)-delta)**2/norm*L**2*352800
        print("[bound] TL" if timelike else "[bound] SL",floor_bound(part),flush=True)
        total+=part
    return total


if __name__=="__main__":
    import sys
    args = list(map(int,sys.argv[1:]))
    print("[bound] B2/C >=",floor_bound(bulk(*args)))

