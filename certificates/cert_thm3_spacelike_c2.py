"""[bound] Mellin projection of the limiting spacelike second chaos."""
from mpmath import iv
from fractions import Fraction as Q
from math import comb


def certify(n=64):
    iv.dps=45
    p = iv.mpf
    # -27 P(t)=2835-9261t+10080t^2-3640t^3
    coeffs = [2835,-9261,10080,-3640]
    def bernstein(l,r):
        a = [sum(coeffs[i]*comb(i,k)*l**(i-k)*(r-l)**k for i in range(k,4)) for k in range(4)]
        return min(sum(a[j]*Q(comb(i,j),comb(3,j)) for j in range(i+1)) for i in range(4))
    assert all(bernstein(Q(i,16),Q(i+1,16)) > 0 for i in range(16))
    def point(q):
        return p(q.numerator)/q.denominator
    x = p(7)/3
    total = p(0)
    w0 = Q(2)
    while w0 < 1024:
        w1 = w0*Q(26,25)
        lo,hi = point(w0), point(w1)
        t0 = w0*w0/(w0*w0+64)
        t1 = w1*w1/(w1*w1+64)
        factor = (hi-lo)*(hi**2+64)**(-x)*point(bernstein(t0,t1))/27
        assert factor > 0
        mass = p(0)
        for i in range(1,n-1):
            S = (lo-1)*i/(2*n)
            Sh = (hi-1)*(i+1)/(2*n)
            N = (lo-1)*(n-i-1)/n
            Nh = (hi-1)*(n-i)/n
            z = min(p(1),(N/Sh**2).a)
            B = 2*(1-iv.sqrt(1-z))
            a = (B**2-B**3/6)*(p(1)/2-iv.sqrt(Nh)/iv.pi)
            a += (B**2/4-B**4/96)*S
            if a.a > 0:
                mass += S**3*a*(lo-1)/(16*n)
        total += factor*mass
        w0 = w1
    scalar = total*iv.sqrt(6)*iv.gamma(x)/9
    norm2 = iv.gamma(p(1)/6)/(2*p(128)**(p(1)/6))
    return 24**5*scalar**2/(12*norm2)


if __name__ == "__main__":
    print("[bound] c2 >",(certify().a))

