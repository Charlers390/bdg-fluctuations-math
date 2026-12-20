"""[bound] Two-sided spacelike limit by Mellin transform and Legendre projection."""
from mpmath import iv
from functools import lru_cache


def gamma_norm(y, g0, count=48):
    # Weierstrass product with an Euler-Maclaurin tail for log(1+y^2/x^2).
    a = iv.mpf(9)/4
    z = a+count
    y2 = y*y
    value = g0
    for j in range(count):
        value /= 1+y2/(a+j)**2
    f = iv.ln(1+y2/z**2)
    tail = 2*y*iv.atan2(y,z)-z*f+f/2
    u = iv.mpc(z,y)
    for k,coef in ((1,-12),(3,720),(5,-30240)):
        tail += 2*(u**(-k)).real*factor(k)/coef-2*z**(-k)*factor(k)/coef
    radius = 4*24/(30240*z**5)
    tail += iv.mpf([-radius.b,radius.b])
    return value*iv.exp(-tail)


def factor(k):
    return {1:1,3:2,5:24}[k]


def harmonic_sum(t, mmax):
    # B-normalized Legendre moments of [x(1-x)]^(1/2+it).
    a = iv.mpc(iv.mpf(1)/2,t)
    r0 = iv.mpc(1,0)
    r1 = -a/(2*a+3)
    value = abs((1-r1)/6)**2
    for m in range(1,mmax+1):
        n = 2*m
        r2 = r1*(2*m+1)*(m-a)/((2*m+2)*(m+a+iv.mpf("1.5")))
        coeff = ((r1-r2)/(2*n+3)+(r1-r0)/(2*n-1))/(2*(2*n+1))
        value += (2*n+1)*abs(coeff)**2
        r0,r1 = r1,r2
    # For n>2*mmax each omitted summand is <= 2 |R_mmax|^2/n^3.
    tail = abs(r0)**2/(2*mmax)**2
    return value+iv.mpf([0,tail.b])


@lru_cache(None)
def certify(step=32, cutoff=48, mmax=24):
    iv.dps = 45
    assert step >= 24 and cutoff>=40 and mmax >= 2
    p = iv.mpf
    norm = iv.gamma(p(9)/4)**2
    result = p(0)
    for j in range(cutoff*step+1):
        t = p(j)/step
        g = gamma_norm(t/2,norm)
        result += (1 if j else p(1)/2)*g*harmonic_sum(t,mmax)/((t*t+p("2.25"))*(t*t+p("12.25")))
    result /= step
    # Half-line trapezoid after even reflection. Both errors are added outward.
    alias = 100/(iv.exp(iv.pi*step/2)-1)
    tail = 200*iv.exp(-iv.pi*cutoff/4)
    err = iv.mpf([-alias.b,(alias+tail).b])
    return 24**5*(result+err)/(4*iv.pi*3456)


if __name__=="__main__":
    print("[bound] c2",certify())

