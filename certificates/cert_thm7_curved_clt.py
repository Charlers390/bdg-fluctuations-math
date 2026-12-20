"""[bound] Direct chord moments, common-diamond coupling, 48-slab LambdaCDM
variance lower bound (lam_a = 9.5), and curved Region III Poisson CLT.
All quantities passed between functions are outward intervals or integers.
"""
from mpmath import iv
from math import comb
iv.dps = 45
p = iv.mpf
k0 = iv.pi/24


def chord():
    # Lower rest-time moment for the whole FLRW diamond, any boost.
    c = 32*sum((-1)**j*comb(13,j)*p(1)/(4+j)/2**(4+j) for j in range(14))
    c += 32*p(1)/17/2**17
    assert c > p("0.003")
    return c


def background():
    # Upper age and volume by monotone sums, lower volume by reverse sums.
    def speed(a):
        return iv.sqrt(p("0.0000915")+p("0.315")*a+p("0.6849085")*a**4)
    e = p(0)
    vol = lower = low_age = p(0)
    for i in reversed(range(4000)):
        a = p(i)/4000
        speed_right = speed(p(i+1)/4000)
        lower += 4*iv.pi/3*a**4*low_age**3/speed_right/4000
        low_age += 1/(4000*speed_right)
        e += 1/(4000*speed(a))
        vol += 4*iv.pi/3*(p(i+1)/4000)**4*e**3/speed(a)/4000
    # Certify Lemma 5.2 exponent-13 bound: sup_{a in (0,1]} eta(a)*sqrt(F(a))/a < 13/4 = 3.25
    eta_up = p(0)
    # On (0, 1/4000], eta(a) <= a / sqrt(F(0)), so eta(a)*sqrt(F(a))/a <= sqrt(F(1/4000)/F(0)).
    max_ratio = speed(p(1)/4000) / speed(p(0))
    eta_up += p(1) / (4000 * speed(p(0)))
    for i in range(1, 4000):
        a_left = p(i) / 4000
        a_right = p(i + 1) / 4000
        eta_up += p(1) / (4000 * speed(a_left))
        panel_ratio = eta_up * speed(a_right) / a_left
        if panel_ratio.b > max_ratio.b:
            max_ratio = panel_ratio
    assert max_ratio < p("3.25"), f"Lemma 5.2 exponent-13 bound failed: {max_ratio}"
    assert e < p("3.25") and vol < p("0.124") and lower > p("0.10")
    return e,vol


def variance():
    # Independent 48-slab variance bound at lam_a = 9.5 (lam in [9.5, 11.5]),
    # where P_0, -P_1, P_2, -P_3 are all strictly positive on [9.5, inf).
    c = chord()
    lam = p("9.5")
    poly = -1+9*lam-8*lam**2+4*lam**3/3
    ratio = p('1.0014')**4
    moment = 4*(6*ratio**3+72*ratio**2/lam+360*ratio/lam**2+720/lam**3)/3
    near = (1+p('1.1014')**4)*moment/(8*p("0.9")**16)
    # For s>=9.5*c*72^2, (4/3)s^3 exp(-s/2) decreases.
    floor = lam*c*72**2
    far = 257*iv.exp(12-floor/2)*4*floor**3/3 * 6*16/(8*lam**3*c**4)
    margin = poly-near-far
    assert margin > 460
    total = p(0)
    for i in range(25,73):
        a,b = p(i)/100,p(i+1)/100
        delta = a*p('0.0014')
        def inverse_speed(u):
            return 1/iv.sqrt(p('0.0000915')+p('0.315')*u+p('0.6849085')*u**4)
        radius = sum(inverse_speed(p(j)/100)/100 for j in range(i+2,101))-2*delta
        vx = a**4*(b-a)*inverse_speed(b)*4*iv.pi/3*radius**3
        assert iv.sqrt(p("11.5")*p("0.124")/(10**30*k0*a**4)) < delta**2/10000
        for j in range(95,115):
            upper = (p(j+1)/10)*ratio
            assert upper < 12
            vy = iv.pi*p('0.99')**2*delta**2*a**2*(iv.sqrt(p(j+1)/10)-iv.sqrt(p(j)/10))/iv.sqrt(k0)
            total += vx*vy*8/3*margin**2*iv.exp(-2*upper)/p("0.124")**p("1.5")
    return total


def clt(curved, region3, c):
    # Normalize by powers of Lambda before evaluating over an epsilon interval.
    H = p("3.25") if curved else p(2)
    vmin = p("0.10") if curved else 2*iv.pi/3
    k = k0*(chord() if curved else 1)
    eps = p([(1/p("1.47e12")**4).a,(1/p("1.401e11")**4).b]) if region3 else p(1)
    L = p("1.0125e240")*eps
    assert L > 10**30
    b = p("0.107")
    assert 8*b < 1-iv.exp(-2)
    h = k*b
    # M_k exp(-eps*n/2) pointwise for all eps in (0,1], n >= 0 via
    # (1-eps)^{n-j} <= e^{j} e^{-eps*n} and sup_{x>=0} (x^j/j!) e^{-x/2} = (2j/e)^j / j!.
    def kernel(row):
        return 4/iv.sqrt(6)*sum(
            p(v)*(p(1) if j == 0 else (2*p(j)/iv.e)**j/iv.factorial(j))*iv.exp(p(j))
            for j, v in enumerate(row)
        )
    m0,m1,m2 = [kernel(a) for a in ([1,9,16,8],[10,25,24,8],[35,49,32,8])]
    cap1 = 2*iv.pi*H**2/iv.sqrt(vmin*h)
    lab1 = iv.pi*H/(2*h)
    cap2 = 4*iv.pi*k0*H**2/(iv.sqrt(vmin)*h**p("1.5"))
    lab2 = 2*iv.pi*k0*H/h**2
    def envelope(A,B,one):
        # Missing identifications in a 4-tuple cost at least one epsilon.
        z = max(A.b,B.b,one.b)
        return (m0*one+2*m1*(A+(14*eps)**p("0.25")*z)
                +m2*(B+(224*eps)**p("0.25")*z))
    cap = envelope(2*cap1,cap2,p(1))
    lab = envelope(2*lab1,lab2,2*H)
    U = max(cap.b,lab.b)
    J = 32*iv.pi/iv.sqrt(h*vmin)
    log = iv.ln(2*H*iv.sqrt(L))
    # R_j / sqrt(L) for j=1,2 and R_4/L
    r1 = J*2*H*U
    r2 = J*(p("0.5")+log)*U**2
    r4 = (16*iv.pi/vmin)*(p("0.25")+log)*U**4
    G = 4*iv.sqrt(r2)+2*(eps*r4)**p("0.25")
    mean = 2+2*m0*cap1+m1*cap2
    g1v = 4*r1*G/(c*L**p("0.25"))
    g1m = 4*r1/(iv.sqrt(c)*L**p("0.25"))
    g2 = iv.sqrt(eps)*r2/(c*iv.sqrt(L))
    g3 = 4*(mean/(iv.sqrt(c)*L**p("0.25"))+iv.sqrt(eps)*G**3/(c**p("1.5")*iv.sqrt(L)))
    dw = g1v+g1m+g2+g3
    dk = iv.sqrt(2*dw/iv.sqrt(2*iv.pi))
    return [g1v,g1m,g2,g3,dw,dk]


def run():
    print("[bound] age, volume upper:",*[a.b for a in background()])
    var_iv = variance()
    print("[bound] chord",chord().a,"variance (lam_a=9.5)",var_iv.a)
    for curved in (False,True):
        for region3 in (False,True):
            print("[bound] curved",curved,"III",region3)
            for name,v in zip(("g1v","g1m","g2","g3","dW","dK"),clt(curved,region3,var_iv.a if curved else p("0.000039"))):
                print(name,v.b)
                if name == 'dW':
                    assert v < p('0.01')
                if name == 'dK':
                    assert v < p('0.1')


if __name__ == "__main__":
    run()
