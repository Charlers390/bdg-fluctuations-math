"""[bound] Finite-density bulk via exterior products and displacement projections."""
from fractions import Fraction as Q
from math import factorial, comb, lcm
from functools import lru_cache
from math import isqrt
if __package__:
    from .cert_thm2_kappa1_origin import row
else:
    from certificates.cert_thm2_kappa1_origin import row


def bulk1(L,J=340):
    assert 0<L<=100 and J>=320
    # Only the tested intensity appears here. Enclose psi directly.
    den = factorial(J+2)*lcm(*range(1,2*J+2))**3
    @lru_cache(None)
    def beta(a,b):
        return scale//((a+b+1)*comb(a+b,a))
    # Every beta denominator divides this lcm by binomial expansion.
    scale = lcm(*range(1,4*J+10))
    rows = []
    total = 0
    for j in range(2,J+1):
        n = 2*j-1
        c = 6*(-L)**j*(den//(factorial(j)*n*(n-1)*(n-2)))
        a = row(n)
        rows.append((c,a))
        for d,b in rows:
            x = sum(i*k*beta(p+r,q+s) for i,p,q in a for k,r,s in b)
            y = sum(i*k*beta(p+s,q+r) for i,p,q in a for k,r,s in b)
            total += (1 if b is a else 2)*c*d*(x*x-y*y)
    error = Q(12*L**(J+1),factorial(J+1))
    assert error < 1
    return (12*Q(total,(den*scale)**2)-6*error*(200*L**2+1))*Q(705600,L**3)


def beta(i):
    return Q(2,(i+1)*(i+2)*(i+3))


@lru_cache(None)
def space(a,b):
    def mono(i,j):
        return beta(i+j+1)/(j+1)
    def f(i,j):
        return 48*(-1)**j*((mono(i+1,j)+mono(i,j+1)-mono(i+1,j+2)-mono(i,j+3))/2
                          +mono(i+1,j+1)-mono(i,j+2))
    return f(a+1,b)-f(b,a+1)


@lru_cache(None)
def time_like(a,b):
    return 24*(beta(a+2)*beta(b)-beta(a+1)*beta(b+1))


def gram(rows,F):
    return [[sum(F(a+c-j,b+d+j) for j in range(min(a-b,c-d)+1))
             for a,b in rows] for c,d in rows]


def choose_test(G,b):
    """Propose coefficients by integer Cholesky. No precision claim is used."""
    s = 10**150
    def proposal(q):
        return q.numerator*s*s//q.denominator
    low = []
    y = []
    for i,(g,rhs) in enumerate(zip(G,b)):
        u = []
        for j,v in enumerate(low):
            u.append((proposal(g[j])-sum(a*c for a,c in zip(u,v)))//v[j])
        d = isqrt(proposal(g[i])-sum(a*a for a in u))
        y.append((proposal(rhs)-sum(a*c for a,c in zip(u,y)))//d)
        low.append(u+[d])
    x = [0]*len(b)
    for i in reversed(range(len(b))):
        x[i] = (y[i]*s-sum(x[j]*low[j][i] for j in range(i+1,len(x))))//low[i][i]
    return x


def bulk2(L,n=16,J=560):
    """Choose a test by integer Cholesky and certify it by rational arithmetic."""
    assert 1 <= L <= 100 and J>=550
    # H'' Maclaurin coefficients, in units 1/(3 J!)
    common = 3*factorial(J)
    poly = [-(105+147*i+48*i*(i-1)+4*i*(i-1)*(i-2))*(-L)**i*(factorial(J)//factorial(i))
            for i in range(J+1)]
    error = 2*Q((105+147*(J+1)+48*(J+1)**2+4*(J+1)**3)*L**(J+1),3*factorial(J+1))
    rows = [(2*i-j,j) for i in range(n+1) for j in range(i+1)]
    scale = lcm(*range(1,2*J+2*n+16))**6
    @lru_cache(None)
    def val(a,b):
        # 12 [beta(a+2)*beta(b) - beta(a+1)*beta(b+1)]
        return 48*(scale//((a+3)*(a+4)*(a+5)*(b+1)*(b+2)*(b+3))
                 -scale//((a+2)*(a+3)*(a+4)*(b+2)*(b+3)*(b+4)))
    integrals = [Q(sum(x*val(a+4+2*i,b+4+2*i) for i,x in enumerate(poly)),(a-b+1)*scale*common)
                 for a,b in rows]
    total = Q(0)
    for F in (time_like,space):
        G = gram(rows,F)
        b = [F(*ij)*x for ij,x in zip(rows,integrals)]
        coeff = choose_test(G,b)
        target = sum(x*y for x,y in zip(coeff,b))
        norm = sum(x*sum(y*z for y,z in zip(coeff,g)) for x,g in zip(coeff,G))
        assert norm>0
        slack = error*sum(abs(c)*(i-j+1) for c,(i,j) in zip(coeff,rows))
        assert abs(target)>slack
        total += (abs(target)-slack)**2/norm
    return total*L**2*352800


def floor_bound(x):
    return Q(x.numerator*10**9//x.denominator,10**9)


if __name__=='__main__':
    import sys
    L = int(sys.argv[1]) if len(sys.argv)>1 else 100
    n = int(sys.argv[2]) if len(sys.argv)>2 else 16
    print("[bound] L",L,"n",n,flush=True)
    a = bulk1(L)
    print("[bound] B1/C >=",floor_bound(a),flush=True)
    b = bulk2(L,n)
    print("[bound] B2/C >=",floor_bound(b),flush=True)
    print("[bound] B/C >=",floor_bound(a+b),flush=True)

