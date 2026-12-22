"""[bound] Tensor Bernstein exclusion for the full range of smearing."""
from fractions import Fraction as Q
from math import comb, factorial as fac, lcm
from functools import lru_cache
from certificates import cert_thm4_crossing_endpoint as ep
from certificates import cert_thm2_kappa1_origin as origin

CINV = 705600
GRID = 10**100
CLASSES = ((1,0,4),(1,1,2),(2,0,2))


def overlap():
    # Two independent beta-prime(10,3) radii. Conditional splits beta(5,5).
    mass = Q(288,26)*Q(fac(4)**2*fac(2),fac(12))**2
    regular = 25+5*10+2*55*Q(5*5,10*11)+Q(25,2)
    m1,m2,m3 = Q(3,13),Q(12,13*14),Q(60,13*14*15)
    inv = m1/2-(m2-m1**2)**2/(2*(m3-m1*m2))
    inv2 = m1**2/4
    loss = 2/(2+Q(10,3)+Q(8,3)+Q(4,9))+Q(4,12)
    extra = -8+18*(1+4*inv+4*inv2)-2*loss
    return Q(1,1248647400)+mass*(regular+extra)


def difference(n):
    return sum((-1)**(n-i)*comb(n,i)*x for i,x in enumerate((-1,9,-16,8)) if i<=n)


def poisson():
    # 18 e^(2t)*[1225 t^2/2 - (1+36t/25)^2*(Var(b(N)) - t H'(t)^2)].
    p = (-3,27,-24,4)
    d = (30,-75,36,-4)
    v = (3,243,384,32)
    def scaled(n):
        if n<0:
            return 0
        a = -6*sum(x*fac(n)//fac(n-i) for i,x in enumerate(v) if i<=n)
        a += 2*fac(n)*sum(p[i]*p[j]*(i+j==n)+d[i]*d[j]*(i+j+1==n)
                           for i in range(4) for j in range(4))
        return a
    c = []
    for n in range(12):
        a = 0 if n<2 else 9*1225*2**(n-2)*n*(n-1)
        z = a+scaled(n)+2*SLOPE*n*scaled(n-1)+SLOPE**2*n*(n-1)*scaled(n-2)
        c.append(z/(18*fac(n)))
    assert all(x>=0 for i,x in enumerate(c) if i not in (6,8))
    assert 4*c[5]*(c[7]-20)>c[6]**2 and 4*20*c[9]>c[8]**2
    return Q(1225,2)


def endpoint(N):
    """Integer upper coefficients in units 1/(GRID*N!), after division by C*eps."""
    den = fac(N)
    fd = lcm(*range(1,2*N+10))**2
    delta = [difference(i) for i in range(N+3)]
    def shifts(i,j,k):
        for m,n,mult in CLASSES:
            yield tuple(mult*sum(comb(m,u)*comb(n,r-u)*delta[i+k+u]*delta[j+k+r-u]
                        for u in range(max(0,r-n),min(m,r)+1)) for r in (1,2))
    hull = []
    for side,(h,unit) in enumerate(ep.angular(N)):
        @lru_cache(None)
        def column(k,l,b):
            return sum((comb(k,t)<<t)*h[t][b+2*k][2*l] for t in range(k+1)), sum((comb(k,t)<<t)*h[t][b+2*k][2*l+1]
                                                for t in range(k+1))
        main = [[0]*(N+2) for _ in range(N+1)]
        if side==0:
            other = [[0]*(N+2) for _ in range(N+1)]
            cost = [[0]*(N+2) for _ in range(N+1)]
        for l in range(N+1):
            for i in range(N-l+1):
                weight,co = ep.dilation(i,l,True)
                for k in range(l+1):
                    j = l-k
                    n = i+l
                    s = sum(a*x+c*y for b,(a,c) in enumerate(co) for x,y in [column(k,l,b)])
                    v = s*weight.numerator*GRID//(weight.denominator*unit)
                    mul = den//(fac(i)*fac(j)*fac(k))*CINV
                    a,b,c = shifts(i,j,k)
                    if not side:
                        g = ep.scaled_stagger(i,j,k,fd)
                        z = ep.nested(i,j,k)
                        y = g.numerator*GRID//g.denominator
                        w = z.numerator*GRID//z.denominator
                    for r in range(2):
                        main[n][k+r] += mul*a[r]*v
                        if not side:
                            other[n][k+r] += mul*(b[r]*y+c[r]*w)
                            cost[n][k+r] += mul*(abs(a[r])+abs(b[r])+abs(c[r]))
            column.cache_clear()
        hull.append(main)
        del h
    return [[max(hull[0][i][j],hull[1][i][j])+other[i][j]+cost[i][j]
             for j in range(N+2)] for i in range(N+1)]


def square(J):
    p = [Q(0)]*(2*J-2)
    for i in range(2,J+1):
        n = 2*i-1
        a = origin.row(n)
        c = Q(6*(-1)**i,fac(i)*n*(n-1)*(n-2))
        for j in range(i,J+1):
            m = 2*j-1
            b = origin.row(m)
            g = origin.inner(a,b)**2-origin.inner(a,b,True)**2
            p[i+j-3] += (12 if i==j else 24)*c*g*Q(6*(-1)**j,fac(j)*m*(m-1)*(m-2))
    return p


def tail(R,N,J):
    assert N>=6 and J>=2 and 2*R<=J+2
    e = 2*Q(R**(J-1),fac(J+1))
    assert e<1
    err = CINV*6*R*201*e
    for (a,b,m),mass in zip(CLASSES,(72,2,2)):
        # Triangle bound over both single shifts and the pure double difference.
        # U+V-eps*v can exceed one. Only the exponential remainder needs 2R.
        def norm(i,j):
            return sum(Q(abs(x)*(2*R)**(N+1-sum(k)),720*fac(N+1-sum(k)))
                       for k,x in ep.shift_poly(R,i,j).items())
        err += mass*(norm(a,b)+(2*a*norm(1,0)+2*b*norm(0,1) if a+b==2 else 0))
    return err


def bernstein(rows,R):
    n,m = len(rows)-1,len(rows[0])-1
    def matrix(d,r):
        return [[comb(i,k)*r**k*fac(k)*fac(d-k) for k in range(i+1)] for i in range(d+1)]
    l,t = matrix(n,R),matrix(m,1)
    u = [[sum(a*b for a,b in zip(row,w)) for w in t] for row in rows]
    return max(sum(a*b for a,b in zip(col,w)) for col in zip(*u) for w in l),fac(n)*fac(m)



SLOPE = Q(36,25)


@lru_cache(None)
def one_mark(i,j):
    def coeff(k):
        n = 2*k+3
        return Q(144*(n+2),(n-2)*((n-1)*n*(n+1)*(n+2))**2)
    a,b = origin.row(2*i+3),origin.row(2*j+3)
    return 12*coeff(i)*coeff(j)*(origin.inner(a,b)**2-origin.inner(a,b,True)**2)


def moments(degree):
    h,unit = next(ep.angular(2*degree+4))

    @lru_cache(None)
    def moment(kind,i,j,k):
        assert k in (0,1)
        if kind==1:
            return 4*ep.single(i,j,k,h,unit)
        if kind==2:
            return 2*ep.stagger(i,j,k)
        if kind==3:
            return 2*ep.nested(i,j,k)
        full = one_mark(i,j) if k else ep.ordered(i)*ep.ordered(j)
        return full-sum((moment(c,i,j,k)+moment(c,j,i,k))/2 for c in (1,2,3))
    return moment


def savings(R=7,degree=3):
    # Solve in each orientation, then evaluate an exact polynomial at general L.
    from sympy import Matrix
    moment = moments(degree)
    w = [(1,0,1),(0,1,1),(1,1,2)]
    result = [Q(0)]*4
    for kind in range(4):
        s = [(i,j) for i in range(degree+1) for j in range(degree+1)]
        def vector(row,n):
            i,j = row
            return sum(moment(kind,i+a,j+b,1) for a,b,t in w if t==n)
        def gram(row,col,n):
            i,j = row
            k,l = col
            return sum(moment(kind,i+k+a+c,j+l+b+d,0)
                       for a,b,t in w for c,d,u in [(0,0,0)]+w if t+u==n)
        b = [Matrix([vector(x,n) for x in s]) for n in range(1,5)]
        g = [Matrix([[gram(x,y,n) for y in s] for x in s]) for n in range(1,5)]
        v = sum(((R*SLOPE)**n*x for n,x in enumerate(b)),b[0]*0)
        G = sum(((R*SLOPE)**n*x for n,x in enumerate(g)),g[0]*0)
        r = G.inv()*v
        for i,(x,y) in enumerate(zip(b,g)):
            result[i] += SLOPE**(i+1)*Q((r.T*(2*x-y*r))[0])
    return result

def coefficients(N,J):
    p = endpoint(N)
    scale = GRID*fac(N)
    while len(p)<2*J-2:
        p.append([0]*(N+2))
    for i,x in enumerate(square(J)):
        p[i][0] -= (-x*CINV*scale).__floor__()
    p[2][1] -= (-overlap()*poisson()*scale*CINV).__floor__()
    for k,x in enumerate(savings(),3):
        p[k][1] -= (x*poisson()*scale*CINV).__floor__()
    return p,scale


def upper(data,R,N,J):
    p,scale = data
    a,b = bernstein(p,R)
    return Q(a,scale*b)+tail(R,N,J)


def certify():
    N,J = 72,38
    value = upper(coefficients(N,J),7,N,J)
    margin = Q(-(-value*10**6).__floor__(),10**6)
    if margin > Q(-3302213,10**6):
        raise ArithmeticError(margin)
    return margin


if __name__=="__main__":
    print("[bound] overlap second moment <=",overlap())
    print("[bound] 0<L<=7, 0<eps<=1, K/(C eps) <=",certify())

