"""Finite-L endpoint moments via two ordered generalized eigenvalues."""
from math import comb, factorial as fac
from fractions import Fraction as Q
from functools import lru_cache
from mpmath import iv


def angular(deg, digits=200):
    """Exact H_k represented on a common integer lattice, enclosing pi separately."""
    from math import lcm
    size = 2*deg+8
    # Rounding only once in zeta(2). Subsequent floors checked by divisibility.
    scale = lcm(*range(1,size+deg+6))**2 * fac(deg+2)**2
    assert digits >= 200
    iv.dps = digits + 25
    z = iv.pi**2/6
    for zeta in [int((z*10**digits).a),int((z*10**digits).b)+1]:
        unit = scale*10**digits
        harmonic = [0]
        square = [0]
        for i in range(1,size+6):
            harmonic.append(harmonic[-1]+unit//i)
            square.append(square[-1]+unit//(i*i))

        def simple(i,j):
            if i==j:
                return zeta*scale-square[i]
            return (harmonic[j]-harmonic[i])//(j-i)

        h = []
        for k in range(deg+1):
            edge = []
            if k == 0:
                edge = [unit//(j+1)-unit//(2*(j+2)) for j in range(size)]
            if k == 1:
                edge = [unit//(2*(j+1)*(j+2)) for j in range(size)]
            if k == 2:
                edge = [sum(a*b*simple(i,j+r) for i,a in enumerate([1,-2,1])
                            for r,b in enumerate([1,-2,1])) for j in range(size)]
            if k >= 3:
                prev = h[-1]
                def divide(v,d):
                    ans,rem = divmod(v,d)
                    if rem:
                        raise ArithmeticError("insufficient lattice")
                    return ans
                edge = [prev[0][0]+divide(6*prev[0][1]-2*prev[0][0],k-2)]
                for j in range(size-1):
                    diff = prev[0][j]-prev[0][j+1]-prev[1][j]+prev[1][j+1]
                    rhs = divide(unit,(j+k+1)*comb(j+k,k))
                    edge.append(edge[-1]+divide(3*diff-rhs,k-2))
            grid = [edge]
            for i in range(1,size):
                last = grid[-1]
                if k:
                    x,y = h[-1][i-1],h[-1][i]
                    grid.append([edge[i]]+[last[j]-x[j]+x[j+1]+y[j]-y[j+1]
                                              for j in range(size-1)])
                else:
                    grid.append([unit//((i+1)*(j+1))-unit//((i+2)*(j+2)) for j in range(size)])
            h.append(grid)
        yield h,unit


@lru_cache(None)
def dilation(i,l,single):
    """Coefficients of the Schur expansion after integrating the exterior."""
    N = 2*i+1
    n = 2*l+(4 if single else 2)
    weight = Q(144*fac(n)**2*fac(N)**2, N*fac(n+4+2*i)*fac(n+5+2*i))
    # Single shift: a and b exponents run from 0 to N.
    def sums(offset):
        return sum(comb(n-2+a,a)*(a**offset) for a in range(N+1))
    s0,s1,s2 = map(sums,range(3))
    # sum (a-b) C_a (n+a-mu*(n+a-1))
    co = [(comb(n-2+b,b)*(s2-b*s1+n*(s1-b*s0)),
           -comb(n-2+b,b)*(s2-b*s1+(n-1)*(s1-b*s0))) for b in range(N+1)]
    if single:
        return weight*144/(n*(n-1))**2,co
    q = n+2*i+6
    return weight*12/((q-1)*q**2*(q+1)),n,N


def single(i,j,k,h,unit):
    weight,co = dilation(i,j+k,True)
    total = 0
    for t in range(k+1):
        g = h[t]
        s = 2*(j+k)
        val = sum(a*g[b+2*k][s]+c*g[b+2*k][s+1] for b,(a,c) in enumerate(co))
        total += comb(k,t)*2**t*val
    return weight*Q(total,unit)


def stagger(i,j,k):
    weight,n,N = dilation(i,j+k,False)
    # det(B)^(2k) folded with a Schur polynomial using the full square.
    f = [Q(comb(n+a,a),(2*k+a+1)*(2*k+a+2)) for a in range(N+1)]
    return 12*weight*(sum(f)*sum(a*a*x for a,x in enumerate(f))-sum(a*x for a,x in enumerate(f))**2)


def ordered(m):
    return Q(12, (2*m+1)*(2*m+2)**2*(2*m+3))*Q(12,(2*m+3)*(2*m+4)**2*(2*m+5))


def nested(i,j,k):
    return ordered(j+k)*ordered(i+j+k+2)


def chebyshev(L,d):
    """e^(-L) times monomial polynomial for exp(-L*s), 0<=s<=1."""
    M = 4*L+100
    den = fac(M)*4**M
    c = [sum(L**j*(den//(fac(j)*4**j))*comb(2*j,j-r) for j in range(r,M+1))
         *(1 if r==0 else 2) for r in range(d+1)]
    ans = [0]*(d+1)
    last,x = [],[1]
    for z in c:
        for j,v in enumerate(x):
            ans[j] += z*v
        y = [0]*(len(x)+1)
        for j,v in enumerate(x):
            y[j] += (2 if last else 1)*v
            y[j+1] -= (4 if last else 2)*v
        for j,v in enumerate(last):
            y[j] -= v
        last,x = x,y
    return ans,den,1-iv.exp(-iv.mpf(L))*sum(c)/den


def shift_poly(L,a,b):
    # In units of 1/720, coefficients of the shift difference times e^(L*s).
    values = [-1,9,-16,8,0,0,0]
    result = {}
    for g in range(4):
        for x in range(4-g):
            for y in range(4-g):
                power = x+y+g
                base = (values[a+x+g]*values[b+y+g]-values[x+g]*values[y+g])
                base *= L**power*(720//(fac(g)*fac(x)*fac(y)))
                for i in range(x+1):
                    for j in range(y+1):
                        key = (i,j,power-i-j)
                        result[key] = result.get(key,0)+base*comb(x,i)*comb(y,j)*(-1)**(x+y-i-j)
    return {k:v for k,v in result.items() if v}


def scaled_stagger(i,j,k,fden):
    weight,n,N = dilation(i,j+k,False)
    c0=c1=c2=0
    for a in range(N+1):
        v = (fden//((2*k+a+1)*(2*k+a+2)))*comb(n+a,a)
        c0 += v
        c1 += a*v
        c2 += a*a*v
    return weight*Q(12*(c0*c2-c1*c1),fden**2)


def endpoint(L=75,d=66):
    from math import lcm
    iv.dps = 225
    ans,den,err = chebyshev(L,d)
    assert err.a >= 0
    forms = [shift_poly(L,*pair) for pair in ((1,0),(1,1),(2,0))]
    limit = d+6
    # Common denominators for the Chebyshev sums and moment floors.
    lattice = 10**180
    fden = lcm(*range(1,2*limit+10))**2
    fall = [[fac(i)//fac(i-k) if i>=k else 0 for k in range(7)] for i in range(limit+1)]
    scale = [v*fac(i) for i,v in enumerate(ans)]
    def combine(form,i,j,k):
        vec = [0]*7
        for (a,b,c),v in form.items():
            vec[a+b+c] += v*fall[i][a]*fall[j][b]*fall[k][c]*(-1)**c
        return (-1)**k*sum(vec[t]*scale[i+j+k-t] for t in range(max(0,i+j+k-d),min(i+j+k,6)+1))
    factorial = fac(limit)
    ez = iv.exp(-iv.mpf(L))
    def output(total,tol,idx):
        mass = (72,2,2)[idx]
        return ez*iv.mpf([total-tol,total+tol])*705600/(den*720*factorial*lattice)+(
            iv.mpf([-1,1])*mass*err*sum(map(abs,forms[idx].values()))/720)
    extra = [0,0,0]
    costs = [0,0,0]
    single_ranges = []
    for pass_id,(h,unit) in enumerate(angular(limit)):
        single_sum = 0
        # Contract each angular column once per (l,k,b), preserving exact integers.
        for l in range(limit+1):
            if l%10==0:
                print("pass, column",pass_id,l,flush=True)
            @lru_cache(None)
            def column(k,b):
                x=y=0
                for t in range(k+1):
                    row=h[t][b+2*k]
                    f=comb(k,t)<<t
                    x+=f*row[2*l]
                    y+=f*row[2*l+1]
                return x,y
            for i in range(limit-l+1):
                weight,co = dilation(i,l,True)
                s = 2*l
                for k in range(l+1):
                    j = l-k
                    mul = factorial//(fac(i)*fac(j)*fac(k))
                    q = combine(forms[0],i,j,k)*mul*4
                    if q:
                        v = sum(a*x+c*y for b,(a,c) in enumerate(co)
                                for x,y in (column(k,b),))
                        single_sum += q*(v*weight.numerator*lattice//(weight.denominator*unit))
                        if not pass_id:
                            costs[0] += abs(q)
                    if not pass_id:
                        for idx in (1,2):
                            q = combine(forms[idx],i,j,k)*mul*2
                            if q:
                                v = scaled_stagger(i,j,k,fden) if idx==1 else nested(i,j,k)
                                extra[idx] += q*(v.numerator*lattice//v.denominator)
                                costs[idx] += abs(q)
        single_ranges.append(output(single_sum,costs[0],0))
        del h
        print("[bound] evaluation",single_ranges[-1],flush=True)
    one = iv.mpf([min(x.a for x in single_ranges),max(x.b for x in single_ranges)])
    return one,output(extra[1],costs[1],1),output(extra[2],costs[2],2)


if __name__=="__main__":
    import sys
    L,d = map(int,sys.argv[1:] or ["75","66"])
    vals = endpoint(L,d)
    print("[bound] L, degree",L,d)
    for label,v in zip(("10+01","11","20+02"),vals):
        print("[bound]",label,v)
    print("[bound] E/C",sum(vals))

