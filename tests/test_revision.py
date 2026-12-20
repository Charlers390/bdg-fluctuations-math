import unittest
import inspect
from fractions import Fraction as Q
from mpmath import iv
from certificates import cert_thm4_crossing_combine as c
from certificates import cert_thm4_crossing_endpoint as endpoint
from certificates import cert_thm5_small_eps_uniqueness as u

class RevisionTests(unittest.TestCase):
    def test_projection_and_slack(self):
        self.assertEqual(c.rebuild95.__defaults__,(23,19,560))
        self.assertGreater(Q(-8914465655,10**10)+Q(337039443+559654332,10**9),Q(5247209,10**9))
        self.assertEqual(u.window(),Q(5247209,10**9))
        self.assertGreater(sum(c.factors_from_logs()),Q(11055356,10**9))

    def test_small_endpoint_against_direct(self):
        # Direct multinomial contraction, independent of the column cache.
        from math import factorial as f,comb
        old=iv.dps
        try:
            L,d=3,10
            vals=endpoint.endpoint(L,d)
            poly,den,_=endpoint.chebyshev(L,d)
            h,unit=next(endpoint.angular(d+6))
            form=endpoint.shift_poly(L,1,0)
            val=Q(0)
            for (a,b,c0),v in form.items():
                for n,t in enumerate(poly):
                    for i in range(n+1):
                        for j in range(n-i+1):
                            k=n-i-j
                            val+=v*t*comb(n,i)*comb(n-i,j)*(-1)**k*endpoint.single(i+a,j+b,k+c0,h,unit)
            ref=iv.exp(-iv.mpf(L))*4*705600*val.numerator/(720*den*val.denominator)
            self.assertTrue(ref in vals[0])
        finally:
            iv.dps=old

    def test_scaling_and_smoothing(self):
        import sympy as s
        t,l,c,d=s.symbols("t l c d",positive=True)
        self.assertEqual(s.simplify((t/d+d/(2*s.sqrt(2*s.pi))).subs(d,s.sqrt(2*t*s.sqrt(2*s.pi)))-s.sqrt(2*t/s.sqrt(2*s.pi))),0)
        profile=-8+2*c*s.sqrt(l)
        self.assertEqual((l*profile.diff(l)).subs(l,16/c**2),4)
        self.assertEqual(s.simplify(s.exp(-2*t)*s.integrate(s.sinh(d)**2,(d,0,t))-(1-s.exp(-4*t)-4*t*s.exp(-2*t))/8).rewrite(s.exp).simplify(),0)

class StandaloneReplay(unittest.TestCase):
    def test_isolated_import(self):
        import sys, subprocess
        out = subprocess.check_output([sys.executable, '-I', c.__file__, '--from-logs'], text=True)
        self.assertIn('archived K(95,1)',out)
        self.assertIn('archived K(100,1)',out)
