"""Regression checks for Theorems 4.5 and 4.6 (crossing window and small-eps uniqueness)."""
from fractions import Fraction as Q
from math import factorial
import unittest
from mpmath import iv
from certificates import cert_thm4_crossing_negative as neg


class TestThm4AndThm5Crossing(unittest.TestCase):
    def setUp(self):
        self._old_dps = iv.dps
        iv.dps = 45

    def tearDown(self):
        iv.dps = self._old_dps

    def test_low_orders_against_independent_class_expansion(self):
        p = neg.endpoint(3)
        unit = neg.GRID*factorial(3)
        b1 = neg.square(3)
        for n,row in enumerate([[-800,270],[Q(43084,165),Q(-14868,165),Q(826,165)],
                                [-Q(447118,7865),Q(2979473,141570),None,Q(329,1815)]]):
            for i,x in enumerate(row):
                z = Q(p[n][i],unit)+(0 if i else b1[n]*neg.CINV)
                if x is None:
                    iv.dps = 160
                    val = iv.mpf(2599808036)/23595-iv.mpf(17561600)*iv.pi**2/1573
                    assert iv.mpf(z.numerator)/z.denominator >= val
                    assert iv.mpf(z.numerator)/z.denominator-val < iv.mpf("1e-80")
                else:
                    assert 0 <= z-x < Q(1,10**80)


    def test_class_weights_and_one_witness(self):
        moment = neg.moments(2)
        assert [moment(i,0,0,0)*neg.CINV for i in range(4)] == [1688,72,2,2]
        assert sum(moment(i,0,0,1) for i in range(4)) == Q(1,1455300)
        assert neg.overlap() < Q(912,10**11)
        assert neg.poisson() == Q(1225,2)


    def test_finite_smearing_complete_cover(self):
        self.assertLessEqual(neg.certify(), Q(-3302213, 10**6))
        self.assertGreater(neg.tail(7, 50, 38), 57000)
        self.assertTrue(Q(1,100000) < neg.tail(7, 72, 38) < Q(11,1000000))


    def test_spacelike_euler_identity(self):
        import sympy as s
        r,w,t = s.symbols("r w t",positive=True)
        f = (4*t**3-48*t**2+147*t-105)*s.exp(-t)
        def g(h):
            return r**4*h.subs(t,r**2*w**2)
        for _ in range(4):
            h = 2*f+t*s.diff(f,t)
            assert s.expand(g(h)-r*s.diff(g(f),r)/2) == 0
            f = s.expand(h)
        # The adjoint of 1 + (r/2) d/dr sends the constant 1 to 1/2.
        assert 1-s.diff(r/2,r) == s.Rational(1,2)


    def test_offset_boost(self):
        from sympy import symbols, expand, simplify
        u, v, z, l, h, y, d = symbols("u v z l h y d", real=True)
        a, b = (1 + u**2) / 2, (1 - u**2) / 2
        time, axis = a * h * l + b * d * y, b * h * l + a * d * y
        assert expand(time**2 - axis**2 - u**2 * h**2 * (l**2 - d**2) - u**2 * d**2 * (h**2 - y**2)) == 0
        assert expand(time + axis - h * l - d * y) == 0
        assert simplify((a**2 - b**2) / u**2) == 1


    def test_full_constant_jacobian_and_majorant(self):
        from sympy import Matrix, Rational, symbols, integrate, simplify
        P, x, b, D = symbols("P x b D", positive=True)
        t, r = (P + b * x / P) / 2, (P - b * x / P) / 2
        radial = -96 * r**2 * Matrix([t, r]).jacobian([P, x]).det()
        assert simplify(radial - 12 * b * P * (1 - b * x / P**2)**2) == 0
        assert simplify(integrate(12 * P * (1 - P * D)**2, (P, 0, 1 / D)) - 1 / D**2) == 0
        assert simplify(integrate(12 * P, (P, 0, 1 / D)) - 6 / D**2) == 0
        assert Matrix.diag(P, b / P, b**Rational(1, 2), b**Rational(1, 2)).det() == b**2


    def test_second_order_root_correction(self):
        from sympy import symbols, simplify, series, sqrt, log
        t, m, c, k, r = symbols("t m c k r", real=True)
        a = 2 * m - k - r
        residual = 4 * sqrt(1 + a * t) * (2 + t * (k - 2 * m + log(1 + a * t) + r)) - 8
        assert simplify(series(residual, t, 0, 2).removeO()) == 0


    def test_slice_constants_and_replay(self):
        from sympy import Rational
        from certificates import cert_thm5_small_eps_uniqueness as cert
        assert cert.window() > Rational(5, 1000)
        assert cert.slice_budget() > Rational(53, 100)
        assert cert.threshold() == (1970000000000, 3940000000000)
        u = cert.uniqueness()
        assert iv.mpf('56.76382822') < u['K_star'] < iv.mpf('56.76382827')




if __name__ == '__main__':
    unittest.main()
