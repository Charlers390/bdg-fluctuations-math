"""Regression checks for Theorems 4.2, 4.3, 4.5, 5.3, and 5.11."""
from fractions import Fraction as Q
from math import factorial, comb
import unittest
from mpmath import iv
from certificates import cert_thm2_kappa1_tail as joint
from certificates import cert_thm4_crossing_endpoint as ep


class TestThm2ToThm4Certificates(unittest.TestCase):
    def setUp(self):
        self._old_dps = iv.dps
        iv.dps = 45

    def tearDown(self):
        iv.dps = self._old_dps

    def test_schur_binomial_against_collapsed_moments(self):
        def b(i,j):
            return Q(12,(i+2)*(i+3)*(j+1)*(j+2))
        for u,v in [(Q(29,40),Q(23,40)),(Q(19,20),Q(1,25)),(Q(1,2),Q(1,3))]:
            x,y = u/(1-u),v/(1-v)
            f = (1-u)*(1-v)
            for k in range(10):
                m=2*k
                raw = sum(Q((i-j+1)*comb(m+1,i+1)*comb(m+1,j),m+1)*b(i,j)*b(m-j,m-i)
                          *(x**(i+1)*y**j-x**j*y**(i+1))/(x-y)
                          for i in range(m+1) for j in range(i+1))
                assert joint.moment(u,v,k) == raw*(u-v)*(u*v)**2*f**(m+2)


    def test_kernel_table_against_independent_series(self):
        tab = joint.tables()
        # Integrate exp(-z^2) on [x,6] by Taylor in z^2. Add a signed tail interval.
        for j in [1,29,512,1024,3001,5307,6143]:
            x = iv.mpf(j)/joint.GRID
            J=[]
            for k in range(4):
                s=iv.mpf(0)
                for l in range(180):
                    power = 2*l+2-k
                    t = (iv.mpf(6)**power-x**power)/power if power else iv.ln(6/x)
                    s += (2*(-1)**l)*t/factorial(l)
                J.append(s*x**k)
            a,b,c,d = J
            error = 36*iv.mpf(36)**180/factorial(180)
            for row,val in enumerate([a-3*b+3*c-d,a-3*c+2*d,a-d,a]):
                lower = iv.mpf(int(tab[row,0,j]))/joint.UNIT
                upper = iv.mpf(int(tab[row,1,j]))/joint.UNIT
                assert lower <= max(iv.mpf(0), (val-error).a)
                assert min(iv.mpf(1),(val+error+iv.exp(-36)).b) <= upper


    def test_entire_positive_axis(self):
        from certificates.cert_thm2_kappa1_bridge import certify
        from certificates.cert_thm2_kappa1_origin import certify_origin, polynomial
        assert polynomial(4)[0] == -Q(800,705600)
        assert certify_origin() <= -Q(5299,200000000)
        assert certify() == -Q(82154580782961,562949953421312)


    def test_spacelike_limit(self):
        from certificates.cert_thm3_spacelike_c2 import certify as projection
        from certificates.cert_thm3_plancherel_helper import certify
        assert projection(32) > iv.mpf('0.002934')
        value = certify()
        assert iv.mpf('0.5309139693') < value < iv.mpf('0.5309139696')


    def test_clt_full_windows(self):
        from certificates.cert_thm7_curved_clt import background,variance,clt
        background()
        c = variance().a
        assert c > iv.mpf("4.36111e-10")
        for curved in (False,True):
            for iii in (False,True):
                v = clt(curved,iii,c if curved else iv.mpf('0.000039'))
                assert all(x > 0 for x in v)
                assert v[-2] < iv.mpf("9.44e-5")
                assert v[-1] < iv.mpf("0.00868")


    def test_endpoint_exact_class_moments(self):
        angles = list(ep.angular(6))
        rows = [((0,0,0),Q(1,19600),Q(1,352800)),((2,0,0),Q(59,178378200),Q(1,237837600)),
                ((1,1,0),Q(17,960498000),Q(953,499458960000)),((0,2,0),Q(23,2497294800),Q(1,237837600)),
                ((1,0,1),Q(47,6936930000),Q(1,4756752000)),((0,1,1),Q(23,13873860000),Q(1,4756752000))]
        for args,x,y in rows:
            assert all(2*ep.single(*args,h,u)==x for h,u in angles)
            assert 2*ep.stagger(*args)==y
        assert 2*ep.stagger(0,0,2)==Q(1,24972948000)
        assert ep.nested(0,0,0)==Q(1,705600)
        vv = 8*iv.pi**2/1486485-iv.mpf(3316139)/62432370000
        vals = [2*ep.single(0,0,2,h,u) for h,u in angles]
        assert iv.mpf(min(vals).numerator)/min(vals).denominator < vv
        assert iv.mpf(max(vals).numerator)/max(vals).denominator > vv


    def test_endpoint_polynomial_and_bulk_projections(self):
        from certificates.cert_thm4_crossing_bulk import space, time_like
        from certificates.cert_thm4_crossing_midpoint import full, tl, bulk
        assert space(0,0)==Q(9,10) and time_like(0,0)==Q(1,10)
        assert full(0,0,1)==-Q(1,24)
        assert tl(0,0,0)==Q(1,10)
        assert bulk(100,4,2)>Q(1,20)
        p,d,err=ep.chebyshev(75,66)
        assert 0 < err < iv.mpf('1e-18')
        for x in (Q(0),Q(1,4),Q(1)):
            val=sum(v*x**i for i,v in enumerate(p))/d
            y=iv.exp(-75)*val.numerator/val.denominator
            ref=iv.exp(-75*iv.mpf(x.numerator)/x.denominator)
            assert abs(y-ref).a<=err.b



    def test_finite_crossing_certificate_arithmetic(self):
        from certificates.cert_thm4_crossing_combine import combine,factors_from_logs
        assert combine(*factors_from_logs()) == Q(11,1000)



if __name__ == '__main__':
    unittest.main()
