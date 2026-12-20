"""Regression tests for Theorem 3.1 uniform flat-diamond variance bounds and Decimal guards."""
from __future__ import annotations

from decimal import Decimal
import unittest

import mpmath as mp

from bdg_fluctuations.kernels import (
    _dec_erfc_iv,
    _dec_exp_iv,
    _dec_pi_and_constants,
    certify_last_penrose_k2_timelike_positivity_4d,
)


class TestFlatUniformBounds(unittest.TestCase):
    def test_dec_interval_guards_dec1_to_dec5(self):
        """Verify DEC-1..DEC-5 fixes in bdg_fluctuations/kernels.py against 100-digit mpmath."""
        mp.mp.dps = 100
        sqrt_pi_50 = _dec_pi_and_constants()[0]

        lo_e, hi_e = _dec_exp_iv(Decimal("-3000000"), Decimal("-2500000"))
        self.assertEqual(lo_e, Decimal("0"))
        self.assertGreater(hi_e, Decimal("0"))

        for x_str in ["-5.0", "-1.5", "-0.25", "0.0", "0.75", "3.0"]:
            lo_c, hi_c = _dec_erfc_iv(Decimal(x_str), sqrt_pi_50)
            exact_c = mp.erfc(mp.mpf(x_str))
            self.assertLessEqual(mp.mpf(str(lo_c)), exact_c)
            self.assertLessEqual(exact_c, mp.mpf(str(hi_c)))

        cert = certify_last_penrose_k2_timelike_positivity_4d(use_cache=False)
        self.assertTrue(cert["certified"])
        self.assertGreater(float(cert["c_TL_LP_cert"]), 1.5e-6)

    def test_self_contained_uniform_total_variance_certificate(self):
        """Verify cert_thm1_flat_uniform.py reproduces Var(S_tilde) >= 3.9e-5 eps L^{3/2}."""
        from certificates import cert_thm1_flat_uniform as task1_uniform

        task1_uniform.symbolic_checks()
        task1_uniform.uniform_check()
        task1_uniform.isolated_check()


if __name__ == "__main__":
    unittest.main()
