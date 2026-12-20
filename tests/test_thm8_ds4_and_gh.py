"""Regression tests for dS_4 past lightcone, general 4D GH diamond, and lam_a=9.5 LambdaCDM/CLT."""

import unittest
import mpmath as mp
from certificates import cert_thm7_curved_clt as thm7
from certificates import cert_thm8_ds4_and_gh_bounds as thm8


class TestCurvedBoundsAndCLT(unittest.TestCase):
    def test_monotone_lemma_exact(self):
        thm8.certify_monotone_lemma()

    def test_ds4_past_lightcone(self):
        res = thm8.certify_ds4_past_lightcone()
        self.assertGreater(res["c_ds_lb"], mp.mpf("8.4269e-12"))
        self.assertLess(res["Lam0_ds_ub"], mp.mpf("5.66e12"))

    def test_general_gh_diamond(self):
        res = thm8.certify_general_gh_diamond()
        self.assertGreater(res["c_GH_lb"], mp.mpf("7.243e-9"))
        self.assertLess(res["Lam0_GH_ub"], mp.mpf("3.45e8"))
        self.assertLess(res["KF_tau0_sq_ub"], mp.mpf("5.4e-5"))

    def test_anisotropic_weyl_diagnostic(self):
        max_op = thm8.diagnostic_anisotropic_weyl_boost()
        self.assertLess(max_op, 1e-4)

    def test_lcdm_lam95_and_clt(self):
        c_var = thm7.variance()
        self.assertGreater(c_var.a, mp.mpf("4.36e-10"))
        _, _, _, _, dW, dK = thm7.clt(True, True, c_var.a)
        self.assertLess(dW.b, mp.mpf("9.44e-5"))
        self.assertLess(dK.b, mp.mpf("0.00868"))


if __name__ == "__main__":
    unittest.main()
