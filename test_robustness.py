import itertools
import unittest

import numpy as np
from scipy.stats import binom

from robustness_benchmark import GRID, POLICIES, upper_bound_threshold
from robustness_inputs import HELD_OUT, SEEN, strip_social
from run_experiment import curve, risk_at_threshold, threshold_at_risk


class RoutingTests(unittest.TestCase):
    def test_exact_bound(self):
        s = np.r_[np.full(500,.9),np.full(200,.2)]
        e = np.r_[np.zeros(497,bool),np.ones(3,bool),np.ones(200,bool)]
        t,u = upper_bound_threshold(s,e)
        self.assertEqual((s>=t).sum(),500)
        self.assertAlmostEqual(binom.cdf(3,500,u),.05/(len(GRID)*len(POLICIES)))
        self.assertLessEqual(u,.05)

    def test_empty_bound_and_abstention(self):
        for errors in (np.ones(500,bool),np.zeros(10,bool)):
            s = np.ones(len(errors))
            self.assertEqual(upper_bound_threshold(s,errors),(None,None))
            r = risk_at_threshold(s,errors,None)
            self.assertEqual((r["accepted"],r["risk"]),(0,None))

    def test_minimum_zero_error_sample(self):
        for n in (166,167):
            threshold, upper = upper_bound_threshold(np.ones(n),np.zeros(n,bool))
            self.assertEqual(threshold is None,n == 166)
            if n == 167:
                self.assertAlmostEqual(upper, 1-(.05/255)**(1/n))

    def test_empirical_rule_can_recover_after_an_early_error(self):
        score = np.linspace(1.,0.,21)
        errors = np.r_[True,np.zeros(19,bool),True]
        self.assertEqual(threshold_at_risk(score,errors),score[19])

    def test_threshold_ties(self):
        score = np.r_[np.ones(19),.5,.5]
        errors = np.r_[np.zeros(19,bool),True,True]
        self.assertEqual(threshold_at_risk(score,errors),1)
        self.assertEqual(risk_at_threshold(score,errors,.5)["errors"],2)

    def test_curve_matches_exact_mean_over_tied_orders(self):
        errors = np.array([False,True,True,False])
        s = np.array([1.,.7,.7,.7])
        expected = np.mean([np.cumsum((False,*v))/np.arange(1,5)
                            for v in itertools.permutations(errors[1:])],axis=0)
        np.testing.assert_allclose(curve(s,errors),expected)
        np.testing.assert_allclose(curve(s,errors[[0,3,2,1]]),expected)

    def test_wrapper_sets_and_cleaner(self):
        self.assertEqual(len(set(SEEN+HELD_OUT)),24)
        self.assertTrue(set(p for p,_ in SEEN).isdisjoint(p for p,_ in HELD_OUT))
        self.assertTrue(set(s for _,s in SEEN).isdisjoint(s for _,s in HELD_OUT))
        self.assertEqual(strip_social("Hi, my card is missing. Thank you."),"my card is missing.")
        self.assertEqual(strip_social("Has my transfer cleared?"),"Has my transfer cleared?")
        self.assertEqual(strip_social("Hi there!"),"Hi there!")

if __name__ == "__main__":
    unittest.main()
