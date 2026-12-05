"""Unit tests for sealed survival distributions and their censored NLL terms."""

import math
import unittest

from src.domain.trial.distributions import SUPPORTED, nll, validate_params
from src.domain.trial.validation import check_outcome


class ValidateParamsTest(unittest.TestCase):

    def test_supported_distributions(self):
        self.assertEqual(set(SUPPORTED), {"weibull", "exponential", "lognormal"})
        self.assertEqual(
            validate_params({"distribution": "weibull", "scale": 100.0, "shape": 2.0})["shape"],
            2.0,
        )
        self.assertEqual(
            validate_params({"distribution": "exponential", "rate": 0.01})["rate"], 0.01
        )
        lognormal = validate_params({"distribution": "lognormal", "mu": 4.5, "sigma": 0.8})
        self.assertEqual(lognormal["mu"], 4.5)

    def test_rejects_unknown_distribution_and_bad_keys(self):
        with self.assertRaises(ValueError):
            validate_params({"distribution": "gamma", "shape": 1.0})
        with self.assertRaises(ValueError):
            validate_params({"distribution": "weibull", "scale": 1.0})
        with self.assertRaises(ValueError):
            validate_params({"distribution": "weibull", "scale": 1.0, "shape": 2.0, "extra": 3})
        with self.assertRaises(ValueError):
            validate_params({"distribution": "exponential", "rate": -1.0})
        with self.assertRaises(ValueError):
            validate_params({"distribution": "lognormal", "mu": 1.0, "sigma": 0.0})
        with self.assertRaises(ValueError):
            validate_params({"distribution": "weibull", "scale": float("nan"), "shape": 2.0})

    def test_booleans_are_not_numbers(self):
        with self.assertRaises(ValueError):
            validate_params({"distribution": "exponential", "rate": True})


class NllHandCalculationTest(unittest.TestCase):

    def test_weibull_event_at_scale(self):
        params = {"distribution": "weibull", "scale": 100.0, "shape": 2.0}
        # z = 1: f(t) = (2/100) * exp(-1), so -log f = log(50) + 1
        self.assertAlmostEqual(nll(params, 100.0, 1), math.log(50.0) + 1.0, places=12)

    def test_weibull_censored_at_scale(self):
        params = {"distribution": "weibull", "scale": 100.0, "shape": 2.0}
        # S(t) = exp(-1), so -log S = 1
        self.assertAlmostEqual(nll(params, 100.0, 0), 1.0, places=12)

    def test_exponential_terms(self):
        params = {"distribution": "exponential", "rate": 0.01}
        self.assertAlmostEqual(nll(params, 50.0, 1), 0.5 - math.log(0.01), places=12)
        self.assertAlmostEqual(nll(params, 50.0, 0), 0.5, places=12)

    def test_lognormal_terms_match_normal_density_and_survival(self):
        params = {"distribution": "lognormal", "mu": 4.0, "sigma": 0.5}
        t, z = 100.0, (math.log(100.0) - 4.0) / 0.5
        expected_event = 0.5 * math.log(2 * math.pi) + math.log(0.5) + math.log(t) + 0.5 * z * z
        self.assertAlmostEqual(nll(params, t, 1), expected_event, places=12)
        # S(t) = 1 - Phi(z)
        expected_censored = -math.log(0.5 * math.erfc(z / math.sqrt(2.0)))
        self.assertAlmostEqual(nll(params, t, 0), expected_censored, places=12)

    def test_extreme_censoring_does_not_overflow(self):
        # log_hazard = 10 * log(1000) ~ 69 stays finite: hazard = z^shape = 1e30.
        weibull = {"distribution": "weibull", "scale": 1.0, "shape": 10.0}
        self.assertTrue(math.isclose(nll(weibull, 1000.0, 0), 1e30, rel_tol=1e-12))
        # log_hazard above the guard returns infinity instead of raising.
        weibull_huge = {"distribution": "weibull", "scale": 1.0, "shape": 250.0}
        self.assertEqual(nll(weibull_huge, 1000.0, 0), math.inf)
        exponential = {"distribution": "exponential", "rate": 1.0}
        self.assertEqual(nll(exponential, 1e308, 0), math.inf)
        lognormal = {"distribution": "lognormal", "mu": 0.0, "sigma": 1.0}
        self.assertTrue(math.isfinite(nll(lognormal, 1e300, 0)))

    def test_invalid_hours(self):
        params = {"distribution": "exponential", "rate": 1.0}
        for bad in (0.0, -1.0, float("inf")):
            with self.assertRaises(ValueError):
                nll(params, bad, 1)


class OutcomeValidationTest(unittest.TestCase):

    def test_clean_outcome(self):
        outcome = check_outcome({"hours": 320.5, "burr_found": 0, "burr_record": "still smooth"})
        self.assertEqual(outcome["hours"], 320.5)
        self.assertIsNone(check_outcome({"hours": 1.0, "burr_found": 1})["burr_record"])

    def test_bad_outcome(self):
        with self.assertRaises(ValueError):
            check_outcome({"hours": "soon", "burr_found": 0})
        with self.assertRaises(ValueError):
            check_outcome({"hours": 1.0, "burr_found": 2})
        with self.assertRaises(ValueError):
            check_outcome({"hours": 1.0, "burr_found": 0, "burr_record": ""})
        with self.assertRaises(ValueError):
            check_outcome({"hours": 1.0, "burr_found": 0, "unexpected": True})


if __name__ == "__main__":
    unittest.main()
