"""Run with the same Python environment as linearspan-bench --scipy."""

from fractions import Fraction
from importlib.util import find_spec
import unittest

if find_spec("numpy") is None or find_spec("scipy") is None:
    raise unittest.SkipTest("requires the --scipy oracle environment")

if __package__:
    from . import scipy_oracles as oracle
else:
    import scipy_oracles as oracle


class FilipTests(unittest.TestCase):
    def test_coefficient_tolerance_uses_every_coordinate_and_exact_boundary(self):
        step = Fraction(1, 10**12)
        reference = [0, -1, Fraction(1, 1000)]
        oracle.require_digits("fit", [0, -1-step, (1-step)/1000], reference, 12)
        with self.assertRaisesRegex(ArithmeticError, "coefficient 2"):
            oracle.require_digits("fit", [0, -1, (1+step+step**2)/1000], reference, 12)
        with self.assertRaisesRegex(ArithmeticError, "coefficient 0"):
            oracle.require_digits("fit", [step, *reference[1:]], reference, 12)
        with self.assertRaises(ValueError):
            oracle.require_digits("fit", reference[:-1], reference, 12)

    def test_exact_fit_with_nonzero_residual(self):
        # [1, -2, 1] is orthogonal to both columns.
        x = [[Fraction(1), Fraction(i)] for i in range(3)]
        y = [Fraction(i, 3) + e for i, e in enumerate([1, -2, 1])]
        self.assertEqual(oracle.exact_fit(x, y), [0, Fraction(1, 3)])
        with self.assertRaises(ArithmeticError):
            oracle.exact_fit([x[0]] * 3, y)

    def test_centered_polynomial_identity(self):
        mean, sd = Fraction(-11, 2), Fraction(7, 4)
        beta = [Fraction(1, j + 1) for j in range(11)]
        raw = oracle.uncenter(beta, mean, sd)
        for x in range(-10, 1):
            z = (x - mean) / sd
            self.assertEqual(
                sum(c * x**j for j, c in enumerate(raw)),
                sum(c * z**j for j, c in enumerate(beta)),
            )
        with self.assertRaises(ValueError):
            oracle.uncenter(beta, mean, 0)

    def test_lre_uses_exact_differences(self):
        ref = [Fraction(1), Fraction(-3)]
        beta = [1 + Fraction(1, 10**20), -3 + Fraction(3, 10**18)]
        self.assertEqual(oracle.min_lre(beta, ref), 18)
        self.assertEqual(oracle.min_lre(ref, ref), float("inf"))
