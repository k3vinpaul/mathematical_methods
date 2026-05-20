import numpy as np
import unittest


def newton_raphson_with_central_difference(f, x0, h=1e-6, tol=1e-6, max_iter=100):
    """
    Newton-Raphson method for root finding with numerical derivative using central difference.

    :param f: The function for which we are trying to approximate a solution f(x)=0.
    :param x0: Initial guess for the root.
    :param h: A small number for the central difference calculation.
    :param tol: The numerical tolerance for the solution.
    :param max_iter: Maximum number of iterations.
    :return: The root of the function f.
    """
    x = x0
    for _ in range(max_iter):
        fx = f(x)
        if abs(fx) < tol:
            return x
        dfx = (f(x + h) - f(x - h)) / (2 * h)  # central difference
        x = x - fx / dfx  # Newton-Raphson update

    raise RuntimeError(f"Failed to converge after {max_iter} iterations")


class TestNewtonRaphsonWithCentralDifference(unittest.TestCase):
    @staticmethod
    def function_for_testing(x):
        return x ** 2 - 4

    def test_convergence_to_root(self):
        root = newton_raphson_with_central_difference(self.function_for_testing, x0=2)
        self.assertAlmostEqual(root, 2, places=6)

    def test_convergence_to_negative_root(self):
        root = newton_raphson_with_central_difference(self.function_for_testing, x0=-3)
        self.assertAlmostEqual(root, -2, places=6)

    def test_failure_to_converge(self):
        with self.assertRaises(RuntimeError):
            newton_raphson_with_central_difference(self.function_for_testing, x0=10, max_iter=1)

    def test_tolerance_reached(self):
        root = newton_raphson_with_central_difference(self.function_for_testing, x0=2, tol=1e-1)
        self.assertAlmostEqual(root, 2, places=1)


if __name__ == '__main__':
    unittest.main()
