import unittest
import math


def relaxation_method(f, x0, tol=1e-6, max_iter=100):
    """
    Implements the relaxation method for finding zeros of a function.

    Args:
        f (function): The function for which to find zeros.
        x0 (float): The initial guess for the zero.
        tol (float, optional): The tolerance for the solution. Defaults to 1e-6.
        max_iter (int, optional): The maximum number of iterations. Defaults to 100.

    Returns:
        float: The zero of the function.
    """
    # Initialize x with the initial guess x0
    x = x0

    # Start a loop that will run for a maximum of max_iter times
    for _ in range(max_iter):
        # Calculate the new guess for the zero by applying the function f to the current guess x
        x_new = f(x)

        # Check if the absolute difference between the current guess x
        # and the new guess x_new is less than the tolerance
        if abs(x - x_new) < tol:
            # If it is, return the new guess as the zero of the function
            return x_new

        # If the function has not yet found a zero, update the current guess x with the new guess x_new
        x = x_new

    # If the function has not found a zero after max_iter iterations, raise an exception
    raise Exception('Relaxation method did not converge')


class TestRelaxationMethod(unittest.TestCase):
    def test_finds_zero_of_cosine_function(self):
        zero = relaxation_method(lambda x: math.cos(x), 1)
        self.assertAlmostEqual(zero, 0.739085133215, places=6)

    def test_raises_exception_for_non_converging_function(self):
        with self.assertRaises(Exception):
            relaxation_method(lambda x: x + 1, 1, max_iter=10)

    def test_tolerance_affects_precision_of_result(self):
        zero_high_tol = relaxation_method(lambda x: math.cos(x), 1, tol=1e-1)
        zero_low_tol = relaxation_method(lambda x: math.cos(x), 1, tol=1e-6)
        self.assertNotEqual(zero_high_tol, zero_low_tol)

    def test_max_iterations_affects_convergence(self):
        with self.assertRaises(Exception):
            relaxation_method(lambda x: math.cos(x), 1, max_iter=1)


if __name__ == '__main__':
    unittest.main()
