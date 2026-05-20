import unittest
import numpy as np


def newton_raphson_method(func, derivative, initial_guess, tolerance=1e-7, max_iterations=100):
    """
    The Newton-Raphson method for finding the roots of a function.

    :param func: The function for which we are trying to find the roots.
    :param derivative: The derivative of the function.
    :param initial_guess: An initial guess for the root.
    :param tolerance: The tolerance for the root approximation. Default is 1e-7.
    :param max_iterations: The maximum number of iterations. Default is 100.
    :return: The root of the function.
    """
    current_guess = initial_guess  # Set the current guess to the initial guess

    for _ in range(max_iterations):
        # Calculate the next guess using the Newton-Raphson formula
        # x_{n+1} = x_n - f(x_n) / f'(x_n)
        next_guess = current_guess - func(current_guess) / derivative(current_guess)

        # If the absolute difference between the current guess and the next guess is less than the tolerance,
        # return the next guess
        if abs(next_guess - current_guess) < tolerance:
            return next_guess

        # Update the current guess
        current_guess = next_guess

    # If the method did not converge after max_iterations, raise an exception
    raise Exception("The Newton-Raphson method did not converge after {} iterations.".format(max_iterations))


class TestNewtonRaphsonMethod(unittest.TestCase):
    def test_newton_raphson_method(self):
        """
        Test the Newton-Raphson method with a simple quadratic function.
        """
        # Define the function and its derivative
        func = lambda x: x ** 2 - 4
        derivative = lambda x: 2 * x

        # Call the Newton-Raphson method with the function, its derivative, and an initial guess
        root = newton_raphson_method(func, derivative, initial_guess=1.0)

        # Check that the root is close to the expected root
        self.assertAlmostEqual(root, 2.0, places=7)

    def test_newton_raphson_method_with_sin(self):
        """
        Test the Newton-Raphson method with the sine function.
        """
        # Define the function and its derivative
        func = np.sin
        derivative = np.cos

        # Call the Newton-Raphson method with the function, its derivative, and an initial guess
        root = newton_raphson_method(func, derivative, initial_guess=3.0)

        # Check that the root is close to the expected root (pi)
        self.assertAlmostEqual(root, np.pi, places=7)

    def test_newton_raphson_method_with_cubic(self):
        """
        Test the Newton-Raphson method with a cubic function.
        """
        # Define the function and its derivative
        func = lambda x: x ** 3 - 2 * x ** 2 - 5  # x^3 - 2x^2 - 5
        derivative = lambda x: 3 * x ** 2 - 4 * x  # 3x^2 - 4x

        # Call the Newton-Raphson method with the function, its derivative, and an initial guess
        root = newton_raphson_method(func, derivative, initial_guess=2.0)

        # Check that the root is close to the expected root
        self.assertAlmostEqual(root, 2.690647448028613, places=7)


if __name__ == '__main__':
    unittest.main()
