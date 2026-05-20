import numpy as np
import unittest


def mean_value_integration(func, a, b, num_samples=10000):
    """
    The Mean Value method for numerical integration.

    :param func: The function to integrate.
    :param a: The start of the integration interval.
    :param b: The end of the integration interval.
    :param num_samples: The number of random samples to generate.
    :return: The approximate integral of the function.
    """
    x = np.linspace(a, b, num_samples)  # Generate x values
    midpoints = (x[:-1] + x[1:]) / 2  # Calculate midpoints
    y = func(midpoints)  # Evaluate the function at the midpoints
    integral = (b - a) / num_samples * np.sum(y)  # Calculate the integral
    return integral


class TestMeanValueIntegration(unittest.TestCase):
    def test_linear_function(self):
        """Test the integration of a linear function f(x) = x."""
        func = lambda x: x
        a, b = 0, 10
        expected_result = 50  # Exact integral of f(x) = x from 0 to 10
        result = mean_value_integration(func, a, b)
        self.assertAlmostEqual(result, expected_result, places=2)

    def test_quadratic_function(self):
        """Test the integration of a quadratic function f(x) = x^2."""
        func = lambda x: x ** 2
        a, b = 0, 3
        expected_result = 9  # Exact integral of f(x) = x^2 from 0 to 3
        result = mean_value_integration(func, a, b)
        self.assertAlmostEqual(result, expected_result, places=2)

    def test_with_different_num_samples(self):
        """Test the integration with different number of samples."""
        func = lambda x: np.sin(x)
        a, b = 0, np.pi
        expected_result = 2  # Exact integral of f(x) = sin(x) from 0 to pi
        result = mean_value_integration(func, a, b, num_samples=5000)
        self.assertAlmostEqual(result, expected_result, places=2)


if __name__ == '__main__':
    unittest.main()
