import numpy as np
import unittest


def monte_carlo_integration(func, a, b, num_samples=10000):
    """
    The Monte Carlo method for numerical integration.

    :param func: The function to integrate.
    :param a: The start of the integration interval.
    :param b: The end of the integration interval.
    :param num_samples: The number of random samples to generate.
    :return: The approximate integral of the function.
    """
    x = np.random.uniform(a, b, num_samples)  # Generate random x values
    y = func(x)  # Evaluate the function at these x values
    integral = (b - a) * np.mean(y)  # Calculate the integral
    return integral


class TestMonteCarloIntegration(unittest.TestCase):
    def test_monte_carlo_integration_with_constant_function(self):
        """
        Test the Monte Carlo integration with a constant function.
        """
        func = lambda x: 5
        result = monte_carlo_integration(func, 0, 10, 1000000)
        self.assertAlmostEqual(result, 50, places=1)

    def test_monte_carlo_integration_with_linear_function(self):
        """
        Test the Monte Carlo integration with a linear function.
        """
        func = lambda x: 2 * x + 1
        result = monte_carlo_integration(func, 0, 10, 1000000)
        self.assertAlmostEqual(result, 110, places=1)

    def test_monte_carlo_integration_with_quadratic_function(self):
        """
        Test the Monte Carlo integration with a quadratic function.
        """
        func = lambda x: x ** 2 + 2 * x + 1
        result = monte_carlo_integration(func, 0, 5, 10000000)
        self.assertAlmostEqual(result, 71.66, places=1)

    def test_monte_carlo_integration_with_exponential_function(self):
        """
        Test the Monte Carlo integration with an exponential function.
        """
        func = lambda x: np.exp(x)
        result = monte_carlo_integration(func, 1, 2, 1000000)
        self.assertAlmostEqual(result, np.exp(2) - np.exp(1), places=1)

    def test_monte_carlo_integration_with_sinusoidal_function(self):
        """
        Test the Monte Carlo integration with a sinusoidal function.
        """
        func = lambda x: np.sin(x)
        result = monte_carlo_integration(func, 0, np.pi, 1000000)
        self.assertAlmostEqual(result, 2, places=1)

    def test_monte_carlo_integration_with_negative_interval(self):
        """
        Test the Monte Carlo integration with a function over a negative interval.
        """
        func = lambda x: x ** 2
        result = monte_carlo_integration(func, -1, 1, 1000000)
        self.assertAlmostEqual(result, 2 / 3, places=1)


if __name__ == '__main__':
    unittest.main()
