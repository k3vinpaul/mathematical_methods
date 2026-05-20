import numpy as np
import unittest


def importance_sampling_integration(func, pdf, a, b, num_samples=10000):
    """
    The Importance Sampling method for numerical integration.

    :param func: The function to integrate.
    :param pdf: The probability density function of the distribution to sample from.
    :param a: The start of the integration interval.
    :param b: The end of the integration interval.
    :param num_samples: The number of random samples to generate.
    :return: The approximate integral of the function.
    """
    x = np.random.uniform(a, b, num_samples)  # Generate random samples
    y = func(x) / pdf(x)  # Adjust each sample
    integral = np.mean(y)  # Calculate the integral
    return integral


class TestImportanceSamplingIntegration(unittest.TestCase):
    def test_importance_sampling_integration_with_constant_function(self):
        """
        Test the Importance Sampling integration with a constant function.
        """
        func = lambda x: 5
        pdf = lambda x: 1 / (10 - 0)  # Uniform distribution on [0, 10]
        result = importance_sampling_integration(func, pdf, 0, 10, 100000)
        self.assertAlmostEqual(result, 50, places=1)

    def test_importance_sampling_integration_with_linear_function(self):
        """
        Test the Importance Sampling integration with a linear function.
        """
        func = lambda x: 2 * x + 1
        pdf = lambda x: 1 / (10 - 0)  # Uniform distribution on [0, 10]
        result = importance_sampling_integration(func, pdf, 0, 10, 1000000)
        self.assertAlmostEqual(result, 110, places=0)

    def test_importance_sampling_integration_with_quadratic_function(self):
        """
        Test the Importance Sampling integration with a quadratic function.
        """
        func = lambda x: x ** 2
        pdf = lambda x: 1 / (10 - 0)  # Uniform distribution on [0, 10]
        result = importance_sampling_integration(func, pdf, 0, 10, 1000000)
        self.assertAlmostEqual(result, 333.33, places=1)


if __name__ == '__main__':
    unittest.main()
