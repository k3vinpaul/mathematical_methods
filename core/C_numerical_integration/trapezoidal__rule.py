import unittest


def trapezoidal_rule(func, a, b, n):
    """
    The trapezoidal rule for numerical integration.

    :param func: The function to integrate.
    :param a: The start of the integration interval.
    :param b: The end of the integration interval.
    :param n: The number of trapezoids.
    :return: The approximate integral of the function.
    """
    h = (b - a) / n  # Calculate the width of each trapezoid
    s = func(a) + func(b)  # Add the first and last terms

    for i in range(1, n):  # Iterate from 1 to n-1
        s += 2 * func(a + i * h)  # Add the next term, multiplied by 2

    return h / 2 * s


class TestTrapezoidalRule(unittest.TestCase):
    def test_trapezoidal_rule_with_constant_function(self):
        """
        Test the trapezoidal rule with a constant function.
        """
        func = lambda x: 5
        result = trapezoidal_rule(func, 0, 10, 100)
        self.assertAlmostEqual(result, 50, places=7)

    def test_trapezoidal_rule_with_linear_function(self):
        """
        Test the trapezoidal rule with a linear function.
        """
        func = lambda x: 2 * x + 1
        result = trapezoidal_rule(func, 0, 10, 100)
        self.assertAlmostEqual(result, 110, places=7)

    def test_trapezoidal_rule_with_quadratic_function(self):
        """
        Test the trapezoidal rule with a quadratic function.
        """
        func = lambda x: x ** 2
        result = trapezoidal_rule(func, 0, 10, 100)
        self.assertAlmostEqual(result, 333.35, places=2)


if __name__ == '__main__':
    unittest.main()
