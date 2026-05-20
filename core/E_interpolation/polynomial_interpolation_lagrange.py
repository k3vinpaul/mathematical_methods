import unittest


def lagrange_interpolation(x, points) -> float or None:
    """
    Perform Lagrange interpolation.

    :param x: The point at which to interpolate.
    :param points: A list of (x, y) tuples representing the points.

    :return: The interpolated y value.
    """

    if not points:  # Check if the list of points is empty
        return None  # If it is, return None

    total = 0  # Initialize the total sum to 0
    n = len(points)  # Get the number of points

    # Loop over each point
    for i in range(n):
        xi, yi = points[i]  # Get the x and y coordinates of the current point

        # Define the Lagrange basis polynomial for the current point
        def g(i, n):
            tot_mul = 1  # Initialize the product to 1
            # Loop over each point again
            for j in range(n):
                if i != j:  # If the current point is not the same as the outer point
                    xj, yj = points[j]  # Get the x and y coordinates of the current point
                    # Update the product with the term (x - xj) / (xi - xj)
                    # This term is part of the Lagrange basis polynomial
                    tot_mul *= (x - xj) / (xi - xj)
            return tot_mul  # Return the product, which is the Lagrange basis polynomial for the current point

        # Add the product of the y coordinate and the Lagrange basis polynomial to the total
        # This is one term of the Lagrange interpolating polynomial
        total += yi * g(i, n)

    # Return the total sum, which is the value of the Lagrange interpolating polynomial at x
    return total


def generate_lagrange_polynomial(points) -> callable or None:
    """
    Generate the Lagrange interpolating polynomial.

    :param points: A list of (x, y) tuples representing the points.
    :return: A function representing the Lagrange interpolating polynomial.
    """

    if not points:  # Check if the list of points is empty
        return None  # If it is, return None

    def lagrange_polynomial(x):
        total = 0  # Initialize the total sum to 0
        n = len(points)  # Get the number of points

        # Loop over each point
        for i in range(n):
            xi, yi = points[i]  # Get the x and y coordinates of the current point

            # Define the Lagrange basis polynomial for the current point
            def g(i, n):
                tot_mul = 1  # Initialize the product to 1
                # Loop over each point again
                for j in range(n):
                    if i != j:  # If the current point is not the same as the outer point
                        xj, yj = points[j]  # Get the x and y coordinates of the current point
                        # Update the product with the term (x - xj) / (xi - xj)
                        # This term is part of the Lagrange basis polynomial
                        tot_mul *= (x - xj) / (xi - xj)
                return tot_mul  # Return the product, which is the Lagrange basis polynomial for the current point

            # Add the product of the y coordinate and the Lagrange basis polynomial to the total
            # This is one term of the Lagrange interpolating polynomial
            total += yi * g(i, n)

        # Return the total sum, which is the value of the Lagrange interpolating polynomial at x
        return total

    return lagrange_polynomial


class TestLagrangeInterpolation(unittest.TestCase):
    def test_interpolation_at_known_points(self):
        points = [(0, 0), (1, 1), (2, 4), (3, 9)]
        polynomial = generate_lagrange_polynomial(points)
        self.assertEqual(polynomial(1), 1)
        self.assertEqual(polynomial(2), 4)

    def test_interpolation_between_points(self):
        points = [(0, 0), (1, 1), (2, 4), (3, 9)]
        polynomial = generate_lagrange_polynomial(points)
        self.assertAlmostEqual(polynomial(1.5), 2.25)

    def test_interpolation_outside_points(self):
        points = [(0, 0), (1, 1), (2, 4), (3, 9)]
        polynomial = generate_lagrange_polynomial(points)
        self.assertAlmostEqual(polynomial(-1), 1)

    def test_interpolation_with_single_point(self):
        points = [(2, 4)]
        polynomial = generate_lagrange_polynomial(points)
        self.assertEqual(polynomial(2), 4)

    def test_interpolation_with_no_points(self):
        points = []
        polynomial = generate_lagrange_polynomial(points)
        self.assertIsNone(polynomial)


if __name__ == '__main__':
    unittest.main()
