import unittest


def divided_differences(points):
    """
    Calculate the divided differences for the given points.

    :param points: A list of (x, y) tuples representing the points.
    :return: A list of divided differences.
    """
    n = len(points)  # Get the number of points
    dd = [0] * n  # Initialize a list of zeros with length equal to the number of points
    for i in range(n):  # For each point
        dd[i] = points[i][1]  # Set the i-th divided difference to the y-coordinate of the i-th point
    for i in range(1, n):  # For each point, starting from the second one
        for j in range(n - 1, i - 1,
                       -1):  # For each point, starting from the last one and going backwards to the i-th one
            # Update the j-th divided difference based on the previous and current divided differences and x-coordinates
            dd[j] = (dd[j] - dd[j - 1]) / (points[j][0] - points[j - i][0])
    return dd  # Return the list of divided differences


def generate_newton_polynomial(points) -> float or None:
    """
    Generate the Newton interpolating polynomial.

    :param points: A list of (x, y) tuples representing the points.
    :return: A function representing the Newton interpolating polynomial.
    """

    if not points:  # Check if the list of points is empty
        return None  # If it is, return None

    dd = divided_differences(points)  # Calculate the divided differences for the points

    def newton_polynomial(x):
        """
        Evaluate the Newton interpolating polynomial at a specific point.

        :param x: The point at which to evaluate the polynomial.
        :return: The value of the polynomial at x.
        """
        n = len(points)  # Get the number of points
        total = dd[0]  # Initialize the total to the first divided difference
        temp = 1  # Initialize a temporary variable to 1
        for i in range(1, n):  # For each point, starting from the second one
            temp *= (x - points[i - 1][
                0])  # Update the temporary variable based on the x-coordinate of the previous point
            total += dd[
                         i] * temp  # Add the product of the i-th divided difference and the temporary variable to the total
        return total  # Return the total, which is the value of the Newton interpolating polynomial at x

    return newton_polynomial  # Return the Newton interpolating polynomial as a function


class TestNewtonInterpolation(unittest.TestCase):
    def test_interpolation_at_known_points(self):
        points = [(0, 0), (1, 1), (2, 4), (3, 9)]
        polynomial = generate_newton_polynomial(points)
        self.assertEqual(polynomial(1), 1)
        self.assertEqual(polynomial(2), 4)

    def test_interpolation_between_points(self):
        points = [(0, 0), (1, 1), (2, 4), (3, 9)]
        polynomial = generate_newton_polynomial(points)
        self.assertAlmostEqual(polynomial(1.5), 2.25)

    def test_interpolation_outside_points(self):
        points = [(0, 0), (1, 1), (2, 4), (3, 9)]
        polynomial = generate_newton_polynomial(points)
        self.assertAlmostEqual(polynomial(-1), 1)

    def test_interpolation_with_single_point(self):
        points = [(2, 4)]
        polynomial = generate_newton_polynomial(points)
        self.assertEqual(polynomial(2), 4)

    def test_interpolation_with_no_points(self):
        points = []
        polynomial = generate_newton_polynomial(points)
        self.assertIsNone(polynomial)


# il main
if __name__ == '__main__':
    unittest.main()
