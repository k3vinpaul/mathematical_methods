import unittest

import numpy as np


def least_square_fit(x, y):
    """
        This function calculates the slope and y-intercept of the best fit line for a given set of data points using
        the least square method.

        Parameters:
        x (list): A list of x-coordinates of the data points.
        y (list): A list of y-coordinates of the data points.

        Returns:
        m (float): The slope of the best fit line.
        c (float): The y-intercept of the best fit line.

        The function works as follows:
        1. It first calculates the number of data points (n), the sum of x-coordinates (sum_x), the sum of y-coordinates
           (sum_y), the sum of squares of x-coordinates (sum_x2), and the sum of products of corresponding x and
           y coordinates (sum_xy).
        2. It then calculates the slope (m) of the best fit line using the formula:
           m = (n*sum_xy - sum_x*sum_y) / (n*sum_x2 - sum_x**2)
        3. It also calculates the y-intercept (c) of the best fit line using the formula: c = (sum_y - m*sum_x) / n
        4. Finally, it returns the slope and y-intercept.
        """

    # Check if the input lists are empty
    if len(x) == 0 or len(y) == 0:
        raise ZeroDivisionError("Input lists are empty. Cannot perform least square fit.")

    # Check if the input lists have the same length
    if len(x) != len(y):
        raise ValueError("Input lists must have the same length.")

    # Check if the input lists contain any NaN values
    if np.isnan(x).any() or np.isnan(y).any():
        raise TypeError("Input lists contain NaN values. Cannot perform least square fit.")

    # check

    # Calculate the number of data points
    n = len(x)

    # Calculate the sum of x-coordinates
    sum_x = sum(x)

    # Calculate the sum of y-coordinates
    sum_y = sum(y)

    # Calculate the sum of squares of x-coordinates
    sum_x2 = sum(i ** 2 for i in x)

    # Calculate the sum of products of corresponding x and y coordinates
    sum_xy = sum(x[i] * y[i] for i in range(n))

    # Calculate the slope (m) of the best fit line
    m = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x ** 2)

    # Calculate the y-intercept (c) of the best fit line
    c = (sum_y - m * sum_x) / n

    # Return the slope and y-intercept
    return m, c


class TestLeastSquareFit(unittest.TestCase):
    def test_least_square_fit_with_positive_slope(self):
        x = [1, 2, 3, 4, 5]
        y = [2, 3, 5, 7, 11]
        m, c = least_square_fit(x, y)
        m_lib, c_lib = np.polyfit(x, y, 1)  # Fit a line to the data using numpy's polyfit function
        self.assertAlmostEqual(m, m_lib, places=2)
        self.assertAlmostEqual(c, c_lib, places=2)

    def test_least_square_fit_with_negative_slope(self):
        x = [1, 2, 3, 4, 5]
        y = [10, 8, 6, 4, 2]
        m, c = least_square_fit(x, y)
        self.assertAlmostEqual(m, -2.0, places=2)
        self.assertAlmostEqual(c, 12.0, places=2)

    def test_least_square_fit_with_zero_slope(self):
        x = [1, 2, 3, 4, 5]
        y = [5, 5, 5, 5, 5]
        m, c = least_square_fit(x, y)
        self.assertAlmostEqual(m, 0.0, places=2)
        self.assertAlmostEqual(c, 5.0, places=2)

    def test_least_square_fit_with_single_point(self):
        x = [1]
        y = [2]
        with self.assertRaises(ZeroDivisionError):
            least_square_fit(x, y)

    def test_least_square_fit_with_no_points(self):
        x = []
        y = []
        with self.assertRaises(ZeroDivisionError):
            least_square_fit(x, y)

    def test_least_square_fit_with_nan_values(self):
        x = [1, 2, float('nan'), 4, 5]
        y = [2, 3, 5, 7, 11]
        with self.assertRaises(TypeError):
            least_square_fit(x, y)


if __name__ == '__main__':
    unittest.main()
