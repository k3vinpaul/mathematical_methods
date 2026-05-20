import unittest


def linear_interpolation(x, x1, y1, x2, y2):
    """
    Perform linear interpolation.

    :param x: The point at which to interpolate.
    :param x1: The x-coordinate of the first point.
    :param y1: The y-coordinate of the first point.
    :param x2: The x-coordinate of the second point.
    :param y2: The y-coordinate of the second point.
    :return: The interpolated y value.
    """
    return y1 + ((x - x1) * (y2 - y1)) / (x2 - x1)


class TestLinearInterpolation(unittest.TestCase):
    def test_interpolation_at_known_points(self):
        self.assertEqual(linear_interpolation(1, 0, 0, 2, 2), 1)
        self.assertEqual(linear_interpolation(2, 0, 0, 2, 2), 2)

    def test_interpolation_between_points(self):
        self.assertEqual(linear_interpolation(1.5, 0, 0, 2, 2), 1.5)


if __name__ == '__main__':
    unittest.main()
