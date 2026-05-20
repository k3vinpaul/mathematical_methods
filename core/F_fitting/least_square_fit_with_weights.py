import numpy as np
import unittest


def weighted_least_square_fit(x, y, w):
    # Convert lists to numpy arrays
    x = np.array(x)
    y = np.array(y)
    w = np.array(w)

    # Check if the input arrays are empty
    if x.size == 0 or y.size == 0 or w.size == 0:
        raise ZeroDivisionError("Input arrays are empty. Cannot perform least square fit.")

    # Check if the input arrays have the same length
    if x.size != y.size or x.size != w.size:
        raise ValueError("Input arrays must have the same length.")

    # Check if the input arrays contain any NaN values
    if np.isnan(x).any() or np.isnan(y).any() or np.isnan(w).any():
        raise TypeError("Input arrays contain NaN values. Cannot perform least square fit.")

    # Calculate the weighted sums
    W = np.sum(w)
    Wx = np.sum(w * x)
    Wy = np.sum(w * y)
    Wxx = np.sum(w * x ** 2)
    Wxy = np.sum(w * x * y)

    # Calculate the slope (m) and y-intercept (c) of the best fit line
    m = (W * Wxy - Wx * Wy) / (W * Wxx - Wx ** 2)
    c = (Wy - m * Wx) / W

    # Return the slope and y-intercept
    return m, c


class TestWeightedLeastSquareFit(unittest.TestCase):
    def test_empty_lists(self):
        with self.assertRaises(ZeroDivisionError):
            weighted_least_square_fit([], [], [])

    def test_unequal_length_lists(self):
        with self.assertRaises(ValueError):
            weighted_least_square_fit([1, 2, 3], [1, 2], [1, 2, 3])

    def test_lists_with_nan_values(self):
        with self.assertRaises(TypeError):
            weighted_least_square_fit([1, 2, np.nan], [1, 2, 3], [1, 2, 3])

    def test_weighted_least_square_fit_with_known_values(self):
        x = [1, 2, 3]
        y = [2, 3, 4]
        w = [1, 1, 1]
        m, c = weighted_least_square_fit(x, y, w)

        # Calcola i coefficienti della linea di best fit utilizzando np.polyfit
        expected_m, expected_c = np.polyfit(x, y, 1, w=w)

        # Confronta i coefficienti calcolati dalla funzione con quelli calcolati da np.polyfit
        self.assertAlmostEqual(m, expected_m, places=2)
        self.assertAlmostEqual(c, expected_c, places=2)

    def test_weighted_least_square_fit_with_known_values_and_weights(self):
        x = [1, 2, 3]
        y = [2, 3, 4]
        w = [1, 2, 3]
        m, c = weighted_least_square_fit(x, y, w)

        # Calcola i coefficienti della linea di best fit utilizzando np.polyfit
        expected_m, expected_c = np.polyfit(x, y, 1, w=w)

        # Confronta i coefficienti calcolati dalla funzione con quelli calcolati da np.polyfit
        self.assertAlmostEqual(m, expected_m, places=2)
        self.assertAlmostEqual(c, expected_c, places=2)


if __name__ == '__main__':
    unittest.main()
