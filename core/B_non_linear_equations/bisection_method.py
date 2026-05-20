import unittest

import numpy as np


def generate_intervals(start, end, step):
    """
    Generate a list of intervals from start to end with a given step size.

    Args:
        start (float): The start value of the intervals.
        end (float): The end value of the intervals.
        step (float): The step size.

    Returns:
        list: A list of intervals.
    """
    return [(i, i + step) for i in np.arange(start, end, step)]


def filter_intervals(f, intervals):
    """
    Filter out the intervals where the function f does not change sign.

    Args:
        f (function): The function to check.
        intervals (list): The list of intervals to filter.

    Returns:
        list: A list of valid intervals for the bisection method.
    """
    return [(a, b) for a, b in intervals if f(a) * f(b) < 0]


def bisection_method(f, a, b, tol=1e-6, max_iter=100):
    """
    Implements the bisection method for finding zeros of a function.

    Args:
        f (function): The function for which to find zeros.
        a (float): The left endpoint of the interval.
        b (float): The right endpoint of the interval.
        tol (float, optional): The tolerance for the solution. Defaults to 1e-6.
        max_iter (int, optional): The maximum number of iterations. Defaults to 100.

    Returns:
        float: The zero of the function.
    """

    if f(a) * f(b) >= 0:  # Check if the function changes sign in the interval [a, b]
        raise ValueError(
            "Bisection method requires the function to change sign in the interval, choose a different interval.")

    for _ in range(max_iter):  # Start a loop that will run for a maximum of max_iter times
        c = (a + b) / 2.0  # Calculate the midpoint of the interval

        if f(a) * f(c) < 0:  # Check if the function changes sign in the interval [a, c]
            b = c  # If it does, update the right endpoint of the interval
        else:
            a = c  # If it doesn't, update the left endpoint of the interval

        if abs(b - a) < tol:  # Check if the width of the interval is less than the tolerance
            return c  # If it is, return the midpoint as the zero of the function

    # If the function has not found a zero after max_iter iterations, raise an exception
    raise Exception('Bisection method did not converge')


def generate_intervals_filter_and_bisect(f, interval_start, interval_end, interval_step, bisection_accuracy):
    """
    Generate intervals, filter them and find zeros of f1 using bisection method.
    Args:
        f (function): The function for which to find zeros.
        interval_start (float): The start value of the intervals.
        interval_end (float): The end value of the intervals.
        interval_step (float): The step size.
        bisection_accuracy (float): The tolerance for the bisection method.

    Returns:

    """
    intervals = generate_intervals(interval_start, interval_end, interval_step)
    intervals = filter_intervals(f, intervals)

    solutions_for_f1 = []
    for interval in intervals:
        solutions_for_f1.append(bisection_method(f, interval[0], interval[1], bisection_accuracy))

    return solutions_for_f1


class TestBisectionMethod(unittest.TestCase):

    def test_raises_exception_for_non_converging_function(self):
        with self.assertRaises(Exception):
            bisection_method(lambda x: x + 1, 1, 2, max_iter=10)

    def test_tolerance_affects_precision_of_result(self):
        zero_high_tol = bisection_method(lambda x: x - 1, 0, 2, tol=1e-1)
        zero_low_tol = bisection_method(lambda x: x - 1, 0, 2, tol=1e-6)
        self.assertNotEqual(zero_high_tol, zero_low_tol)

    def test_max_iterations_affects_convergence(self):
        with self.assertRaises(Exception):
            bisection_method(lambda x: x - 1, 0, 2, max_iter=1)

if __name__ == '__main__':
    unittest.main()