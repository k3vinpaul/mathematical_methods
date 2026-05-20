import numpy as np
import unittest


def divide_row(A, b, i):
    """
    Normalize the current row by dividing it by the coefficient of the first non-zero element.

    This function takes as input a matrix A, a vector b, and an index i.
    It divides the i-th row of the matrix A and the i-th element of the vector b by the coefficient A[i][i].
    This step is crucial to normalize the row, so that its first non-zero element becomes 1.

    Args:
        A (list): The input matrix.
        b (list): The input vector.
        i (int): The index of the current row.

    Returns:
        tuple: The modified matrix A and vector b.
    """
    divisor = A[i][i]  # Get the coefficient of the first non-zero element
    if divisor == 0:
        raise ValueError("Matrix is singular.")
    A[i] = [element / divisor for element in A[i]]  # Divide each element of the row by the coefficient
    b[i] = b[i] / divisor  # Divide the i-th element of vector b by the coefficient
    return A, b  # Return the modified matrix A and vector b


def subtract_rows(A, b, i):
    """
    Subtract the current row (multiplied by an appropriate factor) from all rows below it.

    This function takes as input a matrix A, a vector b, and an index i.
    It subtracts the i-th row (multiplied by an appropriate factor) from all rows below it in the matrix A.
    This step is crucial to eliminate all coefficients below A[i][i], making them 0.

    Args:
        A (list): The input matrix.
        b (list): The input vector.
        i (int): The index of the current row.

    Returns:
        tuple: The modified matrix A and vector b.
    """
    n = len(A)  # Get the number of rows in matrix A
    for k in range(i + 1, n):  # Iterate over each row below the current one
        factor = A[k][i]  # Calculate the factor to multiply the current row
        for j in range(i, n):  # Iterate over each element in the current row
            A[k][j] -= factor * A[i][j]  # Subtract the factor times the current row from the row below
        b[k] -= factor * b[i]  # Do the same for vector b
    return A, b  # Return the modified matrix A and vector b


def gauss_elimination_simple(A, b):
    """
    Implements the Gauss elimination method.

    This function takes as input a matrix A and a vector b and returns the matrix A transformed into an upper triangular
    matrix and the modified vector b. It uses the two previous functions to normalize each row and subtract subsequent rows.

    Args:
        A (list): The input matrix.
        b (list): The input vector.

    Returns:
        tuple: The matrix A transformed into an upper triangular matrix and the modified vector b.
    """
    n = len(A)  # Get the number of rows in matrix A
    for i in range(n):  # Iterate over each row
        A, b = divide_row(A, b, i)  # Normalize the current row
        A, b = subtract_rows(A, b, i)  # Subtract the current row from all rows below it
    return A, b  # Return the transformed matrix A and vector b


def back_substitution(A, b):
    """
    Performs back substitution to solve the system of equations.

    This function takes as input an upper triangular matrix A and a vector b.
    It solves the system of equations by back substitution, starting from the last row and moving upwards.

    Args:
        A (list): The input upper triangular matrix.
        b (list): The input vector.

    Returns:
        list: The solution vector x.
    """
    n = len(A)  # Get the number of rows in matrix A
    x = np.zeros(n)  # Initialize the solution vector with zeros
    x[n - 1] = b[n - 1] / A[n - 1][n - 1]  # Calculate the last element of the solution vector

    # Iterate over each row in reverse order
    for i in range(n - 2, -1, -1):
        # Calculate the sum of the current row times the known x values
        sum_j = sum(A[i][j] * x[j] for j in range(i + 1, n))
        # Subtract the sum from b and divide by the diagonal element to find the current x value
        x[i] = (b[i] - sum_j) / A[i][i]

    return x  # Return the solution vector


def simple_usage():
    """
    A simple usage example for Gauss elimination method.
    """
    A = np.array([[2, 1, 4, 1], [3, 4, -1, -1], [1, -4, 1, 5], [2, -2, 1, 3]], dtype=float)
    b = np.array([-4, 3, 9, 7], dtype=float)
    A, b = gauss_elimination_simple(A, b)
    x = back_substitution(A, b)
    print('Solution with standard gauss elimination: ', x)


class TestGaussElimination(unittest.TestCase):
    def test_gauss_elimination_with_known_solution(self):
        A = np.array([[2, 1, 4, 1], [3, 4, -1, -1], [1, -4, 1, 5], [2, -2, 1, 3]], dtype=float)
        b = np.array([-4, 3, 9, 7], dtype=float)
        A, b = gauss_elimination_simple(A, b)
        x = back_substitution(A, b)
        expected_solution = np.array([2, -1, -2, 1], dtype=float)
        np.testing.assert_allclose(x, expected_solution, rtol=1e-5)

    def test_gauss_elimination_with_zero_vector(self):
        A = np.array([[2, 1, 4, 1], [3, 4, -1, -1], [1, -4, 1, 5], [2, -2, 1, 3]], dtype=float)
        b = np.zeros_like(A[0])
        A, b = gauss_elimination_simple(A, b)
        x = back_substitution(A, b)
        expected_solution = np.zeros_like(b)
        np.testing.assert_allclose(x, expected_solution, rtol=1e-5)

    def test_gauss_elimination_with_singular_matrix(self):
        A = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=float)
        b = np.array([1, 2, 3], dtype=float)
        with self.assertRaises(ValueError):
            A, b = gauss_elimination_simple(A, b)
            x = back_substitution(A, b)


if __name__ == '__main__':
    unittest.main()
