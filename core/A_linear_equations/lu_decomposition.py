import numpy as np
import unittest


def lu_decomposition(A):
    """
    Perform LU decomposition on the given matrix.

    This function takes as input a matrix A and decomposes it into a lower triangular matrix L and an upper
    triangular matrix U.

    Args:
        A (list): The input matrix.

    Returns:
        tuple: The lower triangular matrix L and the upper triangular matrix U.
    """
    n = len(A)  # Get the number of rows in matrix A
    L = np.zeros((n, n))  # Initialize the lower triangular matrix L with zeros
    U = np.zeros((n, n))  # Initialize the upper triangular matrix U with zeros

    for i in range(n):  # Iterate over each row
        for j in range(i, n):  # Iterate over each column from the current row to the end
            # Calculate the i-th element of the j-th row in L
            L[j][i] = A[j][i] - sum(L[j][k] * U[k][i] for k in range(i))
            if i == j:  # If we are on the diagonal
                if L[j][i] == 0:
                    raise np.linalg.LinAlgError("Matrix is singular.")
                U[i][i] = 1  # Set the diagonal element of U to 1
            else:  # If we are above the diagonal
                # Calculate the j-th element of the i-th row in U
                U[i][j] = (A[i][j] - sum(L[i][k] * U[k][j] for k in range(i))) / L[i][i]

    return L, U  # Return the lower and upper triangular matrices


def forward_substitution(L, b):
    """
    Performs forward substitution to solve the system of equations.

    This function takes as input a lower triangular matrix L and a vector b.
    It solves the system of equations by forward substitution, starting from the first row and moving downwards.

    Args:
        L (list): The input lower triangular matrix.
        b (list): The input vector.

    Returns:
        list: The intermediate solution vector y.
    """
    n = len(L)  # Get the number of rows in matrix L
    y = np.zeros(n)  # Initialize the intermediate solution vector y with zeros

    for i in range(n):  # Iterate over each row
        # Calculate the i-th element of y by subtracting the sum of the product of the i-th row of L and the
        # known y values from the i-th element of b, and dividing by the i-th diagonal element of L
        y[i] = (b[i] - sum(L[i][j] * y[j] for j in range(i))) / L[i][i]

    return y  # Return the intermediate solution vector


def back_substitution(U, y):
    """
    Performs back substitution to solve the system of equations.

    This function takes as input an upper triangular matrix U and a vector y.
    It solves the system of equations by back substitution, starting from the last row and moving upwards.

    Args:
        U (list): The input upper triangular matrix.
        y (list): The intermediate solution vector.

    Returns:
        list: The solution vector x.
    """
    n = len(U)  # Get the number of rows in matrix U
    x = np.zeros(n)  # Initialize the solution vector x with zeros

    for i in range(n - 1, -1, -1):  # Iterate over each row in reverse order
        # Calculate the i-th element of x by subtracting the sum of the product of the i-th row of U and the
        # known x values from the i-th element of y, and dividing by the i-th diagonal element of U
        x[i] = (y[i] - sum(U[i][j] * x[j] for j in range(i + 1, n))) / U[i][i]

    return x  # Return the solution vector


def solve_lu(A, b):
    """
    Solve a system of linear equations using LU decomposition.

    This function takes as input a matrix A and a vector b. It performs LU decomposition on A, then uses forward and
    back substitution to find the solution vector x.

    Args:
        A (list): The input matrix.
        b (list): The input vector.

    Returns:
        list: The solution vector x.
    """
    # Perform LU decomposition on the input matrix A
    # to find the intermediate solution vector y
    L, U = lu_decomposition(A)
    y = forward_substitution(L, b)

    # Perform back substitution on the upper triangular matrix U and the intermediate solution vector y
    # to find the solution vector x
    x = back_substitution(U, y)
    return x  # Return the solution vector


def simple_usage():
    """
    A simple usage example for LU decomposition.
    """
    A = np.array([[2, 1, 4, 1], [3, 4, -1, -1], [1, -4, 1, 5], [2, -2, 1, 3]], dtype=float)
    b = np.array([-4, 3, 9, 7], dtype=float)
    x = solve_lu(A, b)
    print('Solution with lu decomposition: ', x)


class TestLuDecomposition(unittest.TestCase):
    def test_lu_decomposition_with_known_solution(self):
        A = np.array([[2, 1, 4, 1], [3, 4, -1, -1], [1, -4, 1, 5], [2, -2, 1, 3]], dtype=float)
        b = np.array([-4, 3, 9, 7], dtype=float)
        x = solve_lu(A, b)
        expected_solution = np.array([2, -1, -2, 1], dtype=float)
        np.testing.assert_allclose(x, expected_solution, rtol=1e-5)

    def test_lu_decomposition_with_zero_vector(self):
        A = np.array([[2, 1, 4, 1], [3, 4, -1, -1], [1, -4, 1, 5], [2, -2, 1, 3]], dtype=float)
        b = np.zeros_like(A[0])
        x = solve_lu(A, b)
        expected_solution = np.zeros_like(b)
        np.testing.assert_allclose(x, expected_solution, rtol=1e-5)

    def test_lu_decomposition_with_singular_matrix(self):
        A = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=float)
        b = np.array([1, 2, 3], dtype=float)
        with self.assertRaises(np.linalg.LinAlgError):
            x = solve_lu(A, b)


if __name__ == '__main__':
    unittest.main()
