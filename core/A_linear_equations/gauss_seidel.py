import numpy as np
import unittest


def gauss_seidel(A, b, x, max_iterations=100):
    """
    Implements the Gauss-Seidel method for solving linear systems of equations.

    Args:
        A (numpy.ndarray): The input matrix.
        b (numpy.ndarray): The input vector.
        x (numpy.ndarray): The initial guess for the solution.
        max_iterations (int, optional): The maximum number of iterations. Defaults to 100.

    Raises:
        ValueError: If the input matrix is singular or if a diagonal element is zero.

    Returns:
        numpy.ndarray: The solution vector.
    """
    # Check if the matrix is singular
    if np.linalg.det(A) == 0:
        raise ValueError("Input matrix is singular. The system cannot be solved using the Gauss-Seidel method.")

    # Get the number of rows in the matrix
    n = len(A)

    # Start the Gauss-Seidel iterations
    for _ in range(max_iterations):
        # Create a copy of the current solution vector
        x_new = np.copy(x)

        # Iterate over each row
        for i in range(n):
            # Calculate the dot product of the i-th row and the current solution vector
            s1 = np.dot(A[i, :i], x_new[:i])
            s2 = np.dot(A[i, i + 1:], x[i + 1:])

            # Check if the diagonal element is zero
            if A[i, i] == 0:
                raise ValueError("Diagonal element is zero. The system cannot be solved using the Gauss-Seidel method.")

            # Update the i-th element of the solution vector
            x_new[i] = (b[i] - s1 - s2) / A[i, i]

        # Check if the solution has converged
        if np.allclose(x, x_new, rtol=1e-8):
            break

        # Update the solution vector
        x = x_new

    return x


def simple_usage():
    """
    A simple usage example for Gauss-Seidel method.
    """
    A = np.array([[4, -1, 1], [-1, 4, -2], [1, -2, 4]], dtype=float)
    b = np.array([12, -1, 5], dtype=float)
    x = np.zeros_like(b)
    x = gauss_seidel(A, b, x, 10000)
    print('Solution with Gauss-Seidel method: ', x)


class TestGaussSeidel(unittest.TestCase):
    def test_gauss_seidel_with_known_solution(self):
        """
        Test the Gauss-Seidel method with a known solution.
        """
        A = np.array([[4, -1, 1], [-1, 4, -2], [1, -2, 4]], dtype=float)
        b = np.array([12, -1, 5], dtype=float)
        x = np.zeros_like(b)
        expected_solution = np.array([3, 1, 1], dtype=float)
        actual_solution = gauss_seidel(A, b, x, 10000)
        np.testing.assert_allclose(actual_solution, expected_solution, rtol=1e-5)

    def test_gauss_seidel_with_zero_vector(self):
        """
        Test the Gauss-Seidel method with a zero vector.
        """
        A = np.array([[4, -1, 1], [-1, 4, -2], [1, -2, 4]], dtype=float)
        b = np.zeros_like(A[0])
        x = np.zeros_like(b)
        expected_solution = np.zeros_like(b)
        actual_solution = gauss_seidel(A, b, x, 10000)
        np.testing.assert_allclose(actual_solution, expected_solution, rtol=1e-5)

    def test_gauss_seidel_with_singular_matrix(self):
        """
        Test the Gauss-Seidel method with a singular matrix.
        """
        A = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=float)
        b = np.array([1, 2, 3], dtype=float)
        x = np.zeros_like(b)
        with self.assertRaises(ValueError):
            gauss_seidel(A, b, x, 10000)


if __name__ == '__main__':
    unittest.main()
