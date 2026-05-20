import numpy as np

from core.linear_equations.gauss_elimination import *

# matrix derived from following equations:

# 4x1 - x2 - x3 - x4 = 5
# -x1 + 3x2 - x4 = 0
# -x1 - x2 + 3x3 - x4 = 5
# -x1 - x2 - x3 + 4x4 = 0

A = np.array(
    [
        [4, -1, -1, -1],
        [-1, +3, 0, -1],
        [-1, 0, +3, -1],
        [-1, -1, -1, 4]
    ], dtype=float)

b = np.array([5, 0, 5, 0], dtype=float)

A, b = gauss_elimination_simple(A, b)

x = back_substitution(A, b)

print('Solution with Gauss elimination: ', x)
