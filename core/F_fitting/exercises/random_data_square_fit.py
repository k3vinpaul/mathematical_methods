import numpy as np
from matplotlib import pyplot as plt

from core.F_fitting.least_square_fit import least_square_fit


def data_set():
    x = np.logspace(0, 4, num=10000)  # x data
    b = -2.0
    a = 3.0
    y = 10. ** a * x ** b  # intrinsic relation y=10**a * x**b
    x = np.log10(x)
    y = np.log10(y)
    sigma = 1.
    # add gaussian noise
    y += sigma * np.random.randn(len(y))
    return x, y


def test_data_set():
    # Generate the data
    x, y = data_set()

    # Fit the data
    m, c = least_square_fit(x, y)

    # Generate y values for the fitted line
    y_fit = m * np.array(x) + c

    # Plot the original data
    plt.scatter(x, y, label='Original data')

    # Plot the fitted line
    plt.plot(x, y_fit, 'r', label='Fitted line')

    # Add labels and title
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('Least Square Fit')

    # Add a legend
    plt.legend()
    plt.show()
