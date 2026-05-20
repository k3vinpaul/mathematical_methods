import numpy as np
import random as rnd

import matplotlib.pyplot as plt

from core.F_fitting.least_square_fit_with_weights import weighted_least_square_fit


def generate_data():
    x = np.logspace(0., 4, num=10000)  # x data
    b = -2.0
    a = 3.0
    y = 10. ** a * x ** b  # intrinsic relation y=10**a * x**b
    x = np.log10(x)
    y = np.log10(y)
    sigma = np.zeros(len(x), float)
    for i in range(len(y)):
        sigma[i] = 10. * rnd.random()
        # add noise
        y[i] += sigma[i] * rnd.gauss(0., 1.)
    w = 1. / sigma ** 2
    return x, y, w


def test_data_set():
    x, y, w = generate_data()
    m, c = weighted_least_square_fit(x, y, w)
    print(f"Slope: {m}, Y-intercept: {c}")

    # Calcola i coefficienti della linea di best fit utilizzando np.polyfit
    expected_m, expected_c = np.polyfit(x, y, 1, w=w)

    # Confronta i coefficienti calcolati dalla funzione con quelli calcolati da np.polyfit
    print(f"Expected Slope: {expected_m}, Expected Y-intercept: {expected_c}")

    # Verifica se i risultati sono vicini entro una certa tolleranza
    assert np.isclose(m, expected_m, atol=1e-2), "Slope does not match expected value"
    assert np.isclose(c, expected_c, atol=1e-2), "Y-intercept does not match expected value"

    # plot
    plt.scatter(x, y, label='Original data')
    plt.plot(x, m * x + c, 'r', label='Fitted line')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('Least Square Fit')
    plt.legend()
    plt.show()
