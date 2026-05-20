# core/basics.py
"""
========================================================================================================================
GENERAL NOTES, regarding the so-called "fish convention" for writing mathematical expressions
========================================================================================================================
0.
The multiplication between two variables will be implicit, i.e. we will write:
xy
instead of:
x * y


1.
The functions in formulas will be written in the following way:
F(x)
where:
    F is the function (note that the function name is capitalized)
    x is the argument of the function


2.
We will write the powers in the following way:
x^(y)
where:
    x is the base
    y is the exponent
If the power is a fraction, we will write it in the following way:
x^(y/z)
where:
    x is the base
    y is the numerator of the exponent
    z is the denominator of the exponent
If the power is a negative number, we will write it in the following way:
x^(-y)
where:
    x is the base
    y is the exponent
In short, the exponent is always written between parentheses, even if it is an integer number.


3.
We will write integrals in the following way:
∫ [_a ^b] (F(x))
where:
    a is the lower limit of the integral
    b is the upper limit of the integral
    F(x) is the integrand


4.
We will write derivatives in the following way:
dF(x)/dx
where:
    F(x) is the function to be differentiated
    x is the argument of the function



========================================================================================================================
"""
import numpy as np
import scipy

"""
=================================================
Print function 
"""


def hey():
    print("hey")


"""
========================================================================================================================
Some examples of data types
"""


def data_type_examples():
    # explicitly declare and assign integer value to variabile x
    x: int = 1

    # example of complex number (real + imaginary)
    y: complex = 1 + 2j

    # example of string with console input
    result: str = input("Insert a string: ")
    print(result)

    # example of rounding, takes only the integer part
    rounded: int = 111 // 110
    print(rounded)

    # example of power
    powered: int = 2 ** 3
    print(powered)

    # example of module
    module: int = 10 % 3
    print(module)


"""
========================================================================================================================
Use what you learned to calculate the distance covered in a (user provided) 
time t by a ball falling from a tower of (user provided) height h.
Furthermore, calculate at what time t2 the ball reaches the ground (the
gravity constant g = 9.81 m s^(−2)), and print the result.
"""


def calculate_time_of_fall(height_of_fall_in_meters: float) -> float:
    # calculate the time of fall
    time_of_fall_in_seconds: float = np.sqrt(2 * height_of_fall_in_meters / 9.81)
    return time_of_fall_in_seconds


"""
========================================================================================================================
Let us now consider the following much more complex example. We want
to define and use a function that calculates the lookback time, i.e. (in a ΛCDM
cosmology where the curvature parameter ΩK = 0):
where H0 is the Hubble constant, ΩM and ΩΛ are the density parameter of
(baryonic+dark) matter and the effective density parameter of dark energy,
respectively, according to the ΛCDM model. The lookback time represents
the time elapsed from now to redshift z (that is lookback time corresponding
to present time is 0, while lookback time corresponding to redshift z = 1 is
approximately 8 Gyr ago).

from scipy.integrate we called the function quad that integrates functions numerically. In particular, 
quad uses a technique from the Fortran library QUADPACK, which consists in a Clenshaw-Curtis method which
uses Chebyshev moments (see e.g. https://en.wikipedia.org/wiki/Clenshaw-Curtis_quadrature);


typical use of lookback_time or lookback_time_lambda function: 

# calculate lookback time given redshift
redshift: float = 1.0
lookback_time: float = basics.lookback_time(redshift, 0.3)
# print the result pretty
print("The lookback time at redshift {0} is {1} Gyr".format(redshift, lookback_time))
"""


def integrand(x: float) -> float:
    # integrand is the function I want to integrate
    omega_m: float = 0.2726  # omega matter
    omega_l: float = 0.7274  # omega lambda
    f: float = 1. / ((1. + x) * (omega_m * (1. + x) ** 3. + omega_l) ** 0.5)
    return f


def lookback_time(z: float, error_threshold: float) -> float:
    # This function takes 2 arguments:
    # 1. z, which is the redshift
    # 2. error_threshold, which is the error threshold for the integration

    h0: float = 67.2  # hubble constant in km/s/Mpc
    convert: float = 1e5 / 3.086e24 * 3.1536e7 * 1e9  # converts from km/s/Mpc to Gyr
    ltime = scipy.integrate.quad(integrand, 0.0, z)  # ltime is an array of 2 elements.
    look: float = ltime[0]  # ltime[0]= result of integral
    # check for errors
    if ltime[1] > error_threshold:
        print("Warning: integration error is larger than error_threshold")
    look /= (h0 * convert)  # lookback time at redshift z in co-moving framework
    return look


def lookback_time_lambda(z: float, error_threshold: float) -> float:
    # This function takes 2 arguments:
    # 1. z, which is the redshift
    # 2. error_threshold, which is the error threshold for the integration

    h0: float = 67.2  # Hubble constant in km/s/Mpc
    convert: float = 1e5 / 3.086e24 * 3.1536e7 * 1e9  # converts from km/s/Mpc to Gyr

    omega_m: float = 0.2726  # omega matter, parameter from cosmology
    omega_l: float = 0.7274  # omega lambda, parameter from cosmology
    # integrand is the function I want to integrate, this time is in lambda form
    integrand_lambda = lambda x: 1. / ((1. + x) * (omega_m * (1. + x) ** 3. + omega_l) ** 0.5)
    ltime = scipy.integrate.quad(integrand_lambda, 0.0, z)  # ltime is an array of 2 elements.
    look = ltime[0]  # ltime[0]= result of integral

    # check for errors
    if ltime[1] > error_threshold:
        print("Warning: integration error is larger than error_threshold")

    look /= (h0 * convert)  # lookback time at redshift z in co-moving framework
    return look


"""
========================================================================================================================
Write a python script to calculate the co-moving distance and the luminosity distance given the redshift. Use scipy.integrate.quad for the
integration (as in the previous example).
Suggestion: the expression of the co-moving distance (if ΩK = 0) written in fish convention is the following:
Dc(z) = c/H0 ∫ [_0 ^z] (dz'/E(z')), where E(z) = (ΩM (1 + z)^3 + ΩΛ)^(1/2)

The expression of the luminosity distance (if ΩK = 0) is the following:
Dl(z) = (1 + z) Dc(z)


typical use of comoving_distance or luminosity_distance function:

# calculate comoving distance given redshift
redshift: float = 1.0
comoving_distance_value: float = basics.comoving_distance(redshift, 0.3)
# print the result pretty
print("The comoving distance at redshift {0} is {1} Mpc".format(redshift, comoving_distance_value))

# calculate luminosity distance given redshift
redshift: float = 1.0
luminosity_distance_value: float = basics.luminosity_distance(redshift, 0.3)
# print the result pretty
print("The luminosity distance at redshift {0} is {1} Mpc".format(redshift, luminosity_distance_value))
"""


def integrand_co_moving_distance(x: float) -> float:
    # integrand is the function I want to integrate
    omega_m: float = 0.2726  # omega matter
    omega_l: float = 0.7274  # omega lambda
    f: float = 1. / ((omega_m * (1. + x) ** 3. + omega_l) ** 0.5)
    return f


def comoving_distance(z: float, error_threshold: float) -> float:
    # This function takes 2 arguments:
    # 1. z, which is the redshift
    # 2. error_threshold, which is the error threshold for the integration

    c: float = 299792.458  # speed of light in km/s
    h0: float = 67.2  # hubble constant in km/s/Mpc

    ltime = scipy.integrate.quad(integrand_co_moving_distance, 0.0, z)  # ltime is an array of 2 elements.
    look: float = ltime[0]  # ltime[0]= result of integral

    # check for errors
    if ltime[1] > error_threshold:
        print("Warning: integration error is larger than error_threshold")

    look *= (c / h0)  # comoving distance at redshift z in co-moving framework
    return look


def luminosity_distance(z: float, error_threshold: float) -> float:
    # This function takes 2 arguments:
    # 1. z, which is the redshift
    # 2. error_threshold, which is the error threshold for the integration

    # sue comoving_distance function to calculate the luminosity distance
    comoving_distance_value: float = comoving_distance(z, error_threshold)
    luminosity_distance_value: float = (1. + z) * comoving_distance_value
    return luminosity_distance_value


"""
========================================================================================================================
Reading and writing files
"""


def reading_file_examples():
    filename = "mass_evol.txt"  # input the filename as a string
    time, m, m_he, m_co = np.genfromtxt(filename, dtype="float", comments="#", usecols=(0, 1, 3, 5), unpack=True)
    print(time)
    print(m)
    print(m_he)
    print(m_co)
