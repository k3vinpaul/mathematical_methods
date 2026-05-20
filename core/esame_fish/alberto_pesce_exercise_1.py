# Importing necessary libraries
import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate

# Defining constants
a = 0.6
N = 10 ** 5


# 1. Function to generate samples using inverse transform sampling
def inverse_transform_sampling(a, N):
    # Generate N random numbers from a uniform distribution
    u = np.random.uniform(0, 1, N)
    # Apply the inverse transform method to the random numbers
    x = -np.log(1 - u) / a
    return x


# 2. Generate N samples from the exponential distribution
samples = inverse_transform_sampling(a, N)

# Plot histogram of the generated samples and the original exponential distribution
plt.hist(samples, bins=50, density=True, alpha=0.5, label='Sampled values')
x = np.linspace(0, np.max(samples), 1000)
y = a * np.exp(-a * x)
plt.plot(x, y, label='Exponential Distribution p(x)')
plt.title('Histogram and Original Distribution')
plt.xlabel('x')
plt.ylabel('Density')
plt.legend()
plt.show()


# 3. Define the integrand function
def integrand(x):
    return 1 / (x ** 2 + np.cos(x) ** 2)


# Plot the integrand function and the exponential function
x = np.linspace(0, np.pi, 1000)
y = integrand(x)
plt.plot(x, y, label='Integrand Function')
y = np.exp(-a * x)
plt.plot(x, y, label='Exponential Function e^-ax')
plt.title('Integrand and Exponential Function')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.show()


# 4. Function to calculate integral using importance sampling
def importance_sampling(a, N):
    # Sample from the exponential distribution
    samples = inverse_transform_sampling(a, N)
    # Calculate the weights for the samples using the importance sampling method
    weights = integrand(samples) / (a * np.exp(-a * samples))
    return np.mean(weights)


# Calculate the integral using importance sampling
integral_importance_sampling = importance_sampling(a, N)

# 5. Calculate the integral using Simpson's rule
integral_simpson = integrate.simpson(integrand(x), x)

# Normalize both results to pi, to compare with the exact value
integral_importance_sampling_normalized = integral_importance_sampling / np.pi
integral_simpson_normalized = integral_simpson / np.pi

# Print the results
print(f"Integral (importance sampling): {integral_importance_sampling_normalized}")
print(f"Integral (Simpson's rule): {integral_simpson_normalized}")

# Check if the results are close to ea
if np.isclose(integral_importance_sampling_normalized, integral_simpson_normalized, atol=0.1):
    # Print success message
    print("The results are close to each other within 10%!")

# SUGGESTION: iterate importance sampling 100 times to see values oscillate

for i in range(100):
    integral_importance_sampling = importance_sampling(a, N) / np.pi
    print(f"Integral (importance sampling): {integral_importance_sampling}")
