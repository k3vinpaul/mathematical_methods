# Importing necessary libraries
import numpy as np
import matplotlib.pyplot as plt


# This function calculates the velocity components of a point moving from p1 to p2 with a speed v
def velocity_components(p1, p2, v=2):
    # Calculate the direction vector from p1 to p2
    direction = np.array(p2) - np.array(p1)
    # Normalize the direction vector to get a unit vector
    direction_norm = direction / np.linalg.norm(direction)
    # Multiply the unit vector by the speed v to get the velocity vector
    return v * direction_norm


# This function simulates the motion of the three points A, B, and C
def integrate_motion(pA, pB, pC, v=2, t0=0, t1=1, dt=0.01):
    # Create an array of time points from t0 to t1 with a step of dt
    times = np.arange(t0, t1, dt)
    # Initialize the positions of points A, B, and C
    positions_A, positions_B, positions_C = [pA], [pB], [pC]

    # Loop over the time points
    for t in times[1:]:
        # Calculate the velocity of each point towards the next point
        vA = velocity_components(pA, pB, v)
        vB = velocity_components(pB, pC, v)
        vC = velocity_components(pC, pA, v)

        # Update the position of each point by adding the velocity times the time step
        pA = pA + dt * vA
        pB = pB + dt * vB
        pC = pC + dt * vC

        # Save the updated positions
        positions_A.append(pA)
        positions_B.append(pB)
        positions_C.append(pC)

    # Return the time points and the positions of the points at these times
    return times, positions_A, positions_B, positions_C


# Define the initial positions of the points A, B, and C
pA = np.array([0, 0])
pB = np.array([3, 0])
pC = np.array([1.5, 3 * (3 ** 0.5) / 2])

# Call the function to simulate the motion of the points
times, positions_A, positions_B, positions_C = integrate_motion(pA, pB, pC)

# Create a new figure for plotting
plt.figure(figsize=(8, 8))
# Plot the trajectory of point A
plt.plot(*zip(*positions_A), label='A')
# Plot the trajectory of point B
plt.plot(*zip(*positions_B), label='B')
# Plot the trajectory of point C
plt.plot(*zip(*positions_C), label='C')
# Add a legend to the plot
plt.legend()
# Display the plot
plt.show()
