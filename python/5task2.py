import numpy as np
import matplotlib.pyplot as plt

# parameters
a, b = 1.4, 0.3
iterations = 3000
# initial conditions
x0, y0 = 0.1, 0.1

def henon_map(x, y, a, b):
    x_new = a - x**2 + b * y
    y_new = x
    return x_new, y_new

def henon_equilibrium(a,b):
    D = np.sqrt((b-1)**2 + 4 * a)
    eq_1 = ((b - 1 + D)/2, (b - 1 + D)/2)
    eq_2 = ((b - 1 - D)/2, (b - 1 - D)/2)
    return eq_1, eq_2

def generate_henon_trajectory(x0, y0, a, b, iterations):
    x = np.zeros(iterations + 1)
    y = np.zeros(iterations + 1)
    x[0], y[0] = x0, y0
    for i in range(iterations):
        x[i+1], y[i+1] = henon_map(x[i], y[i], a, b)
    return x, y


# phase portrait
plt.figure(figsize=(6, 6))

x_traj, y_traj = generate_henon_trajectory(x0, y0, a, b, iterations)
plt.scatter(x_traj, y_traj, s=7, color='black')

eq_1, eq_2 = henon_equilibrium(a,b)
plt.scatter(eq_1[0], eq_1[1], color='red', 
            s=50)
plt.scatter(eq_2[0], eq_2[1], color='red', 
            s=50)

plt.xlabel('$x_1$', fontsize=16)
plt.ylabel('$x_2$', fontsize=16)
plt.grid(True)

plt.show()