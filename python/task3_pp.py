import numpy as np
import matplotlib.pyplot as plt

# parameters
a, b = 1.62, 0.56
p_1 = (50/103, 28/103)
p_2 = (-50/59, -28/59)
iterations = 100000
# initial conditions
x0, y0 = 0.1, 0.1

def lozi_map(x, y, a, b):
    x_new = 1 - a*abs(x) + y
    y_new = b*x
    return x_new, y_new

def generate_lozi_trajectory(x0, y0, a, b, iterations):
    x = np.zeros(iterations + 1)
    y = np.zeros(iterations + 1)
    x[0], y[0] = x0, y0
    for i in range(iterations):
        x[i+1], y[i+1] = lozi_map(x[i], y[i], a, b)
    return x, y


# phase portrait
plt.figure(figsize=(7, 7))

x_traj, y_traj = generate_lozi_trajectory(x0, y0, a, b, iterations)
plt.scatter(x_traj, y_traj, s=5, color='black')


plt.scatter(p_1[0], p_1[1], color='red', 
            s=50)
plt.scatter(p_2[0], p_2[1], color='red', 
            s=50)

plt.xlabel('$x_1$', fontsize=16)
plt.ylabel('$x_2$', fontsize=16)
plt.grid(True)

plt.show()