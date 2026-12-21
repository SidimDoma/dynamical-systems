import numpy as np
import matplotlib.pyplot as plt

def F(theta, p):
    return 0.5 * p**2 - np.cos(theta) - 0.5 * theta + np.sqrt(3)/2 + np.pi/12


theta = np.linspace(-2 * np.pi, 2 * np.pi, 600)
p = np.linspace(-4, 4, 600)
theta_grid, p_grid = np.meshgrid(theta, p)

F_values = F(theta_grid, p_grid)


specific_value_1 = F(5 * np.pi / 6, 0)
specific_value_2 = F(5 * np.pi / 6 - 2*np.pi,0)
F_values
plt.figure(figsize=(10, 6))
contour = plt.contour(theta_grid, p_grid, F_values, 
                      levels=np.array(sorted(list(np.linspace(np.min(F_values), np.max(F_values), 20))+[specific_value_1,specific_value_2])), cmap='viridis')

plt.scatter([np.pi/6, -2*np.pi +np.pi/6], [0,0], color = 'green', label = 'stable equilibrium',zorder=2)
plt.scatter([5*np.pi/6, -2*np.pi + 5*np.pi/6], [0,0], color = 'red', label = 'unstable equilibrium',zorder=2)
plt.colorbar(contour, label='$F(\\theta, p)$')
plt.xlabel('$\\theta$')
plt.ylabel('$p$')
plt.grid(alpha=0.3)
plt.legend()
plt.show()
