import numpy as np
import matplotlib.pyplot as plt


theta = np.linspace(-2 * np.pi, 2 * np.pi, 1000)
omega = np.linspace(-3, 3, 1000)
Theta, Omega = np.meshgrid(theta, omega)

dtheta = Omega
domega = -np.sin(Theta)

# Define the energy function for plotting contours
def energy(theta, omega):
    return 0.5 * omega**2 - np.cos(theta)

plt.figure(figsize=(12, 6))

# Plot main trajectories as contours with black color
contour = plt.contour(Theta, Omega, energy(Theta, Omega),
                      levels=8, colors='black', linestyles='solid')

# Plot separatrix trajectories with black color at energy level 1
separatrix_levels = [1]
separatrix = plt.contour(Theta, Omega, energy(Theta, Omega),
                         levels=separatrix_levels, colors='black')

# Add arrows to the separatrix trajectories
for level_contour in separatrix.collections:
    paths = level_contour.get_paths()
    for path in paths:
        vertices = path.vertices
        upper_segment = vertices[(vertices[:, 0] >= -np.pi) & (vertices[:, 0] <= np.pi) & (vertices[:, 1] >= 0)]

        # Plot the upper heteroclinic segment in blue
        plt.plot(upper_segment[:, 0], upper_segment[:, 1], color='blue', lw=1.0)

        if len(vertices) > 20:
            for i in range(10, len(vertices) - 10, 750): # Change 750 if needed
                x, y = vertices[i]
                dx, dy = vertices[i+1] - vertices[i]
                plt.arrow(x, y, dx, dy, head_width=0.15, head_length=0.2, color='black', lw=0.5, zorder=2)

plt.xticks([-2 * np.pi, -np.pi, 0, np.pi, 2 * np.pi],
           [r'$-2\pi$', r'$-\pi$', r'$0$', r'$\pi$', r'$2\pi$'], fontsize=17)
plt.yticks([-2, 0, 2], [r'$-2$', r'$0$', r'$2$'], fontsize=17)

# Add streamlines with arrows along level curves
for level_contour in contour.collections:
    paths = level_contour.get_paths()
    for path in paths:
        vertices = path.vertices

        if len(vertices) > 20:
            for i in range(10, len(vertices) - 10, 600): # Change 600 if needed
                x, y = vertices[i]
                dx, dy = vertices[i+1] - vertices[i]
                plt.arrow(x, y, dx, dy, head_width=0.15, head_length=0.2, color='black', lw=0.5)

# Stable equilibrium
stable_points_theta = [0, 2 * np.pi, -2 * np.pi]
for st in stable_points_theta:
    plt.plot(st, 0, marker='o', color='limegreen', markersize=10)

# Unstable equilibrium
unstable_points_theta = [np.pi, -np.pi]
for ut in unstable_points_theta:
    plt.plot(ut, 0, 'ro', markersize=10)

plt.xlim(-2 * np.pi, 2 * np.pi)
plt.ylim(-3, 3)

plt.savefig("pendulum_phase_portrait.pdf")
