import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.integrate import odeint


def system(X, t, alpha):
    x, y, z = X
    dxdt = -y + x * (1 - x**2 - y**2)
    dydt = x + y * (1 - x**2 - y**2)
    dzdt = alpha
    return [dxdt, dydt, dzdt]

alpha = 0.2
t = np.linspace(0, 100, 5000)

initial_conditions_1 = [0, -0.5, 0]
initial_conditions_2 = [0, 0, 0]
initial_conditions_3 = [2, -2, 1]

solution_1 = odeint(system, initial_conditions_1, t, args=(alpha,))
solution_2 = odeint(system, initial_conditions_2, t, args=(alpha,))
solution_3 = odeint(system, initial_conditions_3, t, args=(alpha,))

def apply_boundaries(solution):
    x, y, z = solution.T
    mask = (x >= -3) & (x <= 3) & (y >= -3) & (y <= 3) & (z >= 0) & (z <= 4)
    return x[mask], y[mask], z[mask]

x1, y1, z1 = apply_boundaries(solution_1)
x2, y2, z2 = apply_boundaries(solution_2)
x3, y3, z3 = apply_boundaries(solution_3)

t_index_1 = np.abs(t - 6.5).argmin()
t_index_2 = np.abs(t - 5).argmin()
t_index_3 = np.abs(t - 0.05).argmin()
arrow_pos_1 = solution_1[t_index_1]
arrow_pos_2 = solution_2[t_index_2]
arrow_pos_3 = solution_3[t_index_3]

fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot(111, projection='3d')

ax.plot(x1, y1, z1, color='black', lw=1.5, label='Curve 1')
ax.scatter(initial_conditions_1[0], initial_conditions_1[1], initial_conditions_1[2],
           color='black', s=30, label='Start Point 1')

ax.plot(x2, y2, z2, color='black', lw=1.5, label='Curve 2')
ax.scatter(initial_conditions_2[0], initial_conditions_2[1], initial_conditions_2[2],
           color='black', s=30, label='Start Point 2')

ax.plot(x3, y3, z3, color='black', lw=1.5, label='Curve 3')
ax.scatter(initial_conditions_3[0], initial_conditions_3[1], initial_conditions_3[2],
           color='black', s=30, label='Start Point 3')

arrow_dir_1 = system(arrow_pos_1, t[t_index_1], alpha)
arrow_dir_2 = system(arrow_pos_2, t[t_index_2], alpha)
arrow_dir_3 = system(arrow_pos_3, t[t_index_3], alpha)

arrow_dir_1 = np.array(arrow_dir_1) / np.linalg.norm(arrow_dir_1) * 0.3
arrow_dir_2 = np.array(arrow_dir_2) / np.linalg.norm(arrow_dir_2) * 0.3
arrow_dir_3 = np.array(arrow_dir_3) / np.linalg.norm(arrow_dir_3) * 0.3

ax.quiver(arrow_pos_1[0], arrow_pos_1[1], arrow_pos_1[2],
          arrow_dir_1[0], arrow_dir_1[1], arrow_dir_1[2],
          color='black', arrow_length_ratio=0.5)
ax.quiver(arrow_pos_2[0], arrow_pos_2[1], arrow_pos_2[2],
          arrow_dir_2[0], arrow_dir_2[1], arrow_dir_2[2],
          color='black', arrow_length_ratio=0.5)
ax.quiver(arrow_pos_3[0], arrow_pos_3[1], arrow_pos_3[2],
          arrow_dir_3[0], arrow_dir_3[1], arrow_dir_3[2],
          color='black', arrow_length_ratio=0.5)

theta = np.linspace(0, 2 * np.pi, 100)
z_cylinder = np.linspace(0, 4, 100)
theta, z_cylinder = np.meshgrid(theta, z_cylinder)
x_cylinder = np.cos(theta)
y_cylinder = np.sin(theta)
ax.plot_surface(x_cylinder, y_cylinder, z_cylinder, color='green', alpha=0.18, rstride=5, cstride=5)

ax.set_xlim([-2, 2])
ax.set_ylim([-2, 2])
ax.set_zlim([0, 4])
ax.set_xlabel(r"$x_1$", fontsize=14)
ax.set_ylabel(r"$x_2$", fontsize=14)
ax.set_zlabel(r"$x_3$", fontsize=14)

ax.xaxis.pane.fill = False
ax.yaxis.pane.fill = False
ax.zaxis.pane.fill = False
ax.xaxis.pane.set_edgecolor('black')
ax.yaxis.pane.set_edgecolor('black')
ax.zaxis.pane.set_edgecolor('black')

plt.tight_layout()
plt.show()
