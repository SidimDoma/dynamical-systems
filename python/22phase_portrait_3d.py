import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.integrate import solve_ivp

initial_conditions = [
    [0.1, 0],
    [0, 0.1],
    [0.5, 0.5],
    [-0.5, -0.5],
    [1, 0],
    [0, 1],
    [-1, 0],
    [0, -1]
]

z_values = np.linspace(-2, 2, 9)
t_span = [0, 50]

def system(t, state, z):
    x, y = state
    dxdt = -y + x*(1 - z**2 - x**2 - y**2)
    dydt = x + y*(1 - z**2 - x**2 - y**2)
    return [dxdt, dydt]

def plot_trajectories(ax, z, initial_conditions, t_span, color='black'):
    for y0 in initial_conditions:
        sol = solve_ivp(system, t_span, y0, args=(z,), dense_output=True)
        t = np.linspace(t_span[0], t_span[1], 1000)
        x, y = sol.sol(t)
        z_vals = np.full_like(t, z)
        ax.plot(x, y, z_vals, color=color, linewidth=1)

        for i in range(0, len(t)-50, 200):
            ax.quiver(x[i], y[i], z_vals[i],
                      x[i+1]-x[i], y[i+1]-y[i], z_vals[i+1]-z_vals[i],
                      length=0.1, normalize=True, color=color)

def plot_limit_cycle(ax, z, color='green'):
    if z**2 < 1:
        r = np.sqrt(1 - z**2)
        theta = np.linspace(0, 2*np.pi, 300)
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        z_vals = np.full_like(theta, z)
        ax.plot(x, y, z_vals, color=color, linewidth=2)
        

fig = plt.figure(figsize=(12,8))
ax = fig.add_subplot(111, projection='3d')

for z in z_values:
    equilibrium_color = 'green' if z**2 >= 1 else 'red'
    ax.scatter(0, 0, z, color=equilibrium_color, s=50)
    plot_trajectories(ax, z, initial_conditions, t_span, color='black')
    plot_limit_cycle(ax, z, color='green')

ax.set_xlim(-2.0, 2.0)
ax.set_ylim(-2.0, 2.0)
ax.set_zlim(-2, 2)

ax.set_xlabel('$x_1$')
ax.set_ylabel('$x_2$')
ax.set_zlabel('$x_3$')

ax.legend(handles=[
    Line2D([], [], color='green', marker='o', linestyle='none',
           label='Устойчивое равновесие'),
    Line2D([], [], color='green', label='Предельный цикл'),
    Line2D([], [], color='red', marker='o', linestyle='none',
           label='Неустойчивое равновесие'),
], fontsize=13)
ax.set_box_aspect([1,1,1])
output_path = 'phase_portrait_3d.svg'
plt.savefig(output_path, format='svg')
plt.show()
