import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')


def system(t, state):
    x, y = state
    dxdt = x + y - x * (x ** 2 + y ** 2)
    dydt = -2 * x + y - y * (x ** 2 + y ** 2)
    return [dxdt, dydt]


c = (3 + np.sqrt(17)) / 8
R = np.sqrt(2 * c)


initial_conditions = [
    (0.03, 0.02), (2, 2), (-0.03, -0.02), (-2, -2), (2, -2), (-2, 2)
]

t = np.linspace(0, 100, 4000)

fig, ax = plt.subplots(figsize=(10, 10))
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.axhline(0, color='black', linewidth=0.5)
ax.axvline(0, color='black', linewidth=0.5)
ax.grid(alpha=0.5)

circle = plt.Circle((0, 0), R, color='blue', fill=False, linestyle='--')
ax.add_patch(circle)

for ic in initial_conditions:
    trajectory = solve_ivp(system, [t[0], t[-1]], ic, t_eval=t)
    ax.plot(trajectory.y[0], trajectory.y[1], color='black')

    for i in range(5, len(trajectory.y[0]) - 3900, 50):
        ax.arrow(
            trajectory.y[0][i], trajectory.y[1][i],
            trajectory.y[0][i + 1] - trajectory.y[0][i],
            trajectory.y[1][i + 1] - trajectory.y[1][i],
            head_width=0.07, head_length=0.07, fc='black', ec='black'
        )

ax.scatter(0, 0, s=150, color='red')

ax.legend()

plt.show()

fig.savefig("task41.pdf", bbox_inches='tight')