from scipy import integrate
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch
    
def s(t, x, mu):
    
    x, y = x[0], x[1]
    
    dxdt = y
    dydt = -1 * mu * (y**2) - np.sin(x)
    
    return dxdt, dydt

mu = 1

plt.rc('axes', axisbelow=True)
plt.plot(0, 0, color='limegreen', marker='o', markersize=3, zorder=10)
plt.plot(-np.pi, 0, color='red', marker='o', markersize=3, zorder=10)
plt.plot(np.pi, 0, color='red', marker='o', markersize=3, zorder=10)

def plot_trajectory(x0, y0, time_space, is_reversed_time = False):
    u, v = x0, y0
    sol = integrate.solve_ivp(s, (time_space.take(0), time_space.take(time_space.shape[0] - 1)), (u, v), t_eval = time_space, args=(mu, ))
    plt.plot(sol.y[0], sol.y[1], color='black', zorder=1)
    for k in range(time_space.shape[0] // 250):
        index = k*250
        if is_reversed_time:
            plt.arrow(sol.y[0][index], sol.y[1][index], sol.y[0][index] - sol.y[0][index + 1], (sol.y[1][index] - sol.y[1][index + 1]), shape='full', head_width=.1, lw=.001, color='black', zorder=2)
        else:
            plt.arrow(sol.y[0][index], sol.y[1][index], sol.y[0][index + 1] - sol.y[0][index], (sol.y[1][index + 1] - sol.y[1][index]), shape='full', head_width=.1, lw=.001, color='black', zorder=2)

plot_trajectory(-0.5, 0.0, np.linspace(0, 7, 1000))
plot_trajectory(-1, 0.0, np.linspace(0, 7, 1000))
plot_trajectory(-2, 0.0, np.linspace(0, 9.25, 1000))
plot_trajectory(1.5, 2.0, np.linspace(0, 2.65, 1000))
plot_trajectory(0, 2, np.linspace(0, 2.75, 1000))

plot_trajectory(-3.13, 0.01, np.linspace(0, 6, 1000))
plot_trajectory(-3.15, -0.01, np.linspace(0, 4.25, 1000))

plot_trajectory(-3.15, 0.01, np.linspace(0, -4, 1000), True)
plot_trajectory(-3.13, -0.01, np.linspace(0, -6, 1000), True)

plot_trajectory(3.15, 0.01, np.linspace(0, 4.5, 1000))
plot_trajectory(3.13, -0.01, np.linspace(0, 4.25, 1000))

plot_trajectory(3.13, 0.01, np.linspace(0, -4.25, 1000), True)
plot_trajectory(3.15, -0.01, np.linspace(0, -4.25, 1000), True)

plt.xlabel(r"$X_1$")
plt.ylabel(r"$X_2$", rotation=0)
plt.grid()
plt.show()