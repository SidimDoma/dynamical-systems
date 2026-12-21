from scipy import integrate
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch
    
def s(t, x, a):
    
    x, y = x[0], x[1]
    
    dxdt = y + x**2 - a*x*(y - 1 + 2*x**2)
    dydt = -2*(1+y)*x
    
    return dxdt, dydt

a = 2
time_space = np.linspace(0, 10, 1000)

plt.rc('axes', axisbelow=True)
plt.plot(0, 0, color='red', marker='o', markersize=3, zorder=10)
plt.plot(-1, -1, color='red', marker='o', markersize=3, zorder=10)
plt.plot(1/(2*a), -1, color='red', marker='o', markersize=3, zorder=10)
plt.plot(1, -1, color='limegreen', marker='o', markersize=3, zorder=10)

x_space = np.linspace(-1.875, 1.875, 10000)

def parabola(x):
    return 1 - 2*(x**2)

plt.plot(x_space, parabola(x_space), color='black')
plt.plot(x_space, np.linspace(-1, -1, 10000), color='black')

def plot_trajectory(x0, y0, time_space):
    u, v = x0, y0
    sol = integrate.solve_ivp(s, (0, time_space.take(time_space.shape[0] - 1)), (u, v), t_eval = time_space, args=(a, ))
    plt.plot(sol.y[0], sol.y[1], color='black', zorder=1)
    for k in range(time_space.shape[0] // 250):
        index = k*250
        plt.arrow(sol.y[0][index], sol.y[1][index], sol.y[0][index + 1] - sol.y[0][index], (sol.y[1][index + 1] - sol.y[1][index]), shape='full', head_width=.1, lw=.001, color='black', zorder=2)

# Inside
plot_trajectory(0.0, 0.5, np.linspace(0, 10, 1000))
# plot_trajectory(-0.25, 0.0, np.linspace(0, 10, 1000))
plot_trajectory(0.01, 0.0, np.linspace(0, 10, 1000))
plot_trajectory(0.1, -0.8, np.linspace(0, 10, 1000))
# plot_trajectory(0.23, -0.8, np.linspace(0, 10, 1000))

# Outside, above parabola
plot_trajectory(-2.05, -0.8, np.linspace(0, 4, 1000))
plot_trajectory(-2.0, 2, np.linspace(0, 2, 1000))
plot_trajectory(-2.0, 0, np.linspace(0, 2, 1000))
plot_trajectory(2.5, 2.0, np.linspace(0, 2, 1000))

# Outside, below parabola
plot_trajectory(-2.05, -1.2, np.linspace(0, 0.7, 1000))

# plot_trajectory(-0.9, -1.2, np.linspace(0, 1.25, 1000))
plot_trajectory(0.25, -4, np.linspace(0, 0.37, 1000))
plot_trajectory(0.25, -1.2, np.linspace(0, 1.5, 1000))
plot_trajectory(0.3, -1.5, np.linspace(0, 2, 1000))
plot_trajectory(0.3, -2, np.linspace(0, 1, 1000))

plot_trajectory(2, -6, np.linspace(0, 3, 1000))
plot_trajectory(2.5, -3.0, np.linspace(0, 2, 1000))

plot_trajectory(2.5, 0.0, np.linspace(0, 2, 1000))
plot_trajectory(2.5, -2.0, np.linspace(0, 2, 1000))

plot_trajectory(2, -6, np.linspace(0, 3.5, 1000))
plot_trajectory(0.5, -4, np.linspace(0, 3.5, 1000))
plot_trajectory(0.5, -6, np.linspace(0, 2.5, 1000))  

plt.xlabel("X")
plt.ylabel("Y")
plt.grid()
plt.show()