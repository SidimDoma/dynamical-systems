import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint

z = 2

initial_conditions = [
    [0.1, 0.0],
    [0.5, 0.5],
    [1.0, 0.0],
    [1.5, 1.5],
    [0.0, -0.5],
    [-1.0, 1.0],
    [-1.5, -1.5],
    [0.0, 1.5],
    [1.5, 0.0]
]

x_min, x_max = -2, 2
y_min, y_max = -2, 2
nb_points = 20

def system(state, t):
    x, y = state
    dxdt = -y + x*(1 - z**2 - x**2 - y**2)
    dydt = x + y*(1 - z**2 - x**2 - y**2)
    return [dxdt, dydt]

x = np.linspace(x_min, x_max, nb_points)
y = np.linspace(y_min, y_max, nb_points)
X, Y = np.meshgrid(x, y)

plt.figure(figsize=(10, 10))

t = np.linspace(0, 50, 1000)

for ic in initial_conditions:
    sol = odeint(system, ic, t)
    plt.plot(sol[:, 0], sol[:, 1], 'k')
    plt.annotate('', xy=(sol[1, 0], sol[1, 1]), xytext=(sol[0, 0], sol[0, 1]),
                 arrowprops=dict(arrowstyle='->', color='black', lw=3.5))

equilibria_x = [0]
equilibria_y = [0]

if abs(z) < 1:
    plt.plot(equilibria_x, equilibria_y, 'ro', markersize=10)
    theta = np.linspace(0, 2*np.pi, 200)
    r = np.sqrt(1 - z**2)
    plt.plot(r*np.cos(theta), r*np.sin(theta), 'g', linewidth=2)
else:
    plt.plot(equilibria_x, equilibria_y, 'go', markersize=10)

plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)
plt.xlabel('$x_1$', fontsize=14)
plt.ylabel('$x_2$', fontsize=14)
plt.legend(fontsize=19)
plt.grid(True)
output_path = 'phase_portrait_1.svg'
plt.savefig(output_path, format='svg')
plt.show()