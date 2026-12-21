import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


#mu_values = [0.5, 0, -0.5]
mu_values = [0]
t_span = [0, 10]

def reley(t, z, mu):
    x, y = z
    dx=y
    dy=-x-y**3+2*mu*y
    return dx, dy

fig, axes = plt.subplots(1, 1, figsize=(7, 7))
#fig, axes = plt.subplots(3, 1, figsize=(6, 18))
for i, mu in enumerate(mu_values):
    ax = axes
    #ax = axes[i]
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True)
    ax.set_xlim([-3, 3])
    ax.set_ylim([-3, 3])
    x = np.linspace(-3, 3, 100)
    y = np.linspace(-3, 3, 100)
    X, Y = np.meshgrid(x, y)
    U = Y
    V = -X - Y**3 + 2*mu*Y
    ax.streamplot(X, Y, U, V, broken_streamlines=False, density=0.5, color='black')
    #sol = solve_ivp(reley, [0, 100], [0.1, 0.1], args=(mu,), max_step=0.02)
    #x_vals, y_vals = sol.y[0], sol.y[1]
    #ln = len(x_vals) // 10 * 9
    #ax.plot(x_vals[ln:], y_vals[ln:], color='orange')
    ax.plot(0, 0, 'ro' if mu > 0 else 'go', label='Equilibrium')

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(f'phase_portrait_{int(mu_values[0]*10)}.pdf', format='pdf')
plt.show()

