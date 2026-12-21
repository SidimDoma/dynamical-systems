import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.linalg import eig


def system(t, z, mu):
    x, y = z
    dxdt = 1 - x**2 - mu*x*y
    dydt = x*y + mu * (1 - x**2)
    return [dxdt, dydt]

x_vals = np.linspace(-3, 3, 401)
y_vals = np.linspace(-3, 3, 401)
X, Y = np.meshgrid(x_vals, y_vals)

#mu_vals = [0, 0.5, -0.5]
mu_vals = [0]


stable_isoline_init_cond = [
    [1.01, 0],
    [-1, 0.01],
    [-1, -0.01],
    [0.99, 0],
]

unstable_isoline_init_cond = [
    [1, 0.01],
    [1, -0.01],
    [-1.01, 0],
    [-0.99, 0],
]

#fig, axes = plt.subplots(3, 1, figsize=(8, 24))
fig, axes = plt.subplots(1, 1, figsize=(8, 8))

for i, mu in enumerate(mu_vals):
    #ax = axes[i]
    ax = axes
    U = 1 - X**2 - mu * X * Y
    V = X * Y + mu * (1 - X**2)

    ax.streamplot(X, Y, U, V, color="black", density=0.6, broken_streamlines=False)
    ax.set_xlabel("$x$", fontsize=12)
    ax.set_ylabel("$y$", fontsize=12)
    ax.grid(True)
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    ax.plot([-1, 1], [0, 0], 'ro')
    
    usiic = unstable_isoline_init_cond[:-1] if mu ==  0 else unstable_isoline_init_cond
    for y0 in stable_isoline_init_cond:
        sol = solve_ivp(system, [0, -10], y0, args=(mu,), max_step=0.01)
        ax.plot(sol.y[0], sol.y[1], color='red')
        x1_vals, x2_vals = sol.y[0], sol.y[1]
        dots2plot = len(x1_vals)
        j = dots2plot//3
        ax.annotate('', xy=(x1_vals[j], x2_vals[j]), xytext=(x1_vals[j+1], x2_vals[j+1]),
                        arrowprops=dict(arrowstyle="-|>", color='red'))
    for y0 in usiic:
        sol = solve_ivp(system, [0, 10], y0, args=(mu,), max_step=0.01)
        ax.plot(sol.y[0], sol.y[1], color='red')
        x1_vals, x2_vals = sol.y[0], sol.y[1]
        dots2plot = len(x1_vals)
        j = dots2plot//2
        ax.annotate('', xy=(x1_vals[j+1], x2_vals[j+1]), xytext=(x1_vals[j], x2_vals[j]),
                        arrowprops=dict(arrowstyle="-|>", color='red'))
   


plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(f'phase_portrait_{int(mu_vals[0]*10)}.pdf', format='pdf')
plt.show()
