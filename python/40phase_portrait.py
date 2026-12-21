import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


def van_der_pol(t, Y, mu):
    x1, x2 = Y
    dx1_dt = x2
    dx2_dt = mu * (1 - x1**2) * x2 - x1
    return [dx1_dt, dx2_dt]


mu_values = [0, 0.5, -0.5]
t_span = [0, 10]
initial_conditions = [
    [1.0, 0.0],
    [-1.0, -0.1],
    [0.5, 0.5],
    [-0.5, -0.8],
    [-2, 1],
    [2.3, -1],
    [-1.9, 0],
    [0, -2],
    [0, 2.2],
    [-1, 1.5]
]

fig, axes = plt.subplots(3, 1, figsize=(6, 18))
for i, mu in enumerate(mu_values):
    ax = axes[i]
    ax.set_title(f"Phase portrait of system 1 at mu = {mu}")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.grid(True)
    ax.set_xlim([-3, 3])
    ax.set_ylim([-3, 3])
    for y0 in initial_conditions:
        sol = solve_ivp(van_der_pol, t_span, y0, args=(mu,), dense_output=True, max_step=0.02)
        ax.plot(sol.y[0], sol.y[1], color='black')
        x1_vals, x2_vals = sol.y[0], sol.y[1]
        dots2plot = len(x1_vals)
        for j in range(dots2plot//10, dots2plot//10+1, 50):
            ax.annotate('', xy=(x1_vals[j+1], x2_vals[j+1]), xytext=(x1_vals[j], x2_vals[j]),
                        arrowprops=dict(arrowstyle="-|>", color='black'))
    if mu > 0:
        sol = solve_ivp(van_der_pol, [0, 100], [0.01, 0.01], args=(mu,), dense_output=True, max_step=0.02)
        dots2plot = len(sol.y[0]) * 9 // 10
        ax.plot(sol.y[0][dots2plot:], sol.y[1][dots2plot:], color='blue', label='omega-limit set')
    if mu < 0:
        sol = solve_ivp(van_der_pol, [0, -100], [0.01, 0.01], args=(mu,), dense_output=True, max_step=0.02)
        dots2plot = len(sol.y[0]) * 9 // 10
        ax.plot(sol.y[0][dots2plot:], sol.y[1][dots2plot:], color='orange', label='alpha-limit set')
    fmt = 'go' if mu <= 0 else 'ro'
    ax.plot(0, 0, fmt, markersize=8, label="Equilibrium (0, 0)")
    ax.legend()

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("phase_portrait.svg", format="svg")
plt.show()