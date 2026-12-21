from tqdm.auto import tqdm
fig, axes = plt.subplots(1, 1, figsize=(18, 6))
fig.suptitle("Limit cycle of Van der Pol Oscillator for Different mu Values")
mu_values = np.linspace(0.1, 5, 8)
for i, mu in tqdm(enumerate(mu_values)):
    mu_rounded = np.round(mu, 2)
    axes.set_xlabel("x1")
    axes.set_ylabel("x2")
    axes.grid(True)
    axes.set_xlim([-8, 8])
    axes.set_ylim([-8, 8])
    axes.set_aspect('equal')
    t = [0, 1000]
    y0 = [0.5, 0.5]
    sol = solve_ivp(van_der_pol, t, y0, args=(mu_rounded,), dense_output=True, max_step=0.02)
    vals2print = len(sol.y[0]) * 9 // 10
    axes.plot(sol.y[0][vals2print:], sol.y[1][vals2print:], label=f"mu={mu_rounded}")
    axes.legend()
plt.savefig("unstable_manifolds.svg", format="svg")
plt.show()