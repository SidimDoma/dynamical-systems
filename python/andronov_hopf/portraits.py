"""Phase portraits for the Andronov--Hopf chapter.

Trajectories are integrated and drawn with PhasePortrait, recovered from
commit e3cd02c of SidimDoma/dynamical-systems (phase_portrait.py).
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.dirname(__file__))
from phase_portrait import InitialCondition, PhasePortrait

# The recovered drawer places arrows by a fixed index and assumes the solver
# returned the whole t_eval grid. Orbits that leave the window early are shorter,
# so skip an arrow whose index is past the computed trajectory.
_ORIG_PLOT = PhasePortrait.plot_trajectory


def _plot_trajectory_safe(self, solution, color="black", arrow_span=20, arrow_color="black", number_of_arrow=1, t_eval=None):
    x, y = solution
    if len(x) < 4:
        if len(x) >= 2:
            self.ax.plot(x, y, color=color)
        return
    safe_span = min(arrow_span, max(3, len(x) // (number_of_arrow + 1)))
    return _ORIG_PLOT(
        self,
        solution,
        color=color,
        arrow_span=safe_span,
        arrow_color=arrow_color,
        number_of_arrow=number_of_arrow,
        t_eval=t_eval,
    )


PhasePortrait.plot_trajectory = _plot_trajectory_safe

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "images")
os.makedirs(OUT, exist_ok=True)


def _save(portrait, name, xlabel, ylabel, title, axis):
    portrait.ax.set_title(title, fontsize=12)
    portrait.ax.set_xlabel(xlabel, fontsize=13)
    portrait.ax.set_ylabel(ylabel, fontsize=13, rotation=0)
    portrait.ax.tick_params(labelsize=10)
    portrait.ax.grid(True, alpha=0.35)
    portrait.ax.set_xlim(axis[0], axis[1])
    portrait.ax.set_ylim(axis[2], axis[3])
    portrait.ax.set_aspect("equal", adjustable="box")
    portrait.fig.tight_layout()
    path = os.path.join(OUT, "hopf_" + name)
    portrait.fig.savefig(path, dpi=140)
    plt.close(portrait.fig)
    print("saved", path)


def draw(system, curves, equilibria, name, title, axis, xlabel="x1", ylabel="x2"):
    portrait = PhasePortrait(system)
    portrait.plot_trajectories(curves)
    for point, stable in equilibria:
        portrait.plot_equilibrium(point, is_stable=stable)
    _save(portrait, name, xlabel, ylabel, title, axis)


def curve(point, t0, t1, n=1600, color="black", arrows=2, span=280):
    return InitialCondition(
        list(point),
        t_eval=np.linspace(t0, t1, n),
        color=color,
        arrow_color=color,
        config={"arrow_span": span, "number_of_arrow": arrows},
    )


def supercritical(mu):
    def system(t, state):
        x, y = state
        r2 = x * x + y * y
        return [mu * x - y - x * r2, x + mu * y - y * r2]

    return system


def subcritical(mu):
    def system(t, state):
        x, y = state
        r2 = x * x + y * y
        return [mu * x - y + x * r2, x + mu * y + y * r2]

    return system


def portrait_normal_forms():
    for mu, tag in [(-0.35, "m035"), (0.0, "0"), (0.35, "p035")]:
        curves = [
            curve((0.25, 0.0), 0, 18, color="black"),
            curve((0.85, 0.0), 0, 18, color="black"),
            curve((1.35, 0.0), 0, 14, color="black"),
            curve((0.15, 0.55), 0, 16, color="0.25"),
        ]
        if mu > 0:
            radius = np.sqrt(mu)
            curves.append(curve((radius, 0.0), 0, 8, n=800, color="darkorange", arrows=2, span=180))
        stable = mu <= 0
        draw(
            supercritical(mu),
            curves,
            [((0.0, 0.0), stable)],
            f"ah_super_{tag}.pdf",
            f"supercritical, mu={mu:g}",
            [-1.6, 1.6, -1.6, 1.6],
        )

    for mu, tag in [(-0.35, "m035"), (0.0, "0"), (0.35, "p035")]:
        curves = [
            curve((0.2, 0.0), 0, 16, color="black"),
            curve((0.7, 0.0), 0, 12, color="black"),
            curve((1.15, 0.0), 0, 8, color="black"),
        ]
        if mu < 0:
            radius = np.sqrt(-mu)
            # unstable cycle: integrate a nearby orbit
            curves.append(curve((radius, 0.0), 0, 8, n=800, color="darkorange", arrows=2, span=180))
            curves.append(curve((0.45 * radius, 0.0), 0, 14, color="0.25"))
        stable = mu < 0
        draw(
            subcritical(mu),
            curves,
            [((0.0, 0.0), stable)],
            f"ah_sub_{tag}.pdf",
            f"subcritical, mu={mu:g}",
            [-1.6, 1.6, -1.6, 1.6],
        )


def portrait_limit_cycle_and_center():
    def cycle(t, state):
        x, y = state
        r2 = x * x + y * y
        return [x - y - x * r2, x + y - y * r2]

    def center(t, state):
        x, y = state
        return [-y, x]

    draw(
        cycle,
        [
            curve((0.3, 0.0), 0, 16),
            curve((1.6, 0.0), 0, 12),
            curve((1.0, 0.0), 0, 8, color="darkorange", n=700, span=160),
            curve((-1.4, 0.4), 0, 12),
        ],
        [((0.0, 0.0), False)],
        "limit_cycle.pdf",
        "limit cycle",
        [-2.0, 2.0, -2.0, 2.0],
    )
    draw(
        center,
        [curve((0.5, 0.0), 0, 7, n=500, span=120), curve((1.0, 0.0), 0, 7, n=500, span=120), curve((1.5, 0.0), 0, 7, n=500, span=120)],
        [((0.0, 0.0), True)],
        "linear_center.pdf",
        "linear center",
        [-1.8, 1.8, -1.8, 1.8],
    )


def portrait_task39():
    def system(t, state):
        x, y = state
        r2 = x * x + y * y
        return [-y - x * r2, x - y * r2]

    draw(
        system,
        [curve((1.3, 0.0), 0, 8), curve((0.9, 0.4), 0, 8), curve((-1.1, -0.3), 0, 8), curve((0.4, -1.0), 0, 10)],
        [((0.0, 0.0), True)],
        "task39.pdf",
        "task 39, L1=-2*pi",
        [-1.6, 1.6, -1.6, 1.6],
    )


def portrait_duffing():
    def system(t, state):
        x, y = state
        return [-y, x + 1.5 * x * x + 0.5 * x * x * x]

    curves = []
    for h in (0.3, 0.6, 0.9, 1.2):
        curves.append(curve((h, 0.0), 0, 8, n=900, span=200))
    draw(system, curves, [((0.0, 0.0), True)], "task41_duffing.pdf", "Duffing, mu=0", [-1.8, 1.6, -1.6, 1.6])


def portrait_lienard():
    g11, g20, g21, g30 = 0.3, 0.3, 0.0, -1.0

    def system(t, state):
        x, y = state
        return [-y, x + (g11 * x + g21 * x * x) * y + g20 * x * x + g30 * x * x * x]

    draw(
        system,
        [curve((0.8, 0.0), 0, 18), curve((1.3, 0.2), 0, 16), curve((-1.0, 0.4), 0, 16), curve((0.2, -1.1), 0, 18)],
        [((0.0, 0.0), True)],
        "task40_lienard.pdf",
        "Lienard, L1<0",
        [-1.8, 1.8, -1.8, 1.8],
    )


def portrait_pendulum():
    def make(mu):
        def system(t, state):
            x, y = state
            return [y, -np.sin(x) - mu * y]

        return system

    seeds = [(-2.2, 0.4), (-1.2, 1.4), (0.4, 1.6), (1.3, -1.2), (2.4, 0.3), (0.0, 2.1), (-2.6, -0.8), (2.8, 1.1)]
    for mu, tag in [(-0.25, "m025"), (0.0, "0"), (0.25, "p025")]:
        curves = [curve(p, 0, 14, n=1800, span=320) for p in seeds]
        # saddle equilibria are unstable; centers/foci at 0
        eqs = [((0.0, 0.0), mu > 0), ((np.pi, 0.0), False), ((-np.pi, 0.0), False)]
        if mu == 0:
            eqs[0] = ((0.0, 0.0), True)
        draw(make(mu), curves, eqs, f"pendulum_{tag}.pdf", f"pendulum, mu={mu:g}", [-4.2, 4.2, -3.2, 3.2])


def portrait_center_example():
    def system(t, state):
        x, y = state
        return [x * y + x ** 3, -y - x * x * y]

    curves = [
        curve((0.0, 1.2), 0, 6, n=700, span=160),
        curve((0.0, -1.2), 0, 6, n=700, span=160),
        curve((0.35, 0.8), 0, 4, n=900, span=200),
        curve((-0.35, 0.8), 0, 4, n=900, span=200),
        curve((0.25, -0.9), 0, 5, n=900, span=200),
        curve((-0.25, -0.9), 0, 5, n=900, span=200),
        curve((0.18, 0.0), 0, 3.5, n=700, span=160, color="0.2"),
        curve((-0.18, 0.0), 0, 3.5, n=700, span=160, color="0.2"),
    ]
    draw(system, curves, [((0.0, 0.0), False)], "task21_3.pdf", "center manifold example", [-1.3, 1.3, -1.5, 1.5])


def portrait_rayleigh():
    def make(mu):
        def system(t, state):
            x, y = state
            return [y, -x - y ** 3 + 2 * mu * y]

        return system

    for mu, tag in [(-0.25, "m025"), (0.0, "0"), (0.25, "p025")]:
        curves = [
            curve((0.25, 0.0), 0, 16),
            curve((1.4, 0.0), 0, 14),
            curve((-1.1, 0.6), 0, 14),
            curve((0.2, -1.3), 0, 14),
        ]
        draw(make(mu), curves, [((0.0, 0.0), mu <= 0)], f"rayleigh_{tag}.pdf", f"Rayleigh, mu={mu:g}", [-2.2, 2.2, -2.2, 2.2])


def portrait_vdp_manual():
    def make(mu):
        def system(t, state):
            x, y = state
            return [y, mu * (1 - x * x) * y - x]

        return system

    for mu, tag in [(-0.3, "m03"), (0.0, "0"), (0.4, "p04")]:
        curves = [
            curve((0.4, 0.0), 0, 18),
            curve((2.6, 0.0), 0, 16),
            curve((1.2, 1.5), 0, 16),
            curve((-2.2, -0.8), 0, 16),
        ]
        draw(make(mu), curves, [((0.0, 0.0), mu < 0)], f"vdp_manual_{tag}.pdf", f"van der Pol, mu={mu:g}", [-3.4, 3.4, -3.6, 3.6])


def portrait_vdp_lecture():
    def make(mu):
        def system(t, state):
            x, y = state
            return [y, (mu - x * x) * y - x]

        return system

    for mu, tag in [(-0.25, "m025"), (0.0, "0"), (0.25, "p025")]:
        curves = [
            curve((0.2, 0.0), 0, 18),
            curve((1.3, 0.0), 0, 14),
            curve((-1.0, 0.5), 0, 14),
        ]
        draw(make(mu), curves, [((0.0, 0.0), mu <= 0)], f"vdp_lecture_{tag}.pdf", f"lecture van der Pol, mu={mu:g}", [-1.8, 1.8, -1.8, 1.8])


def portrait_bautin():
    def make(mu):
        def system(t, state):
            x, y = state
            return [y, -x + mu * y + x * x + x * y + y * y]

        return system

    for mu, tag in [(-0.15, "m015"), (0.0, "0"), (0.15, "p015")]:
        curves = [
            curve((0.12, 0.0), 0, 18),
            curve((0.55, 0.05), 0, 16),
            curve((0.95, 0.0), 0, 10),
            curve((-0.4, 0.25), 0, 14),
        ]
        draw(make(mu), curves, [((0.0, 0.0), mu < 0)], f"bautin_{tag}.pdf", f"Bautin example, mu={mu:g}", [-1.5, 1.5, -1.5, 1.5])


def portrait_advertising():
    A = 0.0

    def make(mu):
        def system(t, state):
            x, y = state
            return [mu * (1 - x * y * y + A * (y - 1)), x * y * y - y]

        return system

    for mu, tag in [(0.95, "095"), (1.0, "10"), (1.05, "105")]:
        curves = [
            curve((1.08, 1.0), 0, 28),
            curve((1.35, 1.05), 0, 24),
            curve((0.75, 0.85), 0, 24),
            curve((1.15, 1.25), 0, 24),
        ]
        # mu<1: equilibrium unstable; mu>1: stable
        draw(make(mu), curves, [((1.0, 1.0), mu > 1)], f"advertising_{tag}.pdf", f"advertising, mu={mu:g}", [0.15, 2.05, 0.25, 1.9])


def portrait_brusselator():
    a = 1.0

    def make(b):
        def system(t, state):
            x, y = state
            return [a - (b + 1) * x + x * x * y, b * x - x * x * y]

        return system

    for b, tag in [(1.6, "16"), (2.0, "20"), (2.4, "24")]:
        eq = (a, b / a)
        curves = [
            curve((eq[0] + 0.15, eq[1]), 0, 20),
            curve((eq[0] + 0.7, eq[1] + 0.2), 0, 18),
            curve((eq[0] - 0.4, eq[1] - 0.5), 0, 18),
            curve((0.4, 0.6), 0, 16),
        ]
        draw(make(b), curves, [(eq, b < 2.0)], f"brusselator_{tag}.pdf", f"Brusselator, b={b:g}", [-0.2, 2.4, 0.2, 3.6])


def portrait_robinson():
    def make(mu):
        def system(t, state):
            x, y = state
            return [y, -x - 2 * x ** 3 - 3 * x ** 5 + y * (2 * mu + x * x + y * y)]

        return system

    for mu, tag in [(-0.12, "m012"), (0.0, "0"), (0.12, "p012")]:
        curves = [
            curve((0.08, 0.0), 0, 16),
            curve((0.32, 0.0), 0, 14),
            curve((0.55, 0.0), 0, 8),
            curve((-0.4, 0.15), 0, 8),
        ]
        draw(make(mu), curves, [((0.0, 0.0), mu < 0)], f"robinson_{tag}.pdf", f"Robinson system, mu={mu:g}", [-0.9, 0.9, -0.9, 0.9])


def portrait_weak_focus():
    def make(mu):
        def system(t, state):
            x, y = state
            return [y + mu * x, -x + mu * y - x * x * y]

        return system

    for mu, tag in [(-0.2, "m02"), (0.0, "0"), (0.2, "p02")]:
        curves = [
            curve((0.25, 0.0), 0, 18),
            curve((1.1, 0.0), 0, 14),
            curve((-0.8, 0.4), 0, 14),
        ]
        draw(make(mu), curves, [((0.0, 0.0), mu <= 0)], f"weak_focus_{tag}.pdf", f"weak focus, mu={mu:g}", [-1.6, 1.6, -1.6, 1.6])


if __name__ == "__main__":
    portrait_limit_cycle_and_center()
    portrait_normal_forms()
    portrait_task39()
    portrait_duffing()
    portrait_lienard()
    portrait_pendulum()
    portrait_center_example()
    portrait_rayleigh()
    portrait_vdp_manual()
    portrait_vdp_lecture()
    portrait_bautin()
    portrait_advertising()
    portrait_brusselator()
    portrait_robinson()
    portrait_weak_focus()
