"""Фазовые портреты к разделам главы "Бифуркации динамических систем"
Построены с помощью модуля phase_portrait.py
(классы InitialCondition и PhasePortrait из архива пособия).

Соглашения: траектории чёрные со стрелками; устойчивые состояния равновесия
и циклы --- зелёные, неустойчивые --- красные (крупные точки и толстые линии);
оси x_1, x_2.

Запуск из корня пособия:
    python python/bif_phase_portraits.py            # все рисунки
    python python/bif_phase_portraits.py foci hetero  # только указанные
Результат записывается в images/ в формате PDF.
"""
import os
import sys
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# phase_portrait.py лежит в корне пособия (или рядом со скриптом)
_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]
from phase_portrait import InitialCondition, PhasePortrait  # noqa: E402

warnings.filterwarnings("ignore", message="No artists with labels")
plt.rcParams.update({"mathtext.fontset": "cm", "pdf.fonttype": 42})

STABLE, UNSTABLE = "green", "red"
EQ_SIZE = 130        # размер точек состояний равновесия
CYCLE_LW = 3.2       # толщина линий предельных циклов
# цвета для траекторий, которые нужно сопоставлять между панелями (без зелёного и красного)
PALETTE = ["#1f4e9c", "#e08a00", "#7b3fa0", "#8c564b", "#d4569e", "#4a4a4a", "#1aa3c4", "#b0a000"]


# ------------------------------------------------------------------ helpers
def portrait_on(ax, system):
    """PhasePortrait, рисующий на заданных осях (для рисунков из нескольких панелей)."""
    pp = PhasePortrait(system=system)
    plt.close(pp.fig)
    pp.fig, pp.ax = ax.figure, ax
    return pp


def equilibrium(pp, xy, stable):
    """Состояние равновесия через PhasePortrait.plot_equilibrium, увеличенное и с обводкой."""
    pp.plot_equilibrium(coordinates=xy, is_stable=stable)
    c = pp.ax.collections[-1]
    c.set_sizes([EQ_SIZE])
    c.set_edgecolor("black")
    c.set_linewidth(0.8)
    c.set_zorder(6)


def cycle(ax, r, kind, center=(0, 0)):
    th = np.linspace(0, 2 * np.pi, 400)
    x, y = center[0] + r * np.cos(th), center[1] + r * np.sin(th)
    if kind == "semi":
        ax.plot(x, y, color=STABLE, lw=CYCLE_LW, zorder=4)
        ax.plot(x, y, color=UNSTABLE, lw=CYCLE_LW, dashes=(4, 4), zorder=4)
    else:
        ax.plot(x, y, color=STABLE if kind == "stable" else UNSTABLE, lw=CYCLE_LW, zorder=4)


def finish(pp, axis, title="", fs=13):
    """Оформление через PhasePortrait.show (подписи x_1, x_2, сетка, пределы)."""
    pp.show(xlabel=r"$x_1$", ylabel=r"$x_2$", title=title, axis=axis)
    pp.ax.xaxis.label.set_size(fs)
    pp.ax.yaxis.label.set_size(fs)
    pp.ax.tick_params(labelsize=fs - 3)
    if pp.ax.get_legend() is not None:
        pp.ax.get_legend().remove()
    pp.ax.set_aspect("equal", adjustable="box")


def save(fig, name):
    fig.savefig(f"images/{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"images/{name}.pdf")


def ic(p, T, n=1500, arrows=2, color="black", reverse=False, span=None):
    """Начальное условие для PhasePortrait; span --- шаг (в точках сетки t) между стрелками."""
    t = np.linspace(T, 0, n) if reverse else np.linspace(0, T, n)
    if span is None:
        span = max(3, n // (arrows + 1))
    return InitialCondition(list(p), t_eval=t, color=color, arrow_color=color,
                            config={"arrow_span": span, "number_of_arrow": arrows})


def top_span(f, p, T, n, skip=0.0):
    """Индекс точки траектории (в сетке t_eval из ic), где x_2 впервые достигает
    локального экстремума после доли skip пути: там касательная горизонтальна,
    и стрелка ложится ровно по траектории."""
    from scipy.integrate import solve_ivp
    t = np.linspace(0, T, n)
    y = solve_ivp(f, (0, T), list(p), t_eval=t, rtol=1e-6, atol=1e-10).y[1]
    k0 = max(3, int(skip * n))
    for k in range(k0, n - 1):
        if (y[k] - y[k - 1]) * (y[k + 1] - y[k]) < 0:
            return k
    return n // 2


# ------------------------------------------------------------------ figures
def topologically_equivalent():
    """Рис. 2: два устойчивых фокуса с разной формой траекторий."""
    def f1(t, x):
        return [-0.25 * x[0] - x[1], x[0] - 0.25 * x[1]]

    def f2(t, x):
        return [-0.25 * x[0] - 2 * x[1], 0.5 * x[0] - 0.25 * x[1]]
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 4.0))
    for ax, f, starts in ((axs[0], f1, [(1.8, 0), (-1.8, 0)]),
                          (axs[1], f2, [(1.8, 0), (-1.8, 0)])):
        pp = portrait_on(ax, f)
        pp.plot_trajectories([ic(p, 20, 3000, arrows=1, span=top_span(f, p, 20, 3000)) for p in starts])
        equilibrium(pp, (0, 0), True)
        finish(pp, [-2.2, 2.2, -2.2, 2.2])
    axs[0].set_title("первая система", fontsize=12)
    axs[1].set_title("вторая система", fontsize=12)
    fig.tight_layout()
    save(fig, "bif_topologically_equivalent")


def far_span(f, p, T, n, avoid, reverse=False):
    """Индекс точки для стрелки: среди точек, где касательная горизонтальна (экстремум x_2),
    выбирается самая удалённая от окружностей радиусов avoid (циклы и центр)."""
    from scipy.integrate import solve_ivp
    t = np.linspace(T, 0, n) if reverse else np.linspace(0, T, n)
    sol = solve_ivp(f, (t[0], t[-1]), list(p), t_eval=t, rtol=1e-8, atol=1e-10).y
    x, y = sol
    r = np.hypot(x, y)
    best, kb = -1, n // 2
    for k in range(5, n - 1):
        if (y[k] - y[k - 1]) * (y[k + 1] - y[k]) < 0:
            d = min(abs(r[k] - a) for a in avoid)
            if d > best:
                best, kb = d, k
    return kb


def r_span(f, p, T, n, r_target):
    """Индекс точки траектории, где она впервые пересекает окружность r = r_target:
    так стрелку можно поставить вдали от циклов, где она ничем не перекрыта."""
    from scipy.integrate import solve_ivp
    t = np.linspace(0, T, n)
    y = solve_ivp(f, (0, T), list(p), t_eval=t, rtol=1e-6, atol=1e-10).y
    r = np.hypot(y[0], y[1])
    for k in range(3, n - 1):
        if (r[k] - r_target) * (r[k - 1] - r_target) <= 0:
            return k
    return n // 2


def cycles_fold():
    """Рис. 4 (нижний ряд): r_dot = mur + r^3 - r^5, theta_dot = 1 в координатах x_1, x_2."""
    mus = (-0.35, -0.25, -0.15)
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.7))
    for ax, mu in zip(axs, mus):
        def f(t, x, mu=mu):
            r2 = x[0] ** 2 + x[1] ** 2
            g = mu + r2 - r2 ** 2
            return [g * x[0] - x[1], g * x[1] + x[0]]
        D = 1 + 4 * mu
        pp = portrait_on(ax, f)
        if D > 1e-12:
            r_u, r_s = np.sqrt((1 - np.sqrt(D)) / 2), np.sqrt((1 + np.sqrt(D)) / 2)
            r_mid = (r_u + r_s) / 2
            p_out, p_mid, p_in = (1.2, 0), (r_u + 0.04, 0), (r_u - 0.04, 0)
            ics = [ic(p_out, 10, 2000, 1, span=r_span(f, p_out, 10, 2000, 1.08)),
                   ic(p_mid, 30, 4000, 1, span=r_span(f, p_mid, 30, 4000, r_mid)),
                   ic(p_in, 30, 4000, 1, span=r_span(f, p_in, 30, 4000, 0.22))]
            pp.plot_trajectories(ics)
            cycle(ax, r_u, "unstable"); cycle(ax, r_s, "stable")
        elif abs(D) <= 1e-12:
            r_c = np.sqrt(0.5)
            pp.plot_trajectories([ic((1.2, 0), 9, 2000, 1, span=250), ic((r_c - 0.05, 0), 30, 4000, 1, span=1300)])
            cycle(ax, r_c, "semi")
        else:
            pp.plot_trajectories([ic((1.2, 0), 25, 4000, 1, span=330)])
        equilibrium(pp, (0, 0), True)
        finish(pp, [-1.3, 1.3, -1.3, 1.3], fs=12)
    fig.tight_layout()
    save(fig, "bif_cycles_fold_pps")


def heteroclinic(mu, name):
    """Рис. 5: x_dot_1 = 1 - x_1^2 - mux_1x_2, x_dot_2 = x_1x_2 + mu(1 - x_1^2).
    Строится так же, как рисунок к задаче 69 (python/bif_task69.py), но сепаратрисы сёдел
    чёрные, как остальные траектории, и тоже со стрелкой; при mu = 0 это прямые x_1 = +/-1
    и отрезок оси x_1."""
    from bif_task69 import panel
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    panel(ax, mu, sep_color="black", sep_lw=None)
    ax.set_title("")
    save(fig, name)


def foci():
    """Рис. 6: устойчивый фокус, неустойчивый фокус, центр."""
    for name, a, stable, starts, T in (
            ("bif_st_focus", -0.18, True, [(1.9, 0)], 22),
            ("bif_unst_focus", 0.18, False, [(0.08, 0)], 19),
            ("bif_center", 0.0, True, [(0.6, 0), (1.15, 0), (1.7, 0)], 2 * np.pi)):
        def f(t, x, a=a):
            return [a * x[0] - x[1], x[0] + a * x[1]]
        fig, ax = plt.subplots(figsize=(3.4, 3.4))
        pp = portrait_on(ax, f)
        if a < 0:
            ics = [ic(p, T, 3000, 1, span=300) for p in starts]
        elif a > 0:
            ics = [ic(p, T, 3000, 1, span=2000) for p in starts]
        else:
            ics = [ic(p, T, 3000, 1) for p in starts]
        pp.plot_trajectories(ics)
        equilibrium(pp, (0, 0), stable)
        finish(pp, [-2.1, 2.1, -2.1, 2.1], fs=14)
        save(fig, name)


FIGS = {
    "topeq": topologically_equivalent,
    "cycles": cycles_fold,
    "hetero": lambda: (heteroclinic(0.0, "bif_heteroclinic_mu0"),
                       heteroclinic(0.5, "bif_heteroclinic_mupos")),
    "foci": foci,
}

if __name__ == "__main__":
    for n in sys.argv[1:] or list(FIGS):
        FIGS[n]()
