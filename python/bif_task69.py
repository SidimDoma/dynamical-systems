"""Фазовые портреты к решению задачи 69 (практическая работа N8):
    x1' = 1 - x1^2 - mu x1 x2,
    x2' = x1 x2 + mu (1 - x1^2),
построены с помощью модуля phase_portrait.py (InitialCondition, PhasePortrait).

Траектории чёрные со стрелками, сепаратрисы сёдел --- толстые синие линии,
сёдла (неустойчивые состояния равновесия) --- крупные красные точки, оси x_1, x_2.
Поле умножено на 1/(1+|f|): траектории не меняются (орбитальная эквивалентность),
но решения не уходят на бесконечность за конечное время, и их удобно интегрировать.

Запуск из корня пособия:
    python python/bif_task69.py
Результат: images/bif_t69_pps.pdf
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bif_phase_portraits import plt, portrait_on, equilibrium, finish, save, ic  # noqa: E402

SEP = "#1f4e9c"     # цвет сепаратрис
SEP_LW = 2.6


def field(mu):
    def f(t, x):
        u = 1 - x[0] ** 2 - mu * x[0] * x[1]
        v = x[0] * x[1] + mu * (1 - x[0] ** 2)
        k = 1.0 / (1.0 + np.hypot(u, v))
        return [k * u, k * v]
    return f


def eigvecs(mu, s):
    """Собственные векторы якобиана в седле (s, 0), s = +/-1: (неустойчивый, устойчивый)."""
    J = np.array([[-2 * s, -mu * s], [-2 * mu * s, s]], dtype=float)
    w, V = np.linalg.eig(J)
    w, V = w.real, V.real
    return V[:, np.argmax(w)], V[:, np.argmin(w)]


def panel(ax, mu, L=2.5, sep_color=SEP, sep_lw=SEP_LW):
    pp = portrait_on(ax, field(mu))
    ics = []
    for x1 in np.linspace(-2.2, 2.2, 7):
        for x2 in np.linspace(-2.2, 2.2, 7):
            if abs(x2) < 1e-9 and abs(abs(x1) - 1) < 0.5:
                continue
            ics.append(ic((x1, x2), 4, 400, 1, span=25))
            ics.append(ic((x1, x2), 4, 400, 0, reverse=True))
    # сепаратрисы: выход из седла вдоль собственных векторов
    d = 2e-3
    for s in (-1, 1):
        vu, vs = eigvecs(mu, s)
        for sg in (-1, 1):
            ics.append(ic((float(s + sg * d * vu[0]), float(sg * d * vu[1])), 12, 2500, 1, color=sep_color, span=350))
            # при mu = 0 устойчивая сепаратриса седла (1, 0) слева совпадает с уже
            # нарисованной гетероклинической траекторией --- вторую стрелку не ставим
            p0 = (float(s + sg * d * vs[0]), float(sg * d * vs[1]))
            n_arr = 0 if (mu == 0 and s == 1 and p0[0] < 1) else 1
            ics.append(ic(p0, 12, 2500, n_arr, color=sep_color,
                          reverse=True, span=350))
    pp.plot_trajectories(ics)
    for line in (ax.lines if sep_lw else []):
        if line.get_color() == sep_color:
            line.set_linewidth(sep_lw)
            line.set_zorder(3)
    for s in (-1, 1):
        equilibrium(pp, (s, 0), False)
    finish(pp, [-L, L, -L, L], fs=12)
    ax.set_title(rf"$\mu={mu:g}$", fontsize=13)


def main():
    fig, axs = plt.subplots(1, 3, figsize=(12.0, 4.3))
    for ax, mu in zip(axs, (-0.5, 0.0, 0.5)):
        panel(ax, mu)
    fig.tight_layout(w_pad=1.5)
    save(fig, "bif_t69_pps")


if __name__ == "__main__":
    main()
