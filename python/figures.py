"""Рисунки методички, построенные классом PhasePortrait руководителя (phase_portrait.py не изменяется).

Запуск всех рисунков:      python figures.py
Запуск одного рисунка:     python figures.py task8
Рисунки сохраняются в ../images под теми именами, которые подключены в manual_ds.tex.

Общие приёмы (одинаковые для всех рисунков):
  * векторное поле делится на sqrt(1 + |f|^2): траектории те же, меняется только скорость
    движения по ним, поэтому решения не уходят на бесконечность за конечное время;
  * начальные условия --- сетка по области рисунка, интегрирование вперёд и назад по времени;
  * состояния равновесия ищутся численно, устойчивость --- по собственным числам якобиана
    (зелёный --- устойчивое, красный --- неустойчивое); при нулевой вещественной части
    устойчивость задаётся вручную в параметре eq;
  * предельные циклы вокруг нуля ищутся по отображению Пуанкаре на луче x2 = 0, x1 > 0.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, fsolve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase_portrait import InitialCondition, PhasePortrait  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images")
X12 = ("$x_1$", "$x_2$")
N12 = ("$n_1$", "$n_2$")


# ---------------------------------------------------------------- общие функции
def normalized(f):
    def g(t, s):
        v = np.asarray(f(t, s), dtype=float)
        return v / np.sqrt(1.0 + v @ v)
    return g


def jac(f, p, h=1e-6):
    p = np.asarray(p, float)
    J = np.zeros((2, 2))
    for k in range(2):
        e = np.zeros(2); e[k] = h
        J[:, k] = (np.asarray(f(0, p + e)) - np.asarray(f(0, p - e))) / (2 * h)
    return J


def equilibria(f, axis, n=13):
    """Состояния равновесия в области axis и их устойчивость (None --- нулевая Re)."""
    found = []
    for x0 in np.linspace(axis[0], axis[1], n):
        for y0 in np.linspace(axis[2], axis[3], n):
            p, _, ok, _ = fsolve(lambda s: f(0, s), [x0, y0], full_output=True)
            if ok != 1 or np.linalg.norm(f(0, p)) > 1e-8:
                continue
            if not (axis[0] <= p[0] <= axis[1] and axis[2] <= p[1] <= axis[3]):
                continue
            if all(np.linalg.norm(p - q) > 1e-4 for q, _ in found):
                re = np.linalg.eigvals(jac(f, p)).real.max()
                st = None if abs(re) < 1e-6 else bool(re < 0)
                found.append((p, st))
    return found


def cycles(f, rmin, rmax, n=60, T=200):
    """Предельные циклы вокруг нуля: неподвижные точки отображения Пуанкаре на луче x2=0, x1>0.
    Возвращает список (r, устойчив)."""
    def ret(r):
        ev = lambda t, s: s[1]
        ev.direction = 0
        sol = solve_ivp(f, (0, T), [r, 0.0], events=ev, rtol=1e-9, atol=1e-11, max_step=0.05)
        for te, ye in zip(sol.t_events[0], sol.y_events[0]):
            if te > 1e-3 and ye[0] > 0:
                return ye[0] - r
        return np.nan
    rs = np.linspace(rmin, rmax, n)
    d = np.array([ret(r) for r in rs])
    res = []
    for a, b, da, db in zip(rs, rs[1:], d, d[1:]):
        if np.isfinite(da) and np.isfinite(db) and da * db < 0:
            r = brentq(ret, a, b, xtol=1e-7)
            res.append((r, bool(da > 0 > db)))
    return res


def portrait(name, f, axis, T=12.0, N=1200, grid=(5, 5), ics=None, back=True,
             eq=None, eq_fix=None, colored=(), labels=X12, extra=None, arrows=1):
    """Построить и сохранить фазовый портрет.

    ics      --- свои начальные условия (иначе сетка grid по области axis);
    eq       --- свои состояния равновесия [(точка, устойчиво)], иначе ищутся автоматически;
    eq_fix   --- {(x1, x2): устойчиво} для равновесий с нулевой вещественной частью;
    colored  --- [(точка, цвет, T)] отдельные цветные траектории (циклы, сепаратрисы);
                 отрицательное T --- интегрирование назад.
    """
    g = normalized(f)
    pp = PhasePortrait(system=g)
    pp.ax.set_xlim(axis[:2])
    pp.ax.set_ylim(axis[2:])
    cfg = {"arrow_span": 20, "number_of_arrow": arrows}
    if ics is None:
        xs = np.linspace(axis[0], axis[1], grid[0] + 2)[1:-1]
        ys = np.linspace(axis[2], axis[3], grid[1] + 2)[1:-1]
        ics = [(x, y) for x in xs for y in ys]
    lst = []
    for p in ics:
        lst.append(InitialCondition(list(p), t_eval=np.linspace(0, T, N), config=cfg))
        if back:
            lst.append(InitialCondition(list(p), t_eval=np.linspace(T, 0, N), config=cfg))
    for p, color, tt in colored:
        te = np.linspace(0, tt, N) if tt > 0 else np.linspace(-tt, 0, N)
        lst.append(InitialCondition(list(p), t_eval=te, color=color, arrow_color=color, config=cfg))
    pp.plot_trajectories(lst)
    if eq is None:
        eq = equilibria(f, axis)
        for q, v in (eq_fix or {}).items():   # {(x1, x2): устойчиво} для нулевой Re
            k = int(np.argmin([np.linalg.norm(np.asarray(p) - np.asarray(q)) for p, _ in eq]))
            eq[k] = (eq[k][0], v)
        bad = [tuple(np.round(p, 3)) for p, s in eq if s is None]
        if bad:
            print(f"  {name}: нулевая Re в равновесиях {bad} --- задайте eq_fix")
        eq = [(p, bool(s)) for p, s in eq]
    for p, st in eq:
        pp.plot_equilibrium(coordinates=tuple(p), is_stable=st)
    if extra:
        extra(pp.ax)
    pp.show(xlabel=labels[0], ylabel=labels[1], title="", axis=axis)
    pp.fig.savefig(os.path.join(OUT, name), bbox_inches="tight")
    plt.close(pp.fig)
    print("saved", name)


def cycle_curves(f, rmin, rmax, T=60):
    """Цветные траектории для найденных циклов (зелёный --- устойчивый, красный --- неустойчивый)."""
    out = []
    for r, st in cycles(f, rmin, rmax):
        out.append(((r, 0.0), "green" if st else "red", T if st else -T))
    return out


# ---------------------------------------------------------------- рисунки
FIG = {}


def fig(fn):
    FIG[fn.__name__] = fn
    return fn


@fig
def ch1_center():           # пример ex:harmonic
    f = lambda t, s: [s[1], -s[0]]
    portrait("ch1_center_pp.pdf", f, [-2, 2, -2, 2], T=12, ics=[(0.5, 0), (1, 0), (1.5, 0)],
             back=False, eq=[((0, 0), True)])


@fig
def ch1_limit_cycle():      # пример ex:limit-cycle
    def f(t, s):
        r2 = s[0] ** 2 + s[1] ** 2
        return [-s[1] + s[0] * (1 - r2), s[0] + s[1] * (1 - r2)]
    a = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    ics = [(0.1 * np.cos(u), 0.1 * np.sin(u)) for u in a] + [(1.9 * np.cos(u + .4), 1.9 * np.sin(u + .4)) for u in a]
    portrait("ch1_limit_cycle_pp.pdf", f, [-2, 2, -2, 2], T=14, ics=ics, back=False,
             colored=[((1, 0), "green", 8)])


def task22(name, g, axis, rmax):
    b = 0.5
    f = lambda t, s: [s[1], -s[0] + b * s[1] * g(s[0])]
    cyc = cycle_curves(f, 0.2, rmax)
    rs = [c[0][0] for c in cyc]
    seeds = [((a + c) / 2, 0) for a, c in zip([0.0] + rs, rs + [axis[1] * 0.95])]
    if len(seeds) > 4:
        seeds = seeds[::2]
    portrait(name, f, axis, T=80, N=4000, ics=seeds, back=False, colored=cyc, arrows=2)


@fig
def task22_cos():           # task22-1, g = cos x1
    task22("task2.6.pdf", np.cos, [-18, 18, -18, 18], 17)


@fig
def task22_g1():
    task22("g1_20.pdf", lambda x: 1 - x**2 + x**4 / 24 - x**6 / 720, [-6, 6, -6, 6], 5.5)


@fig
def task22_g2():
    task22("g2_20.pdf", lambda x: 1 - x**2 + x**4 / 24, [-6, 6, -6, 6], 5.5)


@fig
def task22_g3():
    task22("g3_20.pdf", lambda x: 1 - x**2, [-5, 5, -5, 5], 4.5)


@fig
def task22_g4():
    f = lambda t, s: [s[1], -s[0] + 0.5 * s[1]]
    portrait("g4_20.pdf", f, [-5, 5, -5, 5], T=20, ics=[(0.3, 0), (-0.3, 0)], back=False, arrows=4)


@fig
def task8():                # task1-3, Дуффинг при delta = 0
    f = lambda t, s: [s[1], s[0] - s[0] ** 3]
    ics = [(x, 0) for x in (0.3, 0.6, 1.3, 1.45, -0.3, -0.6, -1.3, -1.45)] + [(0, y) for y in (0.8, 1.1, -0.8, -1.1)]
    portrait("task8.pdf", f, [-1.7, 1.7, -1.3, 1.3], T=14, ics=ics, back=False,
             eq_fix={(1, 0): True, (-1, 0): True})        # (+-1, 0) --- центры


@fig
def lotka_volterra():       # task7-2: lambda1 = beta = alpha = 1, lambda2 = 0.5
    f = lambda t, s: [s[0] - s[0] * s[1], -0.5 * s[1] + s[0] * s[1]]
    ics = [(0.5, 1 + k * 0.25) for k in range(1, 6)]
    portrait("7-2pp.pdf", f, [0, 3, 0, 3], T=20, ics=ics, back=False, labels=N12,
             eq=[((0, 0), False), ((0.5, 1), True)])


@fig
def population_1():         # task7-3, lambda1 > gamma1
    f = lambda t, s: [0.5 * s[0] - s[0] * s[1], -1.0 * s[1] + s[0] * s[1]]
    ics = [(1, 0.5 + k * 0.25) for k in range(1, 6)]
    portrait("fig_lambda1_bigger_then_gamma1.pdf", f, [0, 3, 0, 3], T=25, ics=ics, back=False,
             labels=N12, eq=[((0, 0), False), ((1, 0.5), True)])


@fig
def population_2():         # task7-3, lambda1 < gamma1
    f = lambda t, s: [-0.5 * s[0] - s[0] * s[1], -1.0 * s[1] + s[0] * s[1]]
    a = np.radians(np.linspace(8, 82, 8))
    ics = [(2.8 * np.cos(u), 2.4 * np.sin(u)) for u in a]
    portrait("fig_lambda1_less_then_gamma1.pdf", f, [0, 3, 0, 2.5], T=15, ics=ics, back=False,
             labels=N12, eq=[((0, 0), True)])


@fig
def task5():                # a = b = 1
    f = lambda t, s: [s[1], s[0] + s[0] ** 3]
    e = 0.02
    sep = [((e, e), "red", 10), ((-e, -e), "red", 10), ((e, -e), "red", -10), ((-e, e), "red", -10)]
    portrait("5plot.pdf", f, [-2, 2, -2, 2], T=10, grid=(4, 4), back=True, colored=sep)


FIX34 = {0: {(0, 0): True},          # alpha = 0: центр
         0.5: {(1, -1): False}}       # alpha = 1/2: седло-узел (слияние равновесий)


def task34_alpha(name, alpha):
    def f(t, s):
        x, y = s
        return [y + x**2 - alpha * x * (y - 1 + 2 * x**2), -2 * (1 + y) * x]
    portrait(name, f, [-2.2, 2.2, -5, 2], T=10, grid=(5, 5), back=True, eq_fix=FIX34.get(alpha))


@fig
def task3_4():
    for name, a in [("alpha_m2.pdf", -2), ("alpha_m05.pdf", -0.5), ("alpha_m025.pdf", -0.25),
                    ("alpha_0.pdf", 0), ("alpha_025.pdf", 0.25), ("alpha_05.pdf", 0.5), ("alpha_2.pdf", 2)]:
        task34_alpha(name, a)


def task2_3(name, c):       # проекция при x3^2 = c: dot x3 = 0, система на плоскости
    def f(t, s):
        k = 1 - c - s[0] ** 2 - s[1] ** 2
        return [-s[1] + s[0] * k, s[0] + s[1] * k]
    a = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    ics = [(1.4 * np.cos(u), 1.4 * np.sin(u)) for u in a]
    col = []
    if c < 1:
        r = np.sqrt(1 - c)
        col = [((r, 0), "green", 10)]
        ics += [(0.08 * np.cos(u), 0.08 * np.sin(u)) for u in a[::2]]
    portrait(name, f, [-1.5, 1.5, -1.5, 1.5], T=12, ics=ics, back=False, colored=col)


@fig
def task2_3_proj():
    task2_3("22phase_portrait_1.pdf", 0.8)
    task2_3("22phase_portrait_2.pdf", 1.6)


@fig
def task2_1():
    f = lambda t, s: [s[0] * (1 - s[0] ** 2), -s[1]]
    portrait("2-1pp.pdf", f, [-2, 2, -2, 2], T=10, grid=(4, 4), back=True)


@fig
def task14_1():             # 22plot: та же система, что и в task2-1
    f = lambda t, s: [s[0] - s[0] ** 3, -s[1]]
    portrait("22plot.pdf", f, [-2, 2, -2, 2], T=10, grid=(4, 4), back=True)


@fig
def task18_1():             # f(r) = sin r
    def f(t, s):
        r = np.hypot(s[0], s[1]); k = np.sin(r)
        return [-s[1] + s[0] * k, s[0] + s[1] * k]
    col = [((np.pi, 0), "green", 80), ((2 * np.pi, 0), "red", -80), ((3 * np.pi, 0), "green", 80)]
    ics = [(x, 0) for x in (0.5, 2.0, 5.0, 7.5, 10.5)]
    portrait("task6-3_pp.pdf", f, [-11, 11, -11, 11], T=120, N=6000, ics=ics, back=False, colored=col,
             eq=[((0, 0), False)], arrows=3)


@fig
def pendulum():             # task10, маятник без трения
    f = lambda t, s: [s[1], -np.sin(s[0])]
    ics = [(0, y) for y in (0.5, 1.0, 1.5, 2.4, -2.4)] + [(2 * np.pi, y) for y in (0.5, 1.0, 1.5)] \
        + [(-2 * np.pi, y) for y in (0.5, 1.0, 1.5)]
    e = 0.01                # сепаратрисы седел (+-pi, 0): неустойчивое направление (1, 1)
    sep = [((xs + d * e, d * e), "black", 40) for xs in (-np.pi, np.pi) for d in (1, -1)]
    eq = [((k * np.pi, 0), k % 2 == 0) for k in range(-2, 3)]
    portrait("task_31_portrait.pdf", f, [-2 * np.pi, 2 * np.pi, -3, 3], T=25, ics=ics, back=True,
             colored=sep, eq=eq)


@fig
def task16():
    def f(t, s):
        r2 = s[0] ** 2 + s[1] ** 2
        return [s[0] + s[1] - s[0] * r2, -2 * s[0] + s[1] - s[1] * r2]
    a = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    ics = [(0.1 * np.cos(u), 0.1 * np.sin(u)) for u in a[::2]] + [(1.9 * np.cos(u), 1.9 * np.sin(u)) for u in a]
    portrait("task16_pp.pdf", f, [-2, 2, -2, 2], T=14, ics=ics, back=False)


def task17_like(name):
    f = lambda t, s: [s[0] + s[1] - s[0] ** 3, -s[0] + s[1] - s[1] ** 3]
    a = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    ics = [(0.1 * np.cos(u), 0.1 * np.sin(u)) for u in a[::2]] + [(1.9 * np.cos(u), 1.9 * np.sin(u)) for u in a]
    portrait(name, f, [-2, 2, -2, 2], T=14, ics=ics, back=False)


@fig
def task17():
    task17_like("17plot.pdf")


@fig
def task21():
    task17()  # В обеих задачах используется один и тот же портрет.


@fig
def task18():               # mu = 1, поглощающее множество B_2
    def f(t, s):
        r2 = s[0] ** 2 + s[1] ** 2
        return [s[0] - s[1] - s[0] * r2, s[0] + s[1] - s[1] * r2]
    a = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    ics = [(0.1 * np.cos(u), 0.1 * np.sin(u)) for u in a[::2]] + [(2.3 * np.cos(u), 2.3 * np.sin(u)) for u in a]
    th = np.linspace(0, 2 * np.pi, 300)
    portrait("18plot.pdf", f, [-2.5, 2.5, -2.5, 2.5], T=14, ics=ics, back=False,
             colored=[((1, 0), "green", 8)],
             extra=lambda ax: ax.plot(2 * np.cos(th), 2 * np.sin(th), "b--", lw=1))


@fig
def task15():               # W^s и W^u седла
    f = lambda t, s: [-s[0], s[1] + s[0] ** 2]
    e = 1e-3
    xs = 1.9
    col = [((0, e), "orange", 8), ((0, -e), "orange", 8),
           ((xs, -xs**2 / 3), "red", 10), ((-xs, -xs**2 / 3), "red", 10)]
    portrait("15plot.pdf", f, [-2, 2, -2, 2], T=8, grid=(4, 4), back=True, colored=col)


def task15_1(name, mu):     # x'' + mu x' - x + x^3 = 0
    f = lambda t, s: [s[1], s[0] - s[0] ** 3 - mu * s[1]]
    ics = [(x, 0) for x in (0.3, 0.7, 1.3, 1.5, -0.3, -0.7, -1.3, -1.5)] + [(0, y) for y in (1.0, -1.0)] \
        + [(x, y) for x in (-2.3, 2.3) for y in (-1.5, 1.5)]
    portrait(name, f, [-2.5, 2.5, -2, 2], T=20, ics=ics, back=False,
             eq_fix={(1, 0): True, (-1, 0): True})        # при mu = 0 --- центры


@fig
def task15_1_mu():
    task15_1("task45mu_0_pdf.pdf", 0.0)
    task15_1("task45mu_1_pdf.pdf", 1.0)


@fig
def task20():
    f = lambda t, s: [s[1], -s[0] - s[1] + s[0] ** 2 + s[1] ** 2]
    portrait("task20_pp.pdf", f, [-1, 1.8, -1.5, 1.5], T=12, grid=(4, 4), back=True)


@fig
def filippov():             # task5-1
    f = lambda t, s: [s[1] - s[0], -s[0] ** 3]
    ics = [(x, y) for x in (-2.5, 2.5) for y in (-2.5, 2.5)] + [(0, 2.5), (0, -2.5), (2.5, 0), (-2.5, 0)]
    portrait("Filippov_example_pp.pdf", f, [-3, 3, -3, 3], T=30, ics=ics, back=False,
             eq=[((0, 0), True)], arrows=3)


def bk_system(t, s):
    k = (1 + s[0] ** 2) ** 2
    return [-2 * s[0] / k + 2 * s[1], -2 * s[0] / k - 2 * s[1] / k]


@fig
def task26():               # Барбашин--Красовский, траектория, уходящая на бесконечность --- красная
    ics = [(x, y) for x in (-4, -2, 2, 4) for y in (-1.5, -0.5, 0.5, 1.5)]
    portrait("task26_pp.pdf", bk_system, [-5, 5, -2, 2], T=20, ics=ics, back=False,
             colored=[((0, 2), "red", 40)], eq=[((0, 0), True)])


@fig
def task5_3():              # тот же пример + линии уровня V = x1^2/(1+x1^2) + x2^2
    X, Y = np.meshgrid(np.linspace(-4.5, 4.5, 300), np.linspace(-2, 2, 300))
    V = X**2 / (1 + X**2) + Y**2

    def extra(ax):
        ax.contour(X, Y, V, levels=[0.25, 0.5, 0.95, 1.5, 2.5], colors="cornflowerblue",
                   linestyles="--", linewidths=0.8)
    ics = [(x, y) for x in (-4, -2, 2, 4) for y in (-1.5, 1.5)]
    portrait("task5-3_pp.pdf", bk_system, [-4.5, 4.5, -2, 2], T=20, ics=ics, back=False,
             colored=[((0, 2), "black", 40), ((0, -2), "black", 40)], eq=[((0, 0), True)], extra=extra)


# Krasovsky1953_pp.pdf (task5-5) не перестраивается: на рисунке вручную выделены граничная
# гомоклиническая траектория и вспомогательные кривые, на которые ссылается текст решения.


def task34(name, mu):
    f = lambda t, s: [1 - s[0] ** 2 - mu * s[0] * s[1], s[0] * s[1] + mu * (1 - s[0] ** 2)]
    portrait(name, f, [-3, 3, -3, 3], T=10, grid=(5, 5), back=True)


@fig
def task34_mu():
    task34("34system_pp1.pdf", 0.0)
    task34("34system_pp2.pdf", 0.5)


def rayleigh(name, mu):     # x'' + x'^3 - 2 mu x' + x = 0
    f = lambda t, s: [s[1], -s[0] + 2 * mu * s[1] - s[1] ** 3]
    ics = [(x, y) for x in (-2.5, 2.5) for y in (-2.5, -1, 1, 2.5)] + [(0.1, 0)]
    col = cycle_curves(f, 0.05, 2.5) if mu > 0 else []
    portrait(name, f, [-3, 3, -3, 3], T=25, ics=ics, back=False, colored=col,
             eq=[((0, 0), mu <= 0)], arrows=2)


@fig
def andronov_hopf():
    rayleigh("AH1phase_portrait_-5.pdf", -0.5)
    rayleigh("AH1phase_portrait_0.pdf", 0.0)
    rayleigh("AH1phase_portrait_5.pdf", 0.5)


@fig
def task40():               # g11 = g20 = 0.3
    f = lambda t, s: [-s[1], s[0] + 0.3 * s[0] * s[1] + 0.3 * s[0] ** 2]
    # w1 = (g21 - g11*g20)/8 < 0 --- нулевое равновесие устойчиво
    portrait("40plot.pdf", f, [-8, 6, -6, 6], T=15, grid=(5, 5), back=True, eq_fix={(0, 0): True})


@fig
def task41():
    f = lambda t, s: [-s[1], s[0] + 1.5 * s[0] ** 2 + 0.5 * s[0] ** 3]
    portrait("41_plot.pdf", f, [-3, 1.5, -2, 2], T=15, grid=(5, 5), back=True,
             eq_fix={(0, 0): True, (-2, 0): True})        # центры консервативной системы


if __name__ == "__main__":
    names = sys.argv[1:] or list(FIG)
    for n in names:
        FIG[n]()
