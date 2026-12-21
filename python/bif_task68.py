"""Рисунки к решению задачи 68 (практическая работа N8):
бифуркационный анализ одномерных уравнений
    (1) x' = mu - x - exp(-x),
    (2) x' = mu^2 x - x^3,
    (3) x' = mu^2 x + x^3,
    (4) x' = mu^2 alpha x + 2 mu x^3 - x^5,
    (5) x' = x(1 - x^2) - a(1 - exp(-b x)).

Соглашения те же, что во всей главе: устойчивые состояния равновесия --- зелёные,
неустойчивые --- красные, полуустойчивые --- наполовину зелёные, наполовину красные;
ветви бифуркационных диаграмм --- толстые линии (устойчивые сплошные зелёные,
неустойчивые штриховые красные). Одномерные рисунки строятся здесь, а не модулем
phase_portrait.py, так как он предназначен для фазовых портретов на плоскости.

Запуск из корня пособия:
    python python/bif_task68.py          # все рисунки
    python python/bif_task68.py p1 p5    # только указанные
Результат записывается в images/ в формате PDF.
"""
import os
import sys
import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bif_chapter_figures import (plt, STABLE, UNSTABLE, TRAJ, save, eq_point,  # noqa: E402
                                 flow_arrow, math_axes, phase_line)

BR_LW = 3.5


# ------------------------------------------------------------------ helpers
def roots(f, lo, hi, n=40001):
    """Все простые корни f на [lo, hi] (по смене знака) и точные нули сетки."""
    xs = np.linspace(lo, hi, n)
    v = f(xs)
    r = []
    for i in range(n - 1):
        if v[i] == 0:
            r.append(xs[i])
        elif v[i] * v[i + 1] < 0:
            r.append(brentq(f, xs[i], xs[i + 1]))
    return r


def kinds(f, eqs, h=1e-4):
    """Тип каждого состояния равновесия по знакам f слева и справа."""
    res = []
    for e in eqs:
        l, r = np.sign(f(e - h)), np.sign(f(e + h))
        if l > 0 and r < 0:
            res.append((e, "stable"))
        elif l < 0 and r > 0:
            res.append((e, "unstable"))
        elif l > 0 and r > 0:
            res.append((e, "semi_left"))     # притягивает слева
        else:
            res.append((e, "semi_right"))    # притягивает справа
    return res


def flows_for(f, eqs, lo, hi, gap=0.28, h=0.17):
    """Стрелки направления движения между соседними состояниями равновесия."""
    pts = [lo + 0.1] + sorted(eqs) + [hi - 0.2]
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        if b - a < gap:
            continue
        m = 0.5 * (a + b)
        d = np.sign(f(m))
        hh = min(h, 0.3 * (b - a))
        out.append((m - d * hh, m + d * hh))
    return out


def phase_lines(rows, name, L=2.0, size=None, label_dx=0.35, right=2.6):
    """rows: [(f, eqs_with_kinds, label)] --- столбец одномерных фазовых портретов."""
    size = size or (6.6, 0.62 * len(rows) + 0.3)
    fig, ax = plt.subplots(figsize=size)
    for i, (f, eqs, lab) in enumerate(rows):
        phase_line(ax, -i, eqs, flows_for(f, [e for e, _ in eqs], -L, L), (-L, L),
                   lab, label_x=L + label_dx)
    ax.text(L, -len(rows) + 0.45, r"$x$", ha="right", va="top")
    ax.set_xlim(-L - 0.1, L + right)
    ax.set_ylim(-len(rows) + 0.25, 0.45)
    ax.axis("off")
    save(fig, name)


def graphs(func, cases, name, xlim, ylim, size=(9.0, 2.6)):
    """Графики правой части с состояниями равновесия и направлением потока на оси x."""
    fig, axs = plt.subplots(1, len(cases), figsize=size)
    for ax, (p, lab) in zip(np.atleast_1d(axs), cases):
        f = lambda x, p=p: func(x, p)
        x = np.linspace(xlim[0] + 0.05, xlim[1] - 0.15, 600)
        ax.plot(x, f(x), color="k", lw=1.3)
        math_axes(ax, r"$x$", r"$\dot x$", xlim, ylim)
        eqs = kinds(f, roots(f, xlim[0], xlim[1]) or [])
        eqs = merge_double(f, eqs, xlim)
        for a, b in flows_for(f, [e for e, _ in eqs], xlim[0] + 0.05, xlim[1] - 0.1, gap=0.35):
            flow_arrow(ax, a, b, 0, color=TRAJ, ms=11)
        for e, k in eqs:
            eq_point(ax, e, 0, k)
        ax.text(0.5, -0.1, lab, transform=ax.transAxes, ha="center", va="top")
    fig.tight_layout(w_pad=2.0)
    save(fig, name)


def merge_double(f, eqs, xlim):
    """Добавить кратные корни (касание оси), которые не видны по смене знака."""
    xs = np.linspace(xlim[0], xlim[1], 40001)
    v = np.abs(f(xs))
    known = [e for e, _ in eqs]
    for i in range(1, len(xs) - 1):
        if v[i] < 1e-7 and v[i] <= v[i - 1] and v[i] <= v[i + 1]:
            if all(abs(xs[i] - e) > 1e-2 for e in known):
                known.append(xs[i])
                eqs += kinds(f, [xs[i]], h=1e-3)
    return eqs


def diagram(ax, branches, verticals, xlab, ylab, xlim, ylim):
    """Бифуркационная диаграмма на плоскости (параметр, x)."""
    for m, x, k in branches:
        ax.plot(m, x, color=STABLE if k == "stable" else UNSTABLE, lw=BR_LW,
                ls="-" if k == "stable" else (0, (5, 3)), zorder=3, solid_capstyle="butt")
    for p0, arrows in verticals:
        ax.plot([p0, p0], [ylim[0] + 0.08, ylim[1] - 0.08], color="0.6", lw=0.6, zorder=1)
        for a, b in arrows:
            ax.annotate("", xy=(p0, b), xytext=(p0, a),
                        arrowprops=dict(arrowstyle="-|>", color=TRAJ, lw=1.3,
                                        mutation_scale=13, shrinkA=0, shrinkB=0), zorder=4)
    math_axes(ax, xlab, ylab, xlim, ylim)


def vertical_flows(f, eqs, p0, lo, hi, gap=0.25, h=0.14):
    return (p0, flows_for(lambda x: f(x, p0), eqs, lo, hi, gap=gap, h=h))


def mini_line(ax, cx, cy, w, eqs_rel, f_sign, ms=7):
    """Маленький фазовый портрет (значок) в точке (cx, cy) двумерной диаграммы.
    eqs_rel: [(s, kind)], s in [-1, 1] --- относительное положение точки на отрезке."""
    ax.plot([cx - w, cx + w], [cy, cy], color="k", lw=0.9, zorder=5)
    pts = [-1.0] + [s for s, _ in eqs_rel] + [1.0]
    for a, b in zip(pts[:-1], pts[1:]):
        m = 0.5 * (a + b)
        d = f_sign(m)
        hh = 0.22 * (b - a)
        ax.annotate("", xy=(cx + w * (m + d * hh), cy), xytext=(cx + w * (m - d * hh), cy),
                    arrowprops=dict(arrowstyle="-|>", color="k", lw=0.9, mutation_scale=8,
                                    shrinkA=0, shrinkB=0), zorder=6)
    for s, k in eqs_rel:
        eq_point(ax, cx + w * s, cy, k, ms=ms, z=7)


def sign_from(eqs_rel, right_sign=-1):
    """Знак f на относительном отрезке по списку состояний равновесия (поток вправо/влево)."""
    xs = sorted(s for s, _ in eqs_rel)
    kd = dict(eqs_rel)

    def sgn(m):
        # справа от последней точки знак right_sign; каждая простая точка меняет знак
        s = right_sign
        for e in reversed(xs):
            if m < e and not kd[e].startswith("semi"):
                s = -s
        return s
    return sgn


# ------------------------------------------------------------------ (1) mu - x - e^{-x}
def f1(x, mu):
    return mu - x - np.exp(-x)


def p1():
    graphs(f1, [(0.6, r"$\mu<1$"), (1.0, r"$\mu=1$"), (1.6, r"$\mu>1$")],
           "bif_t68_1_graphs", xlim=(-2.0, 2.4), ylim=(-1.6, 1.0))
    # бифуркационная диаграмма: mu = x + e^{-x}
    fig, ax = plt.subplots(figsize=(4.4, 3.6))
    xs_u, xs_s = np.linspace(-1.15, 0, 200), np.linspace(0, 2.3, 200)
    br = [(xs_u + np.exp(-xs_u), xs_u, "unstable"), (xs_s + np.exp(-xs_s), xs_s, "stable")]
    vert = []
    for mu0 in (0.55, 1.8):
        eqs = roots(lambda x: f1(x, mu0), -3, 3)
        vert.append(vertical_flows(f1, eqs, mu0, -1.4, 2.5))
    diagram(ax, br, vert, r"$\mu$", r"$x$", (-0.3, 2.6), (-1.4, 2.5))
    eq_point(ax, 1.0, 0.0, "semi_right")   # точка бифуркации
    ax.text(1.03, -0.12, r"$1$", ha="left", va="top")
    save(fig, "bif_t68_1_diag")


# ------------------------------------------------------------------ (2) mu^2 x - x^3
def f2(x, mu):
    return mu ** 2 * x - x ** 3


def p2():
    rows = [(lambda x: f2(x, 1.0), [(-1.0, "stable"), (0.0, "unstable"), (1.0, "stable")],
             r"$\mu\neq0$"),
            (lambda x: f2(x, 0.0), [(0.0, "stable")], r"$\mu=0$")]
    phase_lines(rows, "bif_t68_2_pps", L=2.0, size=(5.8, 1.5))
    fig, ax = plt.subplots(figsize=(4.4, 3.6))
    m_n, m_p = np.linspace(-1.5, -0.0, 120), np.linspace(0.0, 1.5, 120)
    br = [(m_n, 0 * m_n, "unstable"), (m_p, 0 * m_p, "unstable"),
          (m_n, m_n, "stable"), (m_n, -m_n, "stable"), (m_p, m_p, "stable"), (m_p, -m_p, "stable")]
    vert = [vertical_flows(f2, [-1.0, 0.0, 1.0], m0, -1.6, 1.6, h=0.12) for m0 in (-1.0, 1.0)]
    diagram(ax, br, vert, r"$\mu$", r"$x$", (-1.6, 1.6), (-1.6, 1.6))
    eq_point(ax, 0, 0, "stable", ms=9)
    save(fig, "bif_t68_2_diag")


# ------------------------------------------------------------------ (3) mu^2 x + x^3
def f3(x, mu):
    return mu ** 2 * x + x ** 3


def p3():
    rows = [(lambda x: f3(x, 1.0), [(0.0, "unstable")], r"$\mu\neq0$"),
            (lambda x: f3(x, 0.0), [(0.0, "unstable")], r"$\mu=0$")]
    phase_lines(rows, "bif_t68_3_pps", L=2.0, size=(5.8, 1.5))
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    m = np.linspace(-1.5, 1.5, 200)
    vert = [vertical_flows(f3, [0.0], m0, -1.3, 1.3) for m0 in (-1.0, 0.6)]
    diagram(ax, [(m, 0 * m, "unstable")], vert, r"$\mu$", r"$x$", (-1.6, 1.6), (-1.3, 1.3))
    save(fig, "bif_t68_3_diag")


# ------------------------------------------------------------------ (4) mu^2 a x + 2 mu x^3 - x^5
def f4(x, mu, al):
    return mu ** 2 * al * x + 2 * mu * x ** 3 - x ** 5


def eqs4(mu, al):
    f = lambda x: f4(x, mu, al)
    r = [0.0]
    for y in (mu * (1 + np.sqrt(1 + al)), mu * (1 - np.sqrt(1 + al))) if al >= -1 else ():
        if y > 1e-12:
            r += [-np.sqrt(y), np.sqrt(y)]
    r = sorted(set(np.round(r, 12)))
    out = []
    for e in r:
        out += kinds(f, [e], h=1e-3)
    return f, out


def p4():
    cases = [((1, -2.0), r"$\alpha<-1,\ \mu>0$"),
             ((1, -1.0), r"$\alpha=-1,\ \mu>0$"),
             ((1, -0.75), r"$-1<\alpha<0,\ \mu>0$"),
             ((1, 0.0), r"$\alpha=0,\ \mu>0$"),
             ((1, 1.0), r"$\alpha>0,\ \mu>0$"),
             ((0, 1.0), r"$\mu=0$"),
             ((-1, -0.5), r"$\alpha\leq0,\ \mu<0$"),
             ((-1, 1.0), r"$\alpha>0,\ \mu<0$")]
    rows = []
    for (mu, al), lab in cases:
        f, eqs = eqs4(mu, al)
        rows.append((f, eqs, lab))
    phase_lines(rows, "bif_t68_4_pps", L=2.0, size=(7.2, 5.2), right=3.2)

    # двумерная бифуркационная диаграмма на плоскости (alpha, mu)
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    A, M = (-2.2, 1.8), (-1.6, 1.6)
    lw = 3.0
    ax.plot([-1, -1], [0, M[1] - 0.05], color="k", lw=lw, zorder=3)
    ax.plot([-1, A[1] - 0.05], [0, 0], color="k", lw=lw, zorder=3)
    ax.plot([0, 0], [M[0] + 0.05, M[1] - 0.05], color="k", lw=lw, zorder=3)
    math_axes(ax, r"$\alpha$", r"$\mu$", A, M)
    ax.spines["left"].set_position(("data", 0))
    ax.text(-1.03, -0.08, r"$-1$", ha="right", va="top")
    ax.set_xlim(*A)
    ax.set_ylim(*M)
    # значки фазовых портретов в областях
    icons = [((-1.65, 0.75), [(0, "stable")], "I"),
             ((-0.9, -0.85), [(0, "stable")], "I"),
             ((-0.5, 0.8), [(-0.8, "stable"), (-0.4, "unstable"), (0, "stable"),
                            (0.4, "unstable"), (0.8, "stable")], "II"),
             ((0.95, 0.8), [(-0.6, "stable"), (0, "unstable"), (0.6, "stable")], "III"),
             ((0.95, -0.85), [(-0.6, "stable"), (0, "unstable"), (0.6, "stable")], "III")]
    for (cx, cy), eqs, lab in icons:
        mini_line(ax, cx, cy, 0.42, eqs, sign_from(eqs))
        ax.text(cx, cy + 0.17, lab, ha="center", va="bottom", fontsize=12)
    save(fig, "bif_t68_4_diag")


# ------------------------------------------------------------------ (5) x(1-x^2) - a(1-e^{-bx})
def f5(x, a, b):
    return x * (1 - x ** 2) - a * (1 - np.exp(-b * x))


def a_sn(b):
    """Седлоузловая кривая: f = f_x = 0 при x != 0 (x > 0)."""
    def g(x):
        a = x * (1 - x ** 2) / (1 - np.exp(-b * x))
        return 1 - 3 * x ** 2 - a * b * np.exp(-b * x)
    xs = np.linspace(1e-3, 0.99, 4000)
    v = g(xs)
    i = np.where(v[:-1] * v[1:] < 0)[0][0]
    x = brentq(g, xs[i], xs[i + 1])
    return x * (1 - x ** 2) / (1 - np.exp(-b * x)), x


def p5():
    b = 2.0
    asn, xsn = a_sn(b)
    cases = [(0.3, r"$a<\frac{1}{b}$"), (0.5, r"$a=\frac{1}{b}$"), (0.58, r"$\frac{1}{b}<a<a_*(b)$"),
             (asn, r"$a=a_*(b)$"), (0.8, r"$a>a_*(b)$")]
    rows = []
    for a, lab in cases:
        f = lambda x, a=a: f5(x, a, b)
        r = roots(f, -1.9, 1.9)
        eqs = kinds(f, r, h=1e-3)
        if abs(a - 0.5) < 1e-12:            # x = 0 --- кратный корень (транскритическая)
            eqs = [e for e in eqs if abs(e[0]) > 1e-3] + kinds(f, [0.0], h=1e-3)
        if abs(a - asn) < 1e-12:            # x_* --- кратный корень (седлоузловая)
            eqs = [e for e in eqs if abs(e[0] - xsn) > 2e-2] + kinds(f, [xsn], h=1e-3)
        rows.append((f, eqs, lab))
    phase_lines(rows, "bif_t68_5_pps", L=1.6, size=(7.2, 3.4), right=2.9, label_dx=0.3)

    # диаграмма (a, x) при b = 2: x = 0 и кривая a = x(1-x^2)/(1-e^{-bx})
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    xs = np.concatenate([np.linspace(-0.995, -1e-3, 400), np.linspace(1e-3, 0.995, 400)])
    av = xs * (1 - xs ** 2) / (1 - np.exp(-b * xs))
    fx = 1 - 3 * xs ** 2 - av * b * np.exp(-b * xs)
    br = []
    for mask, k in ((fx < 0, "stable"), (fx > 0, "unstable")):
        m = np.where(mask, av, np.nan)
        br.append((m, xs, k))
    a0, a1 = np.linspace(0, 1 / b, 50), np.linspace(1 / b, 1.0, 50)
    br += [(a0, 0 * a0, "unstable"), (a1, 0 * a1, "stable")]
    vert = []
    for a_ in (0.25, 0.9):
        r = roots(lambda x: f5(x, a_, b), -1.4, 1.4)
        vert.append((a_, flows_for(lambda x: f5(x, a_, b), r, -1.25, 1.25, gap=0.2, h=0.1)))
    diagram(ax, br, vert, r"$a$", r"$x$", (-0.08, 1.05), (-1.25, 1.25))
    ax.plot([1 / b, 1 / b], [0, -0.05], color="k", lw=0.8)
    ax.text(1 / b, -0.08, r"$\frac{1}{b}$", ha="center", va="top")
    ax.plot([asn, asn], [0, -0.05], color="k", lw=0.8)
    ax.text(asn + 0.02, -0.08, r"$a_*$", ha="left", va="top")
    eq_point(ax, asn, xsn, "semi_right", ms=9)
    save(fig, "bif_t68_5_diag_b2")

    # двумерная диаграмма на плоскости (a, b), a, b > 0
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    bs = np.linspace(0.25, 6.0, 120)
    sn = np.array([a_sn(bb)[0] for bb in bs])
    ax.plot(1 / bs, bs, color="k", lw=3.0, zorder=3, label=r"$ab=1$ (транскритическая)")
    ax.plot(sn, bs, color="k", lw=3.0, ls=(0, (4, 2)), zorder=3, label=r"$a=a_*(b)$ (седлоузловая)")
    ax.set_xlim(0, 2.2)
    ax.set_ylim(0, 6.2)
    ax.set_xlabel(r"$a$")
    ax.set_ylabel(r"$b$", rotation=0)
    ax.legend(loc="upper right", fontsize=10, frameon=False)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    icons = [((0.33, 1.45), [(-0.6, "stable"), (0, "unstable"), (0.6, "stable")], "I", None),
             ((1.15, 4.6), [(-0.0, "stable"), (0.4, "unstable"), (0.8, "stable")], "II", (0.3, 5.4)),
             ((1.55, 2.6), [(0, "stable")], "III", None)]
    for (cx, cy), eqs, lab, target in icons:
        mini_line(ax, cx, cy, 0.24, eqs, sign_from(eqs))
        ax.text(cx, cy + 0.2, lab, ha="center", va="bottom", fontsize=12)
        if target:
            ax.annotate("", xy=target, xytext=(cx - 0.3, cy + 0.25),
                        arrowprops=dict(arrowstyle="-|>", color="0.3", lw=0.9, mutation_scale=10))
    save(fig, "bif_t68_5_diag_ab")


FIGS = {"p1": p1, "p2": p2, "p3": p3, "p4": p4, "p5": p5}

if __name__ == "__main__":
    for n in sys.argv[1:] or list(FIGS):
        FIGS[n]()
