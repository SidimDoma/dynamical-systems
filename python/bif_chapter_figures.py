"""Векторные рисунки к разделам главы "Бифуркации динамических систем"
(топологическая эквивалентность, седлоузловая, транскритическая и вилкообразная бифуркации).

Фазовые портреты на плоскости строятся отдельно, модулем phase_portrait.py
(см. python/bif_phase_portraits.py). Здесь --- одномерные графики, фазовые прямые,
бифуркационные диаграммы и схематические рисунки.

Соглашения: устойчивые состояния равновесия и циклы --- зелёные,
неустойчивые --- красные, полуустойчивые --- наполовину зелёные, наполовину красные;
траектории --- синие со стрелками направления движения; на фазовой плоскости оси x_1, x_2.

Запуск из корня пособия:
    python python/bif_chapter_figures.py          # все рисунки
    python python/bif_chapter_figures.py mu_x foci  # только указанные
Результат записывается в images/ в формате PDF.
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 12,
    "mathtext.fontset": "cm",
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
})

STABLE = "green"       # как в phase_portrait.py
UNSTABLE = "red"
TRAJ = "black"
GRAY = "0.55"


# ------------------------------------------------------------------ helpers
def save(fig, name):
    fig.savefig(f"images/{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("images/" + name + ".pdf")


def eq_point(ax, x, y, kind, ms=11, z=6):
    """kind: 'stable' | 'unstable' | 'semi_left' (устойчив слева) | 'semi_right'."""
    if kind in ("stable", "unstable"):
        c = STABLE if kind == "stable" else UNSTABLE
        ax.plot(x, y, "o", ms=ms, color=c, mec="k", mew=0.8, zorder=z)
        return
    # полуустойчивое: половина зелёная, половина красная
    r = ms / 2
    left, right = (STABLE, UNSTABLE) if kind == "semi_left" else (UNSTABLE, STABLE)
    ax.plot(x, y, marker=matplotlib.markers.MarkerStyle("o", fillstyle="left"),
            ms=ms, color=left, markerfacecoloralt=right, mec="k", mew=0.8, zorder=z)


def arrow_on(ax, xs, ys, k, color=TRAJ, lw=1.1, ms=11, step=1):
    k = int(np.clip(k, 0, len(xs) - 1 - step))
    ax.annotate("", xy=(xs[k + step], ys[k + step]), xytext=(xs[k], ys[k]),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                mutation_scale=ms, shrinkA=0, shrinkB=0), zorder=5)


def flow_arrow(ax, x0, x1, y=0.0, color="k", ms=13):
    ax.annotate("", xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3,
                                mutation_scale=ms, shrinkA=0, shrinkB=0), zorder=4)


def math_axes(ax, xlab, ylab, xlim, ylim, ticks=False):
    """Оси, проходящие через начало координат, со стрелками на концах."""
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_position("zero")
    ax.spines["bottom"].set_position("zero")
    ax.plot(1, 0, ">k", transform=ax.get_yaxis_transform(), clip_on=False, ms=4)
    ax.plot(0, 1, "^k", transform=ax.get_xaxis_transform(), clip_on=False, ms=4)
    ax.set_xlabel(xlab, loc="right", labelpad=0)
    ax.set_ylabel(ylab, loc="top", rotation=0, labelpad=0)
    ax.xaxis.set_label_coords(1.0, -0.02 + (0 - ylim[0]) / (ylim[1] - ylim[0]) - 0.06,
                              transform=ax.transAxes)
    ax.yaxis.set_label_coords((0 - xlim[0]) / (xlim[1] - xlim[0]) - 0.06, 1.0,
                              transform=ax.transAxes)
    if not ticks:
        ax.set_xticks([])
        ax.set_yticks([])


def phase_line(ax, y, eqs, flows, xlim, label=None, label_x=None, lw=1.0):
    """Одномерный фазовый портрет на прямой y = const.
    eqs: [(x, kind)], flows: [(x_from, x_to)] --- стрелки направления."""
    ax.plot(xlim, [y, y], color="k", lw=lw, zorder=1)
    ax.plot(xlim[1], y, ">k", ms=4, clip_on=False)
    for a, b in flows:
        flow_arrow(ax, a, b, y)
    for x, kind in eqs:
        eq_point(ax, x, y, kind)
    if label:
        ax.text(label_x if label_x is not None else xlim[1] + 0.25, y, label,
                va="center", ha="left")


# ------------------------------------------------------------------ figures
def homeomorphism_action():
    fig, ax = plt.subplots(figsize=(5.2, 2.7))
    s = np.linspace(0, 1, 200)
    c1 = np.array([0.2 + 1.6 * s, 0.4 + 1.5 * s - 0.5 * s ** 2])   # phi^t(u0)
    c2 = np.array([3.0 + 1.9 * s, 0.1 + 0.9 * np.sin(1.4 * s) + 0.3 * s])  # psi^t(H(u0))
    for c in (c1, c2):
        ax.plot(c[0], c[1], color=TRAJ, lw=1.4)
        arrow_on(ax, c[0], c[1], 110, step=5)
    ax.plot(*c1[:, 0], "o", color="k", ms=4)
    ax.plot(*c2[:, 0], "o", color="k", ms=4)
    ax.text(c1[0, 0] - 0.05, c1[1, 0] - 0.2, r"$u_0$", ha="center", va="top")
    ax.text(c2[0, 0] + 0.05, c2[1, 0] - 0.2, r"$H(u_0)$", ha="center", va="top")
    ax.text(c1[0, -1] - 0.05, c1[1, -1] + 0.12, r"$\varphi^t(u_0)$", ha="center", va="bottom")
    ax.text(c2[0, -1] + 0.05, c2[1, -1] + 0.12, r"$\psi^t(H(u_0))$", ha="center", va="bottom")
    ax.annotate("", xy=(3.0, 1.15), xytext=(2.05, 1.15),
                arrowprops=dict(arrowstyle="-|>", lw=1.1, color="k", mutation_scale=12,
                                connectionstyle="arc3,rad=-0.25"))
    ax.text(2.55, 1.42, r"$H$", ha="center")
    ax.set_xlim(-0.2, 5.4)
    ax.set_ylim(-0.4, 1.9)
    ax.set_aspect("equal")
    ax.axis("off")
    save(fig, "bif_homeomorphism_action")


def mu_x():
    fig, axs = plt.subplots(1, 3, figsize=(9.0, 1.3))
    L = 2.0
    for ax, mu in zip(axs, (-1, 0, 1)):
        ax.plot([-L, L], [0, 0], color="k", lw=1.0)
        ax.plot(L, 0, ">k", ms=4, clip_on=False)
        ax.text(L, -0.35, r"$x$", ha="right", va="top")
        if mu < 0:
            flow_arrow(ax, -1.6, -0.8); flow_arrow(ax, 1.6, 0.8)
            eq_point(ax, 0, 0, "stable")
            lab = r"$\mu<0$"
        elif mu > 0:
            flow_arrow(ax, -0.4, -1.2); flow_arrow(ax, 0.4, 1.2)
            eq_point(ax, 0, 0, "unstable")
            lab = r"$\mu>0$"
        else:
            for x in np.linspace(-1.8, 1.8, 19):
                ax.plot(x, 0, "o", ms=4, color=STABLE, mec="k", mew=0.4)
            lab = r"$\mu=0$"
        ax.text(0, -0.55, lab, ha="center", va="top")
        ax.set_xlim(-L - 0.1, L + 0.1)
        ax.set_ylim(-1.0, 0.4)
        ax.axis("off")
    save(fig, "bif_mu_x")


def cycles_fold():
    """Рис. 4 (верхний ряд): графики r_dot(r) = mur + r^3 - r^5. Фазовые портреты --- в bif_phase_portraits.py."""
    mus = (-0.35, -0.25, -0.15)
    labels = (r"$\mu<\mu_c$", r"$\mu=\mu_c$", r"$\mu_c<\mu<0$")
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 2.6))
    r = np.linspace(0, 1.03, 400)
    for ax, mu, lab in zip(axs, mus, labels):
        ax.plot(r, mu * r + r ** 3 - r ** 5, color="k", lw=1.5)
        math_axes(ax, r"$r$", r"$\dot r$", (-0.08, 1.15), (-0.45, 0.12))
        D = 1 + 4 * mu
        eq_point(ax, 0, 0, "stable")
        if D > 1e-12:
            eq_point(ax, np.sqrt((1 - np.sqrt(D)) / 2), 0, "unstable")
            eq_point(ax, np.sqrt((1 + np.sqrt(D)) / 2), 0, "stable")
        elif abs(D) <= 1e-12:
            eq_point(ax, np.sqrt(0.5), 0, "semi_right")
        ax.text(0.5, -0.1, lab, transform=ax.transAxes, ha="center", va="top")
    fig.tight_layout(w_pad=2.0)
    save(fig, "bif_cycles_fold_graphs")


def rhs_graphs(func, mus, eqs_of_mu, name, ylim, xlim=(-1.6, 1.6)):
    """Графики правой части x_dot = f(x, mu) с состояниями равновесия и направлением потока."""
    fig, axs = plt.subplots(1, 3, figsize=(9.0, 2.6))
    x = np.linspace(xlim[0] + 0.05, xlim[1] - 0.15, 400)
    for ax, (mu, lab) in zip(axs, mus):
        y = func(x, mu)
        ax.plot(x, y, color="k", lw=1.3)
        math_axes(ax, r"$x$", r"$\dot x$", xlim, ylim)
        # стрелки направления движения на оси x
        eqx = sorted(e for e, _ in eqs_of_mu(mu))
        bounds = [xlim[0] + 0.05] + eqx + [xlim[1] - 0.25]
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b - a < 0.25:
                continue
            m = 0.5 * (a + b)
            d = np.sign(func(np.array([m]), mu)[0])
            h = min(0.25, 0.3 * (b - a))
            flow_arrow(ax, m - d * h, m + d * h, 0, color=TRAJ, ms=11)
        for e, k in eqs_of_mu(mu):
            eq_point(ax, e, 0, k)
        ax.text(0.5, -0.12, lab, transform=ax.transAxes, ha="center", va="top")
    fig.tight_layout(w_pad=2.0)
    save(fig, name)


def saddlenode_graphs():
    def eqs(mu):
        if mu < 0:
            s = np.sqrt(-mu)
            return [(-s, "stable"), (s, "unstable")]
        if mu == 0:
            return [(0.0, "semi_left")]
        return []
    rhs_graphs(lambda x, mu: mu + x ** 2,
               [(-0.8, r"$\mu<0$"), (0.0, r"$\mu=0$"), (0.8, r"$\mu>0$")],
               eqs, "bif_saddlenode_graphs", (-1.1, 2.9))


def saddlenode_pps():
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    L = 2.0
    rows = [(-1.0, r"$\mu<0$"), (-0.25, r"$\mu<0$"), (0.0, r"$\mu=0$"), (0.6, r"$\mu>0$")]
    for i, (mu, lab) in enumerate(rows):
        y = -i
        if mu < 0:
            s = np.sqrt(-mu)
            eqs = [(-s, "stable"), (s, "unstable")]
            flows = [(-L + 0.15, -s - 0.3), (s + 0.3, L - 0.2)]
            if 2 * s > 0.6:
                flows.append((0.25 * s, -0.25 * s))
        elif mu == 0:
            eqs = [(0.0, "semi_left")]
            flows = [(-L + 0.15, -0.6), (0.4, L - 0.2)]
        else:
            eqs = []
            flows = [(-L + 0.15, -0.5), (0.5, L - 0.2)]
        phase_line(ax, y, eqs, flows, (-L, L), lab, label_x=L + 0.35)
    ax.text(0, -len(rows) + 0.35, r"$x$", ha="center", va="top")
    ax.set_xlim(-L - 0.1, L + 1.3)
    ax.set_ylim(-len(rows) + 0.2, 0.4)
    ax.axis("off")
    save(fig, "bif_saddlenode_pps")


def bif_diagram(branches, flows_at, name, xlim=(-1.6, 1.6), ylim=(-1.6, 1.6), size=(4.0, 3.6)):
    """branches: [(mu_array, x_array, 'stable'|'unstable')];
    flows_at: [(mu0, [(x_from, x_to), ...])] --- одномерные фазовые портреты на вертикалях."""
    fig, ax = plt.subplots(figsize=size)
    for m, x, k in branches:
        ax.plot(m, x, color=STABLE if k == "stable" else UNSTABLE,
                lw=3.5, ls="-" if k == "stable" else (0, (5, 3)), zorder=3)
    for mu0, arrows in flows_at:
        ax.plot([mu0, mu0], [ylim[0] + 0.1, ylim[1] - 0.1], color="0.6", lw=0.6, zorder=1)
        for a, b in arrows:
            ax.annotate("", xy=(mu0, b), xytext=(mu0, a),
                        arrowprops=dict(arrowstyle="-|>", color=TRAJ, lw=1.3,
                                        mutation_scale=13, shrinkA=0, shrinkB=0), zorder=4)
    math_axes(ax, r"$\mu$", r"$x$", xlim, ylim)
    save(fig, name)


def _arrows_between(points, f, mu0, lo, hi, h=0.2):
    pts = [lo] + sorted(points) + [hi]
    res = []
    for a, b in zip(pts[:-1], pts[1:]):
        if b - a < 0.3:
            continue
        m = 0.5 * (a + b)
        d = np.sign(f(m, mu0))
        res.append((m - d * h, m + d * h))
    return res


def diagram_saddlenode():
    m = np.linspace(-1.5, 0, 300)
    br = [(m, -np.sqrt(-m), "stable"), (m, np.sqrt(-m), "unstable")]
    f = lambda x, mu: mu + x ** 2
    fl = []
    for mu0 in (-1.1, -0.45, 0.5, 1.1):
        pts = [-np.sqrt(-mu0), np.sqrt(-mu0)] if mu0 < 0 else []
        fl.append((mu0, _arrows_between(pts, f, mu0, -1.5, 1.5)))
    bif_diagram(br, fl, "bif_diagram_saddlenode")


def diagram_transcrit():
    mn, mp = np.linspace(-1.5, 0, 100), np.linspace(0, 1.5, 100)
    br = [(mn, 0 * mn, "stable"), (mp, 0 * mp, "unstable"),
          (mn, mn, "unstable"), (mp, mp, "stable")]
    f = lambda x, mu: mu * x - x ** 2
    fl = [(mu0, _arrows_between([0.0, mu0], f, mu0, -1.5, 1.5)) for mu0 in (-1.0, 1.0)]
    bif_diagram(br, fl, "bif_diagram_transcrit")


def diagram_pitchfork(sign, name):
    mn, mp = np.linspace(-1.5, 0, 150), np.linspace(0, 1.5, 150)
    f = lambda x, mu: mu * x + sign * x ** 3
    if sign < 0:   # суперкритическая
        br = [(mn, 0 * mn, "stable"), (mp, 0 * mp, "unstable"),
              (mp, np.sqrt(mp), "stable"), (mp, -np.sqrt(mp), "stable")]
        fl = [(-1.0, _arrows_between([0.0], f, -1.0, -1.5, 1.5)),
              (1.0, _arrows_between([0.0, 1.0, -1.0], f, 1.0, -1.5, 1.5, h=0.12))]
    else:          # субкритическая
        br = [(mn, 0 * mn, "stable"), (mp, 0 * mp, "unstable"),
              (mn, np.sqrt(-mn), "unstable"), (mn, -np.sqrt(-mn), "unstable")]
        fl = [(-1.0, _arrows_between([0.0, 1.0, -1.0], f, -1.0, -1.5, 1.5, h=0.12)),
              (1.0, _arrows_between([0.0], f, 1.0, -1.5, 1.5))]
    bif_diagram(br, fl, name)


def transcrit_graphs():
    def eqs(mu):
        if mu < 0:
            return [(0.0, "stable"), (mu, "unstable")]
        if mu == 0:
            return [(0.0, "semi_right")]
        return [(0.0, "unstable"), (mu, "stable")]
    rhs_graphs(lambda x, mu: mu * x - x ** 2,
               [(-0.8, r"$\mu<0$"), (0.0, r"$\mu=0$"), (0.8, r"$\mu>0$")],
               eqs, "bif_transcrit_graphs", (-2.4, 0.9))


def pitchfork_graphs():
    def eqs_super(mu):
        if mu <= 0:
            return [(0.0, "stable")]
        s = np.sqrt(mu)
        return [(0.0, "unstable"), (-s, "stable"), (s, "stable")]

    def eqs_sub(mu):
        if mu >= 0:
            return [(0.0, "unstable")]
        s = np.sqrt(-mu)
        return [(0.0, "stable"), (-s, "unstable"), (s, "unstable")]
    mus = [(-0.8, r"$\mu<0$"), (0.0, r"$\mu=0$"), (0.8, r"$\mu>0$")]
    rhs_graphs(lambda x, mu: mu * x - x ** 3, mus, eqs_super,
               "bif_pitchfork_super_graphs", (-1.6, 1.6))
    rhs_graphs(lambda x, mu: mu * x + x ** 3, mus, eqs_sub,
               "bif_pitchfork_sub_graphs", (-1.6, 1.6))


def lemma_saddlenode():
    fig, ax = plt.subplots(figsize=(3.8, 3.6))
    y = np.linspace(-1.25, 1.15, 400)
    g = -y ** 2 + 0.2 * y ** 3
    ax.plot(g, y, color="k", lw=1.4)
    alpha = -0.55
    # корни g(y) = alpha
    roots = np.roots([0.2, -1, 0, -alpha])
    roots = sorted(r.real for r in roots if abs(r.imag) < 1e-9 and -1.3 < r.real < 1.2)
    ax.plot([alpha, alpha], [-1.3, 1.2], color=GRAY, lw=0.8, ls="--")
    eq_point(ax, alpha, roots[0], "stable")
    eq_point(ax, alpha, roots[1], "unstable")
    ax.text(alpha + 0.06, roots[1] + 0.05, r"$y_+(\alpha)$", ha="left", va="bottom")
    ax.text(alpha + 0.06, roots[0] - 0.05, r"$y_-(\alpha)$", ha="left", va="top")
    ax.text(alpha, 0.03, r"$\alpha$", ha="right", va="bottom")
    ax.text(-1.55, 1.05, r"$\mu=g(y)$", ha="left", va="center")
    math_axes(ax, r"$\mu$", r"$y$", (-1.7, 0.5), (-1.35, 1.3))
    save(fig, "bif_lemma_saddlenode")


FIGS = {
    "homeo": homeomorphism_action,
    "mu_x": mu_x,
    "cycles": cycles_fold,
    "sn_graphs": saddlenode_graphs,
    "sn_pps": saddlenode_pps,
    "sn_diag": diagram_saddlenode,
    "tc_graphs": transcrit_graphs,
    "tc_diag": diagram_transcrit,
    "pf_graphs": pitchfork_graphs,
    "pf_diag": lambda: (diagram_pitchfork(-1, "bif_diagram_pitchfork_super"),
                        diagram_pitchfork(+1, "bif_diagram_pitchfork_sub")),
    "lemma": lemma_saddlenode,
}

if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGS)
    for n in names:
        FIGS[n]()
