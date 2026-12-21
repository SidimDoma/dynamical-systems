from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from phase_portrait import PhasePortrait, InitialCondition


def axes():
    return (r"\draw[->] (-3.5,0)--(3.5,0) node[right] {$x_1$};"
            r"\draw[->] (0,-2.65)--(0,2.65) node[above] {$x_2$};")


def save(number, body, fig=None):
    engine = shutil.which("xelatex") or "pdflatex"
    tex = (r"\documentclass[tikz,border=4pt,12pt]{standalone}"
           r"\usetikzlibrary{arrows.meta}"
           r"\begin{document}\begin{tikzpicture}[>=Stealth]"
           + body + r"\end{tikzpicture}\end{document}")
    out = ROOT / "images" / f"ds4-{number}.pdf"
    out.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        if fig is not None:
            fig.savefig(Path(work) / "lines.pdf")
            plt.close(fig)
        src = Path(work) / "plot.tex"
        src.write_text(tex, encoding="utf-8")
        subprocess.run([engine, "-halt-on-error",
                        "-interaction=batchmode", src.name],
                       cwd=work, check=True)
        shutil.copyfile(Path(work) / "plot.pdf", out)


def portrait(system, w=1.6, h=1.6, width=3.1):
    p = PhasePortrait(system)
    p.fig.set_size_inches(width, width*h/w)
    p.ax.set_position([0, 0, 1, 1])
    p.ax.set(xlim=(-w, w), ylim=(-h, h))
    p.ax.set_axis_off()
    for tip in [(w, 0), (0, h)]:
        p.ax.annotate("", tip, (-tip[0], -tip[1]),
                      arrowprops=dict(arrowstyle="->", lw=0.75))
    return p


def finish(p, number, fixed):
    for note in p.ax.texts:
        if getattr(note, "arrow_patch", None) is not None:
            note.set_fontsize(16)
            note.arrow_patch.set_linewidth(1.3)
            note.arrowprops["mutation_scale"] = 16
    for point, stable in fixed:
        p.plot_equilibrium(point, is_stable=stable)
        marker = p.ax.collections[-1]
        marker.set_sizes([84])
        marker.set_zorder(8)
        if not stable:
            marker.set_facecolor("red")
            marker.set_edgecolor("red")
            marker.set_linewidth(2.2)
    body = (r"\node[inner sep=0pt] (P) {\includegraphics{lines.pdf}};"
            r"\node[right] at (P.east) {$x_1$};"
            r"\node[above] at (P.north) {$x_2$};")
    save(number, body, p.fig)


def flow(p, point, duration):
    times = np.linspace(0, duration, 500)
    ic = InitialCondition(point, t_eval=times,
                          rtol=1e-9, atol=1e-11)
    p.plot_trajectories([ic])


def cycle(t, state):
    x, y = state
    a = 1 - x*x - y*y
    return np.array([-y + a*x, x + a*y])


def ring(p, color):
    theta = np.linspace(0, 2*np.pi, 721)
    p.plot_trajectory([np.cos(theta), np.sin(theta)],
                      color=color, arrow_color="black",
                      number_of_arrow=3)
    p.ax.lines[-1].set_linewidth(2.6)


def loop(t, state):
    x, y = state
    return cycle(t, state) * ((x-1)**2 + y*y)


def pendulum(number, mu):
    def system(t, state):
        return [state[1], mu-np.sin(state[0])]

    def potential(x):
        return -np.cos(x) - mu*x

    from scipy.optimize import brentq
    a = np.arcsin(mu)
    b = np.pi-a
    p = portrait(system, 4.1, 2.45, 4.9)
    for f in [0.16, 0.45, 0.75, 1]:
        energy = potential(a) + f*(potential(b)-potential(a))
        def level(x):
            return potential(x)-energy
        left = brentq(level, b-2*np.pi, a)
        right = b if f == 1 else brentq(level, a, b)
        x = np.linspace(left, right, 701)
        y = np.sqrt(np.maximum(0, -2*level(x)))
        y[[0, -1]] = 0
        if mu and f == 1:
            p.ax.fill_between(x, -y, y, color="0.91", zorder=-1)
        for side in [1, -1]:
            p.plot_trajectory([x[::side], side*y[::side]])
            p.ax.lines[-1].set_linewidth(2 if f == 1 else 1)
    fixed = [((a, 0), True), ((b, 0), False)]
    if not mu:
        fixed.append(((-np.pi, 0), False))
    finish(p, number, fixed)
