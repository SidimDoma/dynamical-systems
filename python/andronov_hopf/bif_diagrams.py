"""Draw the supercritical and subcritical Andronov--Hopf bifurcation diagrams.

The lecture figures set the layout: vertical axis x, horizontal axis mu,
and the oblique axis y. Cross-sections of the cycle paraboloid are drawn as
upright ellipses, as on the lecture figures. The paraboloid opens to the
right when the bifurcation is supercritical and to the left when it is
subcritical. Stable objects are green and unstable objects are red.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "images")
LECTURE = os.path.join(HERE, "..", "lecture-images")
COMPARE = os.path.join(HERE, "..", "bif-diagrams-old-vs-new.pdf")

GREEN = "#1a7f37"
RED = "#c62828"
TRAJ = "#222222"
AXIS = "#1c1c1c"
FRAME = "#333333"

# Schematic scales taken from the lecture drawings: tall upright ellipses,
# a short stable or unstable side, and a long oblique y-axis.
PHASE = 2.20
Y_WIDTH = 0.52
MU_SCALE = 2.70

plt.rcParams.update(
    {
        "mathtext.fontset": "cm",
        "font.family": "serif",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def cycle_radius(kind, mu):
    if kind == "super" and mu > 1e-9:
        return float(np.sqrt(mu))
    if kind == "sub" and mu < -1e-9:
        return float(np.sqrt(-mu))
    return None


def equilibrium_stable(kind, mu):
    if kind == "super":
        return mu <= 1e-12
    return mu < -1e-12


def cycles_stable(kind):
    return kind == "super"


def project(mu, x, y):
    """Upright phase-plane slices, matching the lecture ellipses.

    x is vertical. y sets the horizontal width of each slice. The oblique
    y-axis is drawn separately, as on the lecture figures.
    """
    mu = np.asarray(mu, dtype=float)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return MU_SCALE * mu + Y_WIDTH * y, PHASE * x


def ring(radius, n=240):
    th = np.linspace(0.0, 2.0 * np.pi, n)
    return radius * np.cos(th), radius * np.sin(th)


def spiral(r0, r1, th0, turns, n=None):
    """One continuous arc whose radius moves steadily from r0 to r1."""
    span = abs(turns) * 2.0 * np.pi
    if n is None:
        n = max(36, int(span / 0.035))
    ts = np.linspace(0.0, 1.0, n)
    ease = ts * ts * (3.0 - 2.0 * ts)
    radius = r0 + (r1 - r0) * ease
    ang = th0 + np.sign(turns) * span * ts
    return radius * np.cos(ang), radius * np.sin(ang)


def add_arrow(ax, sx, sy, downward=True, at=0.55):
    """Place one complete arrow on a trajectory, pointing as on the lecture figure."""
    if sx.size < 20:
        return
    i = int(np.clip(round(at * (sx.size - 1)), 8, sx.size - 8))
    # Prefer a nearby point whose tangent has the lecture direction and sits off the axis.
    best = None
    for k in range(max(8, i - 18), min(sx.size - 8, i + 18)):
        j = max(0, k - 5)
        dy = float(sy[k] - sy[j])
        if abs(float(sy[k])) < 0.16:
            continue
        if downward and dy >= -0.004:
            continue
        if (not downward) and dy <= 0.004:
            continue
        score = abs(k - i)
        if best is None or score < best[0]:
            best = (score, k)
    if best is not None:
        i = best[1]
    j = max(0, i - 5)
    dx = float(sx[i] - sx[j])
    dy = float(sy[i] - sy[j])
    norm = float(np.hypot(dx, dy))
    if norm < 1e-6:
        return
    ux, uy = dx / norm, dy / norm
    px, py = -uy, ux
    tip = np.array([sx[i], sy[i]])
    length = 0.15
    width = 0.07
    base = tip - length * np.array([ux, uy])
    triangle = np.vstack(
        [
            tip,
            base + width * np.array([px, py]),
            base - width * np.array([px, py]),
        ]
    )
    ax.add_patch(
        Polygon(triangle, closed=True, facecolor=TRAJ, edgecolor=TRAJ, lw=0.3, zorder=7)
    )


def plot_curve(ax, mu, xs, ys, lw=1.05):
    sx, sy = project(np.full(xs.size, mu), xs, ys)
    ax.plot(sx, sy, color=TRAJ, lw=lw, solid_capstyle="round", zorder=5)
    return sx, sy


def draw_paraboloid(ax, kind, mu_rim):
    color = GREEN if cycles_stable(kind) else RED
    mus = np.linspace(0.0, mu_rim, 160)
    upper_x = []
    upper_y = []
    lower_x = []
    lower_y = []
    for mu in mus:
        rad = cycle_radius(kind, float(mu)) or 0.0
        sx_u, sy_u = project(mu, rad, 0.0)
        sx_l, sy_l = project(mu, -rad, 0.0)
        upper_x.append(float(sx_u))
        upper_y.append(float(sy_u))
        lower_x.append(float(sx_l))
        lower_y.append(float(sy_l))
    ax.plot(upper_x, upper_y, color=color, lw=1.85, solid_capstyle="round", zorder=3)
    ax.plot(lower_x, lower_y, color=color, lw=1.85, solid_capstyle="round", zorder=3)

    # Lecture figures: two small rings near the tip, one intermediate ring, and the rim.
    for frac, lw in ((0.045, 1.25), (0.11, 1.35), (0.52, 1.55), (1.0, 2.05)):
        mu = frac * mu_rim
        rad = cycle_radius(kind, float(mu)) or 0.0
        if rad < 0.04:
            continue
        xs, ys = ring(rad)
        sx, sy = project(np.full(xs.size, mu), xs, ys)
        ax.plot(sx, sy, color=color, lw=lw, zorder=4)


def draw_super_trajectories(ax):
    """Same trajectory planes as the supercritical lecture figure."""
    curves = []

    # mu < 0: stable focus, one inward spiral that fills the left plane.
    mu = -0.42
    xs, ys = spiral(0.36, 0.0, 1.20, -1.25)
    curves.append((plot_curve(ax, mu, xs, ys), 0.35))

    # Just after the bifurcation: arc outside the small cycles.
    mu = 0.08
    xs, ys = spiral(0.40, 0.30, 2.20, -0.85)
    curves.append((plot_curve(ax, mu, xs, ys), 0.45))

    # Intermediate plane: inner orbit leaves the unstable focus and meets the cycle.
    mu = 0.52
    rc = float(np.sqrt(mu))
    xs, ys = spiral(0.16, rc - 0.02, 0.90, -1.05)
    curves.append((plot_curve(ax, mu, xs, ys), 0.62))
    # Outer orbit approaches the same cycle from above, staying near the ellipse.
    xs, ys = spiral(rc + 0.06, rc + 0.01, 1.70, -0.72)
    curves.append((plot_curve(ax, mu, xs, ys), 0.40))

    for (sx, sy), at in curves:
        add_arrow(ax, sx, sy, downward=True, at=at)


def draw_sub_trajectories(ax):
    """Same trajectory planes as the subcritical lecture figure."""
    curves = []

    # Intermediate plane, mu < 0: cycle is unstable, focus is stable.
    mu = -0.52
    rc = float(np.sqrt(-mu))
    # Inner orbit winds from near the cycle into the stable focus.
    xs, ys = spiral(rc - 0.03, 0.12, 2.30, 1.05)
    curves.append((plot_curve(ax, mu, xs, ys), 0.55))
    # Outer orbit leaves the cycle, staying close to the ellipse.
    xs, ys = spiral(rc + 0.01, rc + 0.035, 1.15, 0.85)
    curves.append((plot_curve(ax, mu, xs, ys), 0.40))

    # Near the tip: one arc beside the small cycles.
    mu = -0.09
    xs, ys = spiral(0.34, 0.28, 1.90, 0.80)
    curves.append((plot_curve(ax, mu, xs, ys), 0.45))

    # mu > 0: unstable focus, one outgoing spiral.
    mu = 0.40
    xs, ys = spiral(0.03, 0.36, 1.10, 1.20)
    curves.append((plot_curve(ax, mu, xs, ys), 0.40))

    for (sx, sy), at in curves:
        add_arrow(ax, sx, sy, downward=False, at=at)


def draw_equilibrium(ax, kind, mu0, mu1):
    mus = np.linspace(mu0, mu1, 500)
    for chunk in (mus[mus <= 0.0], mus[mus >= 0.0]):
        if chunk.size < 2:
            continue
        mid = float(chunk[len(chunk) // 2])
        color = GREEN if equilibrium_stable(kind, mid) else RED
        sx, sy = project(chunk, np.zeros_like(chunk), np.zeros_like(chunk))
        ax.plot(sx, sy, color=color, lw=2.5, solid_capstyle="butt", zorder=6)


def axis_hit(ox, oy, dx, dy, frame):
    xmin, xmax, ymin, ymax = frame
    hits = []
    if abs(dx) > 1e-9:
        for edge in (xmin, xmax):
            t = (edge - ox) / dx
            yy = oy + t * dy
            if t > 0.04 and ymin - 1e-6 <= yy <= ymax + 1e-6:
                hits.append((t, edge, yy))
    if abs(dy) > 1e-9:
        for edge in (ymin, ymax):
            t = (edge - oy) / dy
            xx = ox + t * dx
            if t > 0.04 and xmin - 1e-6 <= xx <= xmax + 1e-6:
                hits.append((t, xx, edge))
    return min(hits, key=lambda item: item[0])


def content_frame(kind):
    pts = []
    mu_rim = 1.0 if kind == "super" else -1.0
    for mu in np.linspace(0.0, mu_rim, 40):
        rad = cycle_radius(kind, float(mu)) or 0.0
        xs, ys = ring(max(rad, 1e-3), n=48)
        sx, sy = project(np.full(xs.size, mu), xs, ys)
        pts.append(np.column_stack([sx, sy]))
    # Trajectory extents, sampled coarsely.
    for mu, rad in (
        ((-0.42, 0.42), (0.08, 0.42), (0.52, 0.82))
        if kind == "super"
        else ((-0.52, 0.84), (-0.09, 0.38), (0.40, 0.40))
    ):
        xs, ys = ring(rad, n=36)
        sx, sy = project(np.full(xs.size, mu), xs, ys)
        pts.append(np.column_stack([sx, sy]))
    mu0, mu1 = (-0.72, 1.22) if kind == "super" else (-1.22, 0.70)
    for mu in (mu0, mu1):
        sx, sy = project(mu, 0.0, 0.0)
        pts.append(np.array([[float(sx), float(sy)]]))
    # x-axis stays inside the window; the label sits above the frame.
    for x in (-0.42, 1.12):
        sx, sy = project(0.0, x, 0.0)
        pts.append(np.array([[float(sx), float(sy)]]))
    # Oblique y-axis ends just below the rim, as on the lecture figures.
    y_sign = -1.0 if kind == "super" else 1.0
    pts.append(np.array([[y_sign * 1.35, -2.38]]))
    arr = np.vstack(pts)
    pad = 0.08
    return (
        float(arr[:, 0].min()) - pad,
        float(arr[:, 0].max()) + pad,
        float(arr[:, 1].min()) - pad,
        float(arr[:, 1].max()) + pad,
    )


def draw_axes(ax, kind, frame):
    xmin, xmax, ymin, ymax = frame
    ox, oy = 0.0, 0.0
    ax.plot([xmin, xmax], [oy, oy], color=AXIS, lw=1.05, zorder=4)
    # Vertical axis runs through the window, shorter below the origin than above it.
    ax.plot([ox, ox], [max(ymin, -0.95), ymax], color=AXIS, lw=1.05, zorder=4)

    # Lecture direction: y goes down and left for the supercritical diagram,
    # and down and right for the subcritical diagram.
    if kind == "super":
        dx, dy = -0.55, -0.835
    else:
        dx, dy = 0.62, -0.785
    norm = float(np.hypot(dx, dy))
    dx, dy = dx / norm, dy / norm
    _t, hx, hy = axis_hit(ox, oy, dx, dy, frame)
    ax.plot([ox, hx], [oy, hy], color=AXIS, lw=1.05, zorder=4)

    ax.text(
        xmax + 0.14,
        oy,
        r"$\mu$",
        fontsize=18,
        ha="left",
        va="center",
        color=AXIS,
        clip_on=False,
        zorder=10,
    )
    ax.text(
        ox,
        ymax + 0.12,
        r"$x$",
        fontsize=18,
        ha="center",
        va="bottom",
        color=AXIS,
        clip_on=False,
        zorder=10,
    )
    lx = hx + 0.18 * dx
    ly = hy + 0.18 * dy
    ha = "left" if dx >= 0 else "right"
    va = "top" if dy <= 0 else "bottom"
    ax.text(lx, ly, r"$y$", fontsize=18, ha=ha, va=va, color=AXIS, clip_on=False, zorder=10)


def draw_diagram(kind, path):
    frame = content_frame(kind)
    fig, ax = plt.subplots(figsize=(6.7, 6.05))
    ax.set_aspect("equal")
    ax.axis("off")

    mu_rim = 1.0 if kind == "super" else -1.0
    draw_paraboloid(ax, kind, mu_rim)
    if kind == "super":
        draw_super_trajectories(ax)
        mu0, mu1 = -0.72, 1.22
    else:
        draw_sub_trajectories(ax)
        mu0, mu1 = -1.22, 0.70

    draw_axes(ax, kind, frame)
    draw_equilibrium(ax, kind, mu0, mu1)

    xmin, xmax, ymin, ymax = frame
    ax.plot(
        [xmin, xmax, xmax, xmin, xmin],
        [ymin, ymin, ymax, ymax, ymin],
        color=FRAME,
        lw=0.8,
        zorder=9,
    )
    ax.set_xlim(xmin - 0.58, xmax + 0.62)
    ax.set_ylim(ymin - 0.55, ymax + 0.46)
    fig.tight_layout(pad=0.15)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def make_comparison(super_new, sub_new):
    import pymupdf

    pairs = [
        (
            os.path.join(LECTURE, "bif_diagram_andronovhopf_super.pdf"),
            super_new,
            "Supercritical Andronov-Hopf diagram",
        ),
        (
            os.path.join(LECTURE, "bif_diagram_andronovhopf_sub.pdf"),
            sub_new,
            "Subcritical Andronov-Hopf diagram",
        ),
    ]
    out = pymupdf.open()
    for old_path, new_path, title in pairs:
        page = out.new_page(width=842, height=595)
        page.insert_text((36, 32), title, fontsize=13, fontname="times-roman")
        page.insert_text((36, 50), "lecture", fontsize=10, fontname="times-roman")
        page.insert_text((430, 50), "new", fontsize=10, fontname="times-roman")
        old = pymupdf.open(old_path)
        new = pymupdf.open(new_path)
        page.show_pdf_page(pymupdf.Rect(28, 64, 410, 560), old, 0)
        page.show_pdf_page(pymupdf.Rect(422, 64, 814, 560), new, 0)
        old.close()
        new.close()
    out.save(COMPARE)
    out.close()


def main():
    os.makedirs(OUT, exist_ok=True)
    super_path = os.path.join(OUT, "hopf_bif_diagram_andronovhopf_super.pdf")
    sub_path = os.path.join(OUT, "hopf_bif_diagram_andronovhopf_sub.pdf")
    draw_diagram("super", super_path)
    draw_diagram("sub", sub_path)
    if os.path.isdir(LECTURE):
        make_comparison(super_path, sub_path)
    print(super_path)
    print(sub_path)



if __name__ == "__main__":
    main()
