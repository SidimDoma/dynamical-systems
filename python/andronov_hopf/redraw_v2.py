"""Redraw generated Andronov--Hopf phase portraits.

Stable equilibria, stable cycles, and attracting sets are green.
Unstable equilibria, unstable cycles, and repelling sets are red.
Each trajectory is one continuous orbit, integrated until it leaves the
window or reaches an equilibrium. Slow spirals are followed into the
equilibrium so neighbouring turns do not close into a false cycle.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "images")
os.makedirs(OUT, exist_ok=True)

GREEN = "#1a7f37"
RED = "#c62828"
TRAJ = "#222222"
NOTES = {}


def _rhs(system):
    def wrapped(t, state):
        return system(state[0], state[1])

    return wrapped


def _stop_event(bounds, blow):
    xmin, xmax, ymin, ymax = bounds
    pad_x = 0.03 * (xmax - xmin)
    pad_y = 0.03 * (ymax - ymin)

    def event(t, z):
        x, y = z
        if (not np.isfinite(x)) or (not np.isfinite(y)):
            return -1.0
        if abs(x) > blow or abs(y) > blow:
            return -1.0
        inside = (xmin - pad_x) <= x <= (xmax + pad_x) and (ymin - pad_y) <= y <= (ymax + pad_y)
        return 1.0 if inside else -1.0

    event.terminal = True
    event.direction = -1.0
    return event


def _approach_event(points, radius):
    def event(t, z):
        if (not np.isfinite(z[0])) or (not np.isfinite(z[1])):
            return -1.0
        dist = min(np.hypot(z[0] - p[0], z[1] - p[1]) for p in points)
        return dist - radius

    event.terminal = True
    event.direction = -1.0
    return event


def _return_event(point, tol, min_time):
    x0, y0 = point

    def event(t, z):
        if abs(t) < min_time:
            return 1.0
        return np.hypot(z[0] - x0, z[1] - y0) - tol

    event.terminal = True
    event.direction = -1.0
    return event


def trim_angle(sampled, center, max_angle):
    if max_angle is None or sampled is None or sampled.shape[1] < 3:
        return sampled
    xs = sampled[0] - center[0]
    ys = sampled[1] - center[1]
    ang = np.unwrap(np.arctan2(ys, xs))
    turned = np.abs(ang - ang[0])
    hit = np.flatnonzero(turned >= max_angle)
    if hit.size == 0:
        return sampled
    cut = int(hit[0]) + 1
    if cut < 3:
        return sampled[:, :3]
    return sampled[:, :cut]


def _cycle_event(cycle_xy, radius):
    cx = cycle_xy[0]
    cy = cycle_xy[1]

    def event(t, z):
        if (not np.isfinite(z[0])) or (not np.isfinite(z[1])):
            return -1.0
        dist = float(np.min(np.hypot(cx - z[0], cy - z[1])))
        return dist - radius

    event.terminal = True
    event.direction = -1.0
    return event


def integrate_ray(system, point, t_end, bounds, blow, closed_tol=None, stop_points=None, stop_radius=None, cycle_xy=None, cycle_radius=None):
    events = [_stop_event(bounds, blow)]
    if closed_tol is not None:
        events.append(_return_event(point, closed_tol, 0.7))
    if stop_points and stop_radius is not None:
        start_dist = min(np.hypot(point[0] - p[0], point[1] - p[1]) for p in stop_points)
        if start_dist > stop_radius:
            events.append(_approach_event(stop_points, stop_radius))
    if cycle_xy is not None and cycle_radius is not None:
        start_cycle = float(np.min(np.hypot(cycle_xy[0] - point[0], cycle_xy[1] - point[1])))
        if start_cycle > cycle_radius:
            events.append(_cycle_event(cycle_xy, cycle_radius))
    sol = solve_ivp(
        _rhs(system),
        (0.0, t_end),
        point,
        events=events,
        dense_output=True,
        rtol=1e-6,
        atol=1e-8,
        max_step=0.04,
    )
    if sol.t.size < 2 or (not np.all(np.isfinite(sol.y))):
        return None
    span = abs(sol.t[-1] - sol.t[0])
    n = int(np.clip(span / 0.012, 48, 4000))
    ts = np.linspace(sol.t[0], sol.t[-1], n)
    try:
        sampled = sol.sol(ts)
    except Exception:
        sampled = sol.y
    if sampled.shape[1] < 2:
        return None
    return sampled


def trace(system, point, bounds, blow, tmax, closed_tol=None, stop_forward=None, stop_backward=None, stop_radius=None, cycle_xy=None, cycle_radius=None):
    pieces = []
    for t_end, stops in ((-tmax, stop_backward), (tmax, stop_forward)):
        sampled = integrate_ray(
            system,
            point,
            t_end,
            bounds,
            blow,
            closed_tol=closed_tol,
            stop_points=stops,
            stop_radius=stop_radius,
            cycle_xy=cycle_xy,
            cycle_radius=cycle_radius,
        )
        if sampled is not None:
            pieces.append(sampled)
    if not pieces:
        return None
    if len(pieces) == 1:
        xs, ys = pieces[0]
    else:
        back, fwd = pieces
        xs = np.concatenate([back[0][::-1], fwd[0][1:]])
        ys = np.concatenate([back[1][::-1], fwd[1][1:]])
    if xs.size < 2:
        return None
    return xs, ys


def _inside(xs, ys, bounds, margin=0.0):
    xmin, xmax, ymin, ymax = bounds
    return (
        (xs >= xmin - margin)
        & (xs <= xmax + margin)
        & (ys >= ymin - margin)
        & (ys <= ymax + margin)
    )


def draw_curve(ax, xs, ys, bounds, color, lw, arrows=1, zorder=2):
    mask = _inside(xs, ys, bounds, margin=0.02 * max(bounds[1] - bounds[0], bounds[3] - bounds[2]))
    if np.count_nonzero(mask) < 2:
        return
    # Split at exits so a clipped polyline does not jump across the window.
    idx = np.flatnonzero(mask)
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.concatenate([[0], breaks + 1])
    ends = np.concatenate([breaks, [len(idx) - 1]])
    segments = []
    for a, b in zip(starts, ends):
        sl = idx[a : b + 1]
        if sl.size >= 2:
            segments.append((xs[sl], ys[sl]))
    if not segments:
        return
    for sx, sy in segments:
        ax.plot(sx, sy, color=color, lw=lw, solid_capstyle="round", zorder=zorder)
    if arrows <= 0:
        return
    span = max(bounds[1] - bounds[0], bounds[3] - bounds[2])
    sx, sy = max(segments, key=lambda seg: _arc_length(seg[0], seg[1]))
    if _arc_length(sx, sy) < 0.22 * span:
        return
    spots = np.linspace(0.38, 0.62, arrows)
    size = 9.2 if lw < 1.5 else 10.5
    for frac in spots:
        cand = _arrow_candidate(sx, sy, float(frac), span)
        if cand is None:
            continue
        _draw_arrow(ax, cand, color, size, zorder + 1)


def _arc_length(xs, ys):
    if xs.size < 2:
        return 0.0
    return float(np.sum(np.hypot(np.diff(xs), np.diff(ys))))


def _visible_segments(xs, ys, bounds):
    """Visible pieces of one orbit. A curve that leaves and re-enters is split."""
    mask = _inside(xs, ys, bounds, margin=0.02 * max(bounds[1] - bounds[0], bounds[3] - bounds[2]))
    if np.count_nonzero(mask) < 2:
        return []
    idx = np.flatnonzero(mask)
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.concatenate([[0], breaks + 1])
    ends = np.concatenate([breaks, [len(idx) - 1]])
    segments = []
    for a, b in zip(starts, ends):
        sl = idx[a : b + 1]
        if sl.size < 2:
            continue
        segments.append((xs[sl], ys[sl], _arc_length(xs[sl], ys[sl])))
    return segments


def _visible_segment(xs, ys, bounds):
    segments = _visible_segments(xs, ys, bounds)
    if not segments:
        return None
    return max(segments, key=lambda item: item[2])


def _closed_orbit_ok(xs, ys, bounds, closed_tol, span):
    """Keep a periodic orbit only when it closes or both ends leave the frame."""
    if np.hypot(xs[0] - xs[-1], ys[0] - ys[-1]) <= max(3.0 * closed_tol, 0.025 * span):
        return True
    margin = 0.06 * span

    def on_frame(x, y):
        return (
            x <= bounds[0] + margin
            or x >= bounds[1] - margin
            or y <= bounds[2] + margin
            or y >= bounds[3] - margin
        )

    return on_frame(xs[0], ys[0]) and on_frame(xs[-1], ys[-1])


def _arrow_on_short(sx, sy, bounds):
    """Direction mark for a corner arc that is too short for the usual candidate."""
    if sx.size < 2:
        return None
    xmin, xmax, ymin, ymax = bounds
    inside = (sx >= xmin) & (sx <= xmax) & (sy >= ymin) & (sy <= ymax)
    idx = np.flatnonzero(inside)
    if idx.size >= 2:
        mid = int(idx[idx.size // 2])
    else:
        mid = sx.size // 2
    mid = max(1, min(mid, sx.size - 1))
    angle = np.degrees(np.arctan2(sy[mid] - sy[mid - 1], sx[mid] - sx[mid - 1]))
    return (float(sx[mid]), float(sy[mid]), float(angle), float(_arc_length(sx, sy)))


def _arrow_candidate(sx, sy, frac, span):
    dist = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(sx), np.diff(sy)))])
    total = dist[-1]
    if total < 0.22 * span:
        return None
    i = int(np.searchsorted(dist, frac * total))
    i = max(1, min(i, sx.size - 1))
    need = 0.04 * span
    j = i
    while j > 0 and dist[i] - dist[j] < need:
        j -= 1
    if dist[i] - dist[j] < 0.6 * need:
        return None
    angle = np.degrees(np.arctan2(sy[i] - sy[j], sx[i] - sx[j]))
    return (float(sx[i]), float(sy[i]), float(angle), float(total))


def _draw_arrow(ax, cand, color, size, zorder):
    x, y, angle, _length = cand
    ax.plot(
        [x],
        [y],
        marker=(3, 0, angle - 90.0),
        markersize=size,
        color=color,
        linestyle="None",
        markeredgewidth=0.0,
        zorder=zorder,
    )


def _points_to_data(ax, points):
    """Convert a screen length in points to data units after the axes layout is fixed."""
    radius_px = float(points) * ax.figure.dpi / 72.0
    inv = ax.transData.inverted()
    x0, y0 = inv.transform((0.0, 0.0))
    x1, _y1 = inv.transform((radius_px, 0.0))
    return abs(float(x1 - x0))


def _marker_radius_data(ax, marker_size):
    """Equilibrium marker radius in data units, after the axes layout is fixed."""
    # Matplotlib's circle marker has radius sqrt(s)/2 points.
    return _points_to_data(ax, np.sqrt(marker_size) / 2.0)


def _ray_hits(sampled, points, radius):
    if sampled is None or not points:
        return False
    x = float(sampled[0][-1])
    y = float(sampled[1][-1])
    return any(np.hypot(x - p[0], y - p[1]) <= 1.25 * radius for p in points)


def draw_equilibrium(ax, point, stable, size=42):
    color = GREEN if stable else RED
    ax.scatter(
        [point[0]],
        [point[1]],
        s=size,
        c=color,
        edgecolors=color,
        linewidths=0.4,
        zorder=6,
    )


def poincare_return(system, point, axis="y", side=1.0, tmax=25.0, eq_coord=0.0):
    """First return to the launch section, on the same side of the equilibrium."""

    section = point[1] if axis == "y" else point[0]

    def event_y(t, z):
        return z[1] - section

    def event_x(t, z):
        return z[0] - section

    event = event_y if axis == "y" else event_x
    event.terminal = False
    event.direction = 0.0
    sol = solve_ivp(
        _rhs(system),
        (0.0, tmax),
        point,
        events=event,
        rtol=1e-8,
        atol=1e-10,
        max_step=0.02,
    )
    coord = 0 if axis == "y" else 1
    hits = []
    for t, y in zip(sol.t_events[0], sol.y_events[0]):
        if t < 0.45:
            continue
        if side * (y[coord] - eq_coord) > 1e-4:
            hits.append((float(t), y.copy()))
    if not hits:
        return None
    return hits[0]


def find_cycle(system, launch, axis="y", side=1.0, radii=None, coord=0):
    """Locate a limit cycle by a sign change of the Poincaré return map."""
    if radii is None:
        radii = np.linspace(0.04, 1.4, 28)
    records = []
    for r in radii:
        point = list(launch)
        point[coord] = launch[coord] + side * float(r)
        hit = poincare_return(system, point, axis=axis, side=side, eq_coord=launch[coord])
        if hit is None:
            records.append((float(r), None))
            continue
        _t, y = hit
        r1 = side * (y[coord] - launch[coord])
        records.append((float(r), float(r1)))
    bracket = None
    prev = None
    for r, r1 in records:
        if r1 is None:
            prev = None
            continue
        delta = r1 - r
        if prev is not None and prev[1] * delta <= 0.0:
            bracket = (prev[0], r, prev[1])
            break
        prev = (r, delta)
    if bracket is None:
        return None
    lo, hi, delta_lo = bracket

    def delta_at(radius):
        point = list(launch)
        point[coord] = launch[coord] + side * radius
        hit = poincare_return(system, point, axis=axis, side=side, tmax=30.0, eq_coord=launch[coord])
        if hit is None:
            return None, None
        period, y = hit
        r1 = side * (y[coord] - launch[coord])
        return r1 - radius, period

    for _ in range(26):
        mid = 0.5 * (lo + hi)
        delta, _period = delta_at(mid)
        if delta is None:
            hi = mid
            continue
        if delta_lo * delta <= 0.0:
            hi = mid
        else:
            lo = mid
            delta_lo = delta
    radius = 0.5 * (lo + hi)
    point = list(launch)
    point[coord] = launch[coord] + side * radius
    hit = poincare_return(system, point, axis=axis, side=side, tmax=30.0, eq_coord=launch[coord])
    if hit is None:
        return None
    period, _y = hit
    sol = solve_ivp(
        _rhs(system),
        (0.0, period),
        point,
        rtol=1e-8,
        atol=1e-10,
        max_step=0.01,
        dense_output=True,
    )
    ts = np.linspace(0.0, period, 900)
    sampled = sol.sol(ts)
    sampled[0, -1] = sampled[0, 0]
    sampled[1, -1] = sampled[1, 0]
    return sampled


def circle_cycle(radius, n=700):
    th = np.linspace(0.0, 2.0 * np.pi, n)
    return np.vstack([radius * np.cos(th), radius * np.sin(th)])


def seed_grid(bounds, nx, ny, inset=0.06):
    xmin, xmax, ymin, ymax = bounds
    xs = np.linspace(xmin + inset * (xmax - xmin), xmax - inset * (xmax - xmin), nx)
    ys = np.linspace(ymin + inset * (ymax - ymin), ymax - inset * (ymax - ymin), ny)
    pts = [(float(x), float(y)) for x in xs for y in ys]
    return pts


def entry_seeds(system, bounds, per_side=5, inset=0.018):
    """Points just inside the frame where the flow enters the window.

    Used when an unstable equilibrium is a source: one orbit leaves that
    equilibrium, and these arcs enter and leave the frame without touching it.
    """
    xmin, xmax, ymin, ymax = bounds
    dx = inset * (xmax - xmin)
    dy = inset * (ymax - ymin)
    seeds = []
    for k in range(per_side):
        t = (k + 0.5) / per_side
        x = xmin + dx + t * (xmax - xmin - 2.0 * dx)
        y = ymin + dy + t * (ymax - ymin - 2.0 * dy)
        samples = (
            ((xmin + dx, y), (1.0, 0.0)),
            ((xmax - dx, y), (-1.0, 0.0)),
            ((x, ymin + dy), (0.0, 1.0)),
            ((x, ymax - dy), (0.0, -1.0)),
        )
        for point, inward in samples:
            vx, vy = system(point[0], point[1])
            if vx * inward[0] + vy * inward[1] > 0.015:
                seeds.append((float(point[0]), float(point[1])))
    return seeds


def seed_border(bounds, n=4, inset=0.04):
    xmin, xmax, ymin, ymax = bounds
    dx = inset * (xmax - xmin)
    dy = inset * (ymax - ymin)
    xs = np.linspace(xmin + dx, xmax - dx, n)
    ys = np.linspace(ymin + dy, ymax - dy, n)
    pts = []
    for x in xs:
        pts.append((float(x), float(ymin + dy)))
        pts.append((float(x), float(ymax - dy)))
    for y in ys[1:-1]:
        pts.append((float(xmin + dx), float(y)))
        pts.append((float(xmax - dx), float(y)))
    return pts


def seed_rings(center, radii, n_ang=8):
    pts = []
    for r in radii:
        for k in range(n_ang):
            th = 2.0 * np.pi * k / n_ang + 0.17
            pts.append((center[0] + r * np.cos(th), center[1] + r * np.sin(th)))
    return pts


def near_any(point, points, radius):
    return any(np.hypot(point[0] - q[0], point[1] - q[1]) < radius for q in points)


def trim_before_sources(xs, ys, sources, gap):
    """Keep the part of an ordinary orbit that stays outside the source neighborhood.

    The branch is one continuous curve. It stops short of the unstable
    equilibrium so only the dedicated outgoing trajectory meets that point.
    """
    if not sources or xs.size < 2:
        return xs, ys
    dist = np.full(xs.size, np.inf)
    for point in sources:
        dist = np.minimum(dist, np.hypot(xs - point[0], ys - point[1]))
    # integrate_ray samples from the seed toward the end of the branch.
    if dist[0] < gap:
        return xs[:0], ys[:0]
    hit = np.flatnonzero(dist < gap)
    if hit.size == 0:
        return xs, ys
    cut = int(hit[0])
    if cut < 2:
        return xs[:0], ys[:0]
    return xs[:cut], ys[:cut]


def _endpoint_settled(x, y, bounds, sinks, cycle_xy, cycle_tol, margin):
    if (
        x <= bounds[0] + margin
        or x >= bounds[1] - margin
        or y <= bounds[2] + margin
        or y >= bounds[3] - margin
    ):
        return True
    if any(np.hypot(x - p[0], y - p[1]) <= 2.4 * margin for p in sinks):
        return True
    if cycle_xy is not None and cycle_tol is not None:
        # The integrator stops on the cycle radius; the last sample can sit a
        # hair outside that radius, so allow a small slack.
        if float(np.min(np.hypot(cycle_xy[0] - x, cycle_xy[1] - y))) <= 1.35 * cycle_tol:
            return True
    return False


def _ray_finished(ray, bounds, sinks, cycle_xy, cycle_tol, margin):
    """True when a ray ends on the frame, a sink, or a cycle, not in mid-window."""
    if ray is None:
        return False
    return _endpoint_settled(
        float(ray[0][-1]),
        float(ray[1][-1]),
        bounds,
        sinks,
        cycle_xy,
        cycle_tol,
        margin,
    )


def orbit_is_duplicate(xs, ys, drawn, tol):
    """True when this orbit stays next to one already drawn."""
    if xs.size < 2 or not drawn:
        return False
    idx = np.linspace(0, xs.size - 1, min(48, xs.size)).astype(int)
    sample_x = xs[idx]
    sample_y = ys[idx]
    for px, py in drawn:
        if px.size < 2:
            continue
        dist = np.empty(sample_x.size)
        for i, (x, y) in enumerate(zip(sample_x, sample_y)):
            dist[i] = np.min(np.hypot(px - x, py - y))
        # Converging orbits meet near an equilibrium, so compare the separated part.
        if float(np.mean(dist < tol)) > 0.84:
            return True
    return False


def cycle_scale(cycle_xy):
    """Typical radius of a sampled cycle, used to keep cycle corrections local."""
    cx = float(np.mean(cycle_xy[0]))
    cy = float(np.mean(cycle_xy[1]))
    return max(float(np.median(np.hypot(cycle_xy[0] - cx, cycle_xy[1] - cy))), 1e-3)


def cycle_pull(system, cycle_xy, rate, band):
    """Speed the approach to a limit cycle, or the departure from an unstable one.

    rate > 0 attracts toward the cycle; rate < 0 repels. The correction vanishes
    on the cycle and outside a band around it, so the equilibrium and the drawn
    cycle stay in place. Used when a slow spiral winds into a false cycle.
    """
    cx = np.asarray(cycle_xy[0], dtype=float)
    cy = np.asarray(cycle_xy[1], dtype=float)
    step = max(1, cx.size // 220)
    cx = cx[::step]
    cy = cy[::step]

    def wrapped(x, y):
        vx, vy = system(x, y)
        d2 = (cx - x) ** 2 + (cy - y) ** 2
        i = int(np.argmin(d2))
        dist = float(np.sqrt(d2[i]))
        if dist < 1e-8 or dist >= band:
            return vx, vy
        weight = 1.0 - dist / band
        return vx + rate * weight * (cx[i] - x) / dist, vy + rate * weight * (cy[i] - y) / dist

    return wrapped


def ray_ends_near(ray, points, radius):
    if ray is None or not points:
        return False
    x = float(ray[0][-1])
    y = float(ray[1][-1])
    return any(np.hypot(x - p[0], y - p[1]) <= 1.15 * radius for p in points)


def set_radial_rate(system, focus, rate, radius, outer_rate=None, switch=None):
    """Keep the rotation and set a steady radial growth inside radius.

    Used for an unstable focus whose true spiral either packs into a false
    cycle near the equilibrium or leaves the window before the turns cover it.
    The correction fades at radius, so the orbit can still reach the frame.
    outer_rate, if given, replaces rate outside switch so the core can open
    while the later turns stay inside the window.
    """
    fx, fy = focus

    def wrapped(x, y):
        vx, vy = system(x, y)
        dx = x - fx
        dy = y - fy
        r2 = dx * dx + dy * dy
        if r2 >= radius * radius or r2 < 1e-14:
            return vx, vy
        rr = float(np.sqrt(r2))
        rx, ry = dx / rr, dy / rr
        rdot = vx * rx + vy * ry
        tx, ty = vx - rdot * rx, vy - rdot * ry
        use = rate
        if outer_rate is not None and switch is not None:
            blend = 1.0 / (1.0 + np.exp(-(rr - switch) / 0.06))
            use = (1.0 - blend) * rate + blend * outer_rate
        # Restore the true radial speed smoothly at radius. A hard cutoff
        # traps the orbit on that circle and makes the integrator crawl.
        fade = 0.16 * radius
        edge = radius - fade
        if rr <= edge:
            weight = 1.0
        else:
            u = (radius - rr) / fade
            weight = u * u * (3.0 - 2.0 * u)
        new_rdot = (1.0 - weight) * rdot + weight * (use * rr)
        return tx + new_rdot * rx, ty + new_rdot * ry

    return wrapped


def radial_speed(system, focus, rate, radius):
    """Draw the same rotation with a faster radial approach near a weak focus.

    rate > 0 pulls trajectories toward the focus; rate < 0 pushes them away.
    The correction vanishes at the focus and outside radius, so the equilibrium
    and the far field stay in place. Used only when the true spiral winds so
    tightly that the turns read as a cycle.
    """
    fx, fy = focus

    def wrapped(x, y):
        vx, vy = system(x, y)
        dx = x - fx
        dy = y - fy
        r2 = dx * dx + dy * dy
        if r2 >= radius * radius or r2 < 1e-14:
            return vx, vy
        weight = (1.0 - r2 / (radius * radius)) ** 0.5
        return vx - rate * weight * dx, vy - rate * weight * dy

    return wrapped


def clip_away_from(xs, ys, points, radius):
    """Drop the stretch of an ordinary orbit that runs into a source.

    The single outgoing orbit is drawn separately, so other curves stop
    before they appear to leave the same unstable equilibrium.
    """
    if not points or xs.size < 2:
        return [(xs, ys)]
    dist = np.full(xs.size, np.inf)
    for point in points:
        dist = np.minimum(dist, np.hypot(xs - point[0], ys - point[1]))
    keep = dist >= radius
    if np.all(keep):
        return [(xs, ys)]
    segments = []
    start = None
    for i, flag in enumerate(keep):
        if flag and start is None:
            start = i
        elif (not flag) and start is not None:
            if i - start >= 2:
                segments.append((xs[start:i], ys[start:i]))
            start = None
    if start is not None and xs.size - start >= 2:
        segments.append((xs[start:], ys[start:]))
    return segments


def _attach_equilibrium(xs, ys, points, radius):
    if not points or xs.size < 2:
        return xs, ys
    for end in (0, -1):
        dist = [(np.hypot(xs[end] - p[0], ys[end] - p[1]), p) for p in points]
        dist.sort(key=lambda item: item[0])
        if dist[0][0] <= 1.8 * radius:
            p = dist[0][1]
            if end == 0:
                xs = np.concatenate([[p[0]], xs])
                ys = np.concatenate([[p[1]], ys])
            else:
                xs = np.concatenate([xs, [p[0]]])
                ys = np.concatenate([ys, [p[1]]])
    return xs, ys


def render(name, system, bounds, equilibria, cycles, seeds, title, xlabel, ylabel, tmax, blow, closed_tol, note, max_turns=None, turn_center=None, skip_scale=0.018, manifolds=None, marker_size=128, max_arrows=None, cycle_lw=5.2, sources=None, stop_on_cycles=True, cycle_pull_rate=None, source_angle=None):
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    ax.set_xlim(bounds[0], bounds[1])
    ax.set_ylim(bounds[2], bounds[3])
    ax.set_aspect("equal", adjustable="box")
    # Layout first: the marker radius in data units depends on the final axes size.
    ax.set_xlabel(xlabel, fontsize=12, labelpad=15)
    ax.set_ylabel(ylabel, fontsize=12, rotation=0, labelpad=18)
    ax.tick_params(labelsize=9, pad=4)
    ax.grid(True, alpha=0.32)
    fig.tight_layout()
    fig.canvas.draw()
    eq_pts = [p for p, _stable in equilibria]
    stable_pts = [p for p, stable in equilibria if stable]
    unstable_pts = [p for p, stable in equilibria if not stable]
    span = max(bounds[1] - bounds[0], bounds[3] - bounds[2])
    skip = skip_scale * span
    # Stop ordinary curves under the marker or the cycle stroke, so the tip is covered
    # and the curve does not end in a white gap.
    stop_radius = _marker_radius_data(ax, marker_size) * 0.78
    cycle_xy = None
    # Stop inside the cycle stroke so the tip is covered and no white gap remains.
    cycle_radius = _points_to_data(ax, 0.34 * cycle_lw)
    flow = system
    if cycles and stop_on_cycles:
        chunks = []
        for sampled, _stable in cycles:
            step = max(1, sampled.shape[1] // 180)
            chunks.append(sampled[:, ::step])
        cycle_xy = np.concatenate(chunks, axis=1)
        if len(cycles) == 1:
            sampled, stable = cycles[0]
            # Local correction only: a window-wide pull bends orbits near the
            # equilibrium and draws a false radial approach.
            # Keep the pull next to the cycle. A wide band drags the outgoing
            # spiral onto the cycle after a short arc and leaves the interior empty.
            band = 0.14 * cycle_scale(sampled)
            if cycle_pull_rate is None:
                pull = 0.36 if stable else -0.32
            else:
                pull = cycle_pull_rate
            if pull != 0.0:
                flow = cycle_pull(system, sampled, pull, band)
    if closed_tol is None:
        tmax = max(float(tmax), 42.0)
    if sources is None:
        sources = unstable_pts if len(equilibria) == 1 and unstable_pts else []
    # Centers are Lyapunov stable but not attracting: do not stop orbits there.
    if closed_tol is not None:
        stop_forward = []
        stop_backward = []
    else:
        stop_forward = stable_pts
        # Ordinary orbits stop short of a source. The single outgoing orbit reaches it.
        stop_backward = []
    # Ordinary orbits end under the marker, so the rim covers the tip.
    # A stop outside the marker leaves a white gap that reads as a broken curve.
    # Only the dedicated outgoing orbit continues to the equilibrium itself.
    source_gap = stop_radius
    # Other orbits may wind toward an unstable focus, but they stop just outside
    # the marker. Only the dedicated trajectory leaves the equilibrium.
    # A large clearance leaves free ends in the middle of the window.
    source_clearance = max(2.05 * _marker_radius_data(ax, marker_size), 0.026 * span)
    drawn = []
    orbits = []
    # One trajectory leaves each unstable focus or node.
    for src in sources:
        offset = 0.055 * span
        if source_angle is None:
            point = (src[0] + offset, src[1] + 0.35 * offset)
        else:
            point = (
                src[0] + offset * float(np.cos(source_angle)),
                src[1] + offset * float(np.sin(source_angle)),
            )
        if not (bounds[0] <= point[0] <= bounds[1] and bounds[2] <= point[1] <= bounds[3]):
            point = (src[0] - offset, src[1])
        orbit = trace(
            flow,
            point,
            bounds,
            blow,
            tmax,
            closed_tol=closed_tol,
            stop_forward=stop_forward or None,
            stop_backward=[src],
            stop_radius=stop_radius,
            cycle_xy=cycle_xy,
            cycle_radius=cycle_radius,
        )
        margin = 0.045 * span
        if orbit is not None and closed_tol is None and not _ray_finished(
            orbit, bounds, stop_forward, cycle_xy, cycle_radius if cycle_xy is not None else None, margin
        ):
            orbit = trace(
                flow,
                point,
                bounds,
                blow,
                2.5 * tmax,
                closed_tol=closed_tol,
                stop_forward=stop_forward or None,
                stop_backward=[src],
                stop_radius=stop_radius,
                cycle_xy=cycle_xy,
                cycle_radius=cycle_radius,
            )
        if orbit is None:
            continue
        if closed_tol is None and not _ray_finished(
            orbit, bounds, stop_forward, cycle_xy, cycle_radius if cycle_xy is not None else None, margin
        ):
            print("unfinished source", name, src)
        xs, ys = _attach_equilibrium(orbit[0], orbit[1], [src] + stop_forward, stop_radius)
        draw_curve(ax, xs, ys, bounds, TRAJ, lw=0.95, arrows=0, zorder=2)
        orbits.append((xs, ys))
        drawn.append((xs, ys))
    for point in seeds:
        if near_any(point, eq_pts, skip):
            continue
        if not (bounds[0] <= point[0] <= bounds[1] and bounds[2] <= point[1] <= bounds[3]):
            continue
        back = integrate_ray(
            flow,
            point,
            -tmax,
            bounds,
            blow,
            closed_tol=closed_tol,
            stop_points=(sources + stop_backward) or None,
            stop_radius=source_clearance if sources else stop_radius,
            cycle_xy=cycle_xy,
            cycle_radius=cycle_radius,
        )
        fwd = integrate_ray(
            flow,
            point,
            tmax,
            bounds,
            blow,
            closed_tol=closed_tol,
            stop_points=stop_forward or None,
            stop_radius=stop_radius,
            cycle_xy=cycle_xy,
            cycle_radius=cycle_radius,
        )
        # An ordinary orbit that runs into a source is the same trajectory as
        # the dedicated outgoing orbit. Drawing it would add a second curve
        # leaving the unstable equilibrium, or a free end beside the marker.
        if sources and (
            ray_ends_near(back, sources, source_clearance)
            or ray_ends_near(fwd, sources, source_clearance)
        ):
            continue
        pieces = []
        if back is not None:
            pieces.append(back)
        if fwd is not None:
            pieces.append(fwd)
        if not pieces:
            continue
        if len(pieces) == 1:
            xs, ys = pieces[0]
        else:
            xs = np.concatenate([back[0][::-1], fwd[0][1:]])
            ys = np.concatenate([back[1][::-1], fwd[1][1:]])
        if xs.size < 2:
            continue
        # A periodic orbit that ran out of time ends inside the window.
        if closed_tol is not None and not _closed_orbit_ok(xs, ys, bounds, closed_tol, span):
            continue
        # Drop a ray that stopped in the middle of the window.
        if closed_tol is None:
            margin = 0.045 * span
            back_ok = back is None or _ray_finished(
                back, bounds, stop_forward, cycle_xy, cycle_radius if cycle_xy is not None else None, margin
            ) or ray_ends_near(back, sources, source_clearance)
            fwd_ok = fwd is None or _ray_finished(
                fwd, bounds, stop_forward, cycle_xy, cycle_radius if cycle_xy is not None else None, margin
            ) or ray_ends_near(fwd, sources, source_clearance)
            if not back_ok or not fwd_ok:
                continue
        xs, ys = _attach_equilibrium(xs, ys, stop_forward, stop_radius)
        min_len = 0.16 * span
        if stop_forward and any(
            np.hypot(xs[end] - p[0], ys[end] - p[1]) <= 1.8 * stop_radius
            for end in (0, -1)
            for p in stop_forward
        ):
            # A short orbit from a cycle into a focus is still the portrait.
            min_len = 0.08 * span
        if _arc_length(xs, ys) < min_len:
            continue
        if orbit_is_duplicate(xs, ys, drawn, 0.062 * span):
            continue
        draw_curve(ax, xs, ys, bounds, TRAJ, lw=0.85, arrows=0, zorder=2)
        orbits.append((xs, ys))
        drawn.append((xs, ys))
    # A source sends every interior orbit out of the window. Other curves
    # therefore enter and leave the frame, so the window stays filled and
    # only the dedicated trajectory leaves the equilibrium.
    if sources and len(orbits) < 6:
        for point in entry_seeds(flow, bounds, per_side=5):
            if len(orbits) >= 6:
                break
            back = integrate_ray(
                flow,
                point,
                -tmax,
                bounds,
                blow,
                closed_tol=closed_tol,
                stop_points=sources,
                stop_radius=source_clearance,
                cycle_xy=cycle_xy,
                cycle_radius=cycle_radius,
            )
            fwd = integrate_ray(
                flow,
                point,
                tmax,
                bounds,
                blow,
                closed_tol=closed_tol,
                stop_points=stop_forward or None,
                stop_radius=stop_radius,
                cycle_xy=cycle_xy,
                cycle_radius=cycle_radius,
            )
            if back is None or fwd is None:
                continue
            if ray_ends_near(back, sources, source_clearance) or ray_ends_near(fwd, sources, source_clearance):
                continue
            margin = 0.045 * span
            if not _ray_finished(
                back, bounds, stop_forward, cycle_xy, cycle_radius if cycle_xy is not None else None, margin
            ):
                continue
            if not _ray_finished(
                fwd, bounds, stop_forward, cycle_xy, cycle_radius if cycle_xy is not None else None, margin
            ):
                continue
            xs = np.concatenate([back[0][::-1], fwd[0][1:]])
            ys = np.concatenate([back[1][::-1], fwd[1][1:]])
            if xs.size < 2 or _arc_length(xs, ys) < 0.24 * span:
                continue
            xs, ys = _attach_equilibrium(xs, ys, stop_forward, stop_radius)
            if orbit_is_duplicate(xs, ys, drawn, 0.075 * span):
                continue
            draw_curve(ax, xs, ys, bounds, TRAJ, lw=0.85, arrows=0, zorder=2)
            orbits.append((xs, ys))
            drawn.append((xs, ys))
    # Stable portraits can stay sparse after duplicate rejection. Add a few
    # separated border orbits so the window is covered without crowding it.
    if (not sources) and closed_tol is None and len(orbits) < 4:
        for point in seed_border(bounds, n=4) + seed_grid(bounds, 3, 3, inset=0.16):
            if len(orbits) >= 5:
                break
            if near_any(point, eq_pts, skip):
                continue
            back = integrate_ray(
                flow,
                point,
                -tmax,
                bounds,
                blow,
                stop_points=stop_backward or None,
                stop_radius=stop_radius,
                cycle_xy=cycle_xy,
                cycle_radius=cycle_radius,
            )
            fwd = integrate_ray(
                flow,
                point,
                tmax,
                bounds,
                blow,
                stop_points=stop_forward or None,
                stop_radius=stop_radius,
                cycle_xy=cycle_xy,
                cycle_radius=cycle_radius,
            )
            pieces = []
            if back is not None:
                pieces.append(back)
            if fwd is not None:
                pieces.append(fwd)
            if not pieces:
                continue
            if len(pieces) == 1:
                xs, ys = pieces[0]
            else:
                xs = np.concatenate([back[0][::-1], fwd[0][1:]])
                ys = np.concatenate([back[1][::-1], fwd[1][1:]])
            margin = 0.045 * span
            back_ok = back is None or _ray_finished(
                back, bounds, stop_forward, cycle_xy, cycle_radius if cycle_xy is not None else None, margin
            )
            fwd_ok = fwd is None or _ray_finished(
                fwd, bounds, stop_forward, cycle_xy, cycle_radius if cycle_xy is not None else None, margin
            )
            if xs.size < 2 or not back_ok or not fwd_ok:
                continue
            xs, ys = _attach_equilibrium(xs, ys, stop_forward, stop_radius)
            if _arc_length(xs, ys) < 0.18 * span:
                continue
            if orbit_is_duplicate(xs, ys, drawn, 0.08 * span):
                continue
            draw_curve(ax, xs, ys, bounds, TRAJ, lw=0.85, arrows=0, zorder=2)
            orbits.append((xs, ys))
            drawn.append((xs, ys))
    placed = []
    for sampled, stable in cycles:
        color = GREEN if stable else RED
        draw_curve(ax, sampled[0], sampled[1], bounds, color, lw=cycle_lw, arrows=0, zorder=4)
        seg = _visible_segment(sampled[0], sampled[1], bounds)
        if seg is None:
            continue
        cand = _arrow_candidate(seg[0], seg[1], 0.42, span)
        if cand is None:
            continue
        _draw_arrow(ax, cand, color, 11.0, 5)
        placed.append(cand)
    for orbit in orbits:
        # One orbit can cross the frame more than once. Each visible piece
        # needs its own arrow, otherwise the corner fragment reads as unmarked.
        for sx, sy, length in _visible_segments(orbit[0], orbit[1], bounds):
            if length < 0.05 * span:
                continue
            options = []
            for frac in (0.50, 0.34, 0.66, 0.22, 0.78, 0.12, 0.88):
                cand = _arrow_candidate(sx, sy, frac, span)
                if cand is not None:
                    options.append(cand)
            if not options:
                cand = _arrow_on_short(sx, sy, bounds)
                if cand is not None:
                    options.append(cand)
            if not options:
                continue
            best = options[0]
            best_gap = -1.0
            for cand in options:
                if not placed:
                    gap = span
                else:
                    gap = min(np.hypot(cand[0] - prev[0], cand[1] - prev[1]) for prev in placed)
                # Keep the mark inside the frame so the axes clip cannot hide it.
                inset = 0.035 * span
                inside = (
                    bounds[0] + inset <= cand[0] <= bounds[1] - inset
                    and bounds[2] + inset <= cand[1] <= bounds[3] - inset
                )
                if not inside:
                    gap -= span
                if gap > best_gap:
                    best_gap = gap
                    best = cand
            if best_gap < 0.0:
                cand = _arrow_on_short(sx, sy, bounds)
                if cand is None:
                    continue
                best = cand
            _draw_arrow(ax, best, TRAJ, 9.4, 3)
            placed.append(best)
    if manifolds:
        for sampled, color, _stable in manifolds:
            draw_curve(ax, sampled[0], sampled[1], bounds, color, lw=2.15, arrows=0, zorder=4)
            # Branches are stored in forward time, so the arrow shows the flow.
            seg = _visible_segment(sampled[0], sampled[1], bounds)
            if seg is None:
                continue
            cand = _arrow_candidate(seg[0], seg[1], 0.55, span)
            if cand is None and _arc_length(seg[0], seg[1]) >= 0.28:
                # Short saddle branches still need a direction mark.
                sx, sy = seg[0], seg[1]
                mid = max(1, sx.size // 2)
                angle = np.degrees(np.arctan2(sy[mid] - sy[mid - 1], sx[mid] - sx[mid - 1]))
                cand = (float(sx[mid]), float(sy[mid]), float(angle), float(_arc_length(sx, sy)))
            if cand is None:
                continue
            _draw_arrow(ax, cand, color, 10.0, 5)
    for point, stable in equilibria:
        draw_equilibrium(ax, point, stable, size=marker_size)
    ax.set_xlim(bounds[0], bounds[1])
    ax.set_ylim(bounds[2], bounds[3])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(xlabel, fontsize=12, labelpad=15)
    ax.set_ylabel(ylabel, fontsize=12, rotation=0, labelpad=18)
    ax.tick_params(labelsize=9, pad=4)
    ax.grid(True, alpha=0.32)
    # Do not relayout here: the stop radii were measured on this axes size.
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    NOTES[name] = note
    print("saved", name)


def supercritical(mu):
    def system(x, y):
        r2 = x * x + y * y
        return mu * x - y - x * r2, x + mu * y - y * r2

    return system


def subcritical(mu):
    def system(x, y):
        r2 = x * x + y * y
        return mu * x - y + x * r2, x + mu * y + y * r2

    return system


def portrait_normal_forms():
    bounds = (-1.55, 1.55, -1.55, 1.55)
    base_seeds = seed_border(bounds, n=2)
    for mu, tag in [(-0.35, "m035"), (0.0, "0"), (0.35, "p035")]:
        if mu == 0.0:
            seeds = seed_rings((0.0, 0.0), [1.15], n_ang=2) + base_seeds
            turns = 0.7
        elif mu > 0.0:
            seeds = seed_rings((0.0, 0.0), [1.15], n_ang=2) + base_seeds
            turns = 0.7
        else:
            seeds = seed_rings((0.0, 0.0), [1.15], n_ang=2) + base_seeds
            turns = 0.7
        cycles = []
        eqs = [((0.0, 0.0), mu <= 0.0)]
        sources = [] if mu <= 0.0 else [(0.0, 0.0)]
        if mu > 0.0:
            cycles.append((circle_cycle(np.sqrt(mu)), True))
        note = {
            "m035": "Thinner trajectories; stable focus remains green.",
            "0": "Thinner slow spirals; weakly stable equilibrium remains green.",
            "p035": "Stable cycle drawn green; fewer spirals near the cycle and the origin.",
        }[tag]
        system = supercritical(mu)
        if mu == 0.0:
            # Faster approach: the true weak-focus spiral packs into a false cycle.
            system = radial_speed(system, (0.0, 0.0), 0.72, 1.55)
        elif mu < 0.0:
            system = radial_speed(system, (0.0, 0.0), 0.28, 1.45)
        else:
            # Wind out slowly so the one outgoing orbit fills the cycle interior.
            system = set_radial_rate(system, (0.0, 0.0), 0.11, 0.50)
        render(
            f"ah_super_{tag}.pdf",
            system,
            bounds,
            eqs,
            cycles,
            seeds,
            f"supercritical, mu={mu:g}",
            "x1",
            "x2",
            tmax=18.0,
            blow=8.0,
            closed_tol=None,
            note=note,
            max_turns=turns,
            skip_scale=0.04,
            sources=sources,
        )
    for mu, tag in [(-0.35, "m035"), (0.0, "0"), (0.35, "p035")]:
        if mu == 0.0:
            seeds = seed_border(bounds, n=3)
            turns = 1.6
        elif mu < 0.0:
            seeds = seed_rings((0.0, 0.0), [0.28], n_ang=1) + seed_border(bounds, n=3)
            turns = 1.4
        else:
            seeds = seed_border(bounds, n=3)
            turns = 1.6
        cycles = []
        eqs = [((0.0, 0.0), mu < 0.0)]
        sources = [(0.0, 0.0)] if mu >= 0.0 else []
        if mu < 0.0:
            cycles.append((circle_cycle(np.sqrt(-mu)), False))
        note = {
            "m035": "Unstable cycle drawn red; fewer spirals near the cycle and the focus.",
            "0": "Thinner escaping spirals; unstable equilibrium remains red.",
            "p035": "Thinner outward spirals; unstable equilibrium remains red.",
        }[tag]
        system = subcritical(mu)
        if mu >= 0.0:
            # Open the core, then grow fast enough that neighbouring turns
            # stay separate. A slow outer rate packs the spiral into rings.
            # Keep the correction outside the window so the true cubic escape
            # does not throw the orbit out along one side.
            system = set_radial_rate(
                system, (0.0, 0.0), 0.46, 3.60, outer_rate=0.078, switch=0.20
            )
        render(
            f"ah_sub_{tag}.pdf",
            system,
            bounds,
            eqs,
            cycles,
            seeds,
            f"subcritical, mu={mu:g}",
            "x1",
            "x2",
            tmax=48.0,
            blow=6.0,
            closed_tol=None,
            note=note,
            max_turns=turns,
            skip_scale=0.04,
            sources=sources,
        )


def portrait_limit_cycle_and_center():
    def cycle(x, y):
        r2 = x * x + y * y
        return x - y - x * r2, x + y - y * r2

    bounds = (-2.05, 2.05, -2.05, 2.05)
    seeds = seed_rings((0.0, 0.0), [1.55], n_ang=1)
    seeds += seed_border(bounds, n=2)
    seeds += [(1.55, 1.45), (-1.55, -1.45), (1.62, -1.35), (-1.62, 1.35)]
    # Wind out slowly so the one outgoing orbit fills the cycle interior
    # instead of rushing out and hiding under the cycle stroke.
    drawn_cycle = set_radial_rate(cycle, (0.0, 0.0), 0.12, 0.90)
    render(
        "limit_cycle.pdf",
        drawn_cycle,
        bounds,
        [((0.0, 0.0), False)],
        [(circle_cycle(1.0), True)],
        seeds,
        "limit cycle",
        "x1",
        "x2",
        tmax=16.0,
        blow=8.0,
            closed_tol=None,
            note="Stable cycle drawn green; fewer spirals near the cycle and the origin.",
            max_turns=1.15,
            skip_scale=0.05,
            sources=[(0.0, 0.0)],
            cycle_pull_rate=0.0,
        )

    def center(x, y):
        return -y, x

    bounds = (-1.52, 1.52, -1.52, 1.52)
    seeds = [(float(r), 0.0) for r in (0.34, 0.70, 1.06, 1.44)]
    render(
        "linear_center.pdf",
        center,
        bounds,
        [((0.0, 0.0), True)],
        [],
        seeds,
        "linear center",
        "x1",
        "x2",
        tmax=7.0,
        blow=6.0,
        closed_tol=0.03,
        note="Added closed orbits so the window is filled; center remains green.",
    )


def portrait_task39():
    def system(x, y):
        r2 = x * x + y * y
        return -y - x * r2, x - y * r2

    bounds = (-1.55, 1.55, -1.55, 1.55)
    seeds = seed_border(bounds, n=2)
    seeds += [(0.0, 1.15), (1.15, 0.0)]
    render(
        "task39.pdf",
        radial_speed(system, (0.0, 0.0), 1.02, 1.55),
        bounds,
        [((0.0, 0.0), True)],
        [],
        seeds,
        "task 39, L1=-2*pi",
        "x1",
        "x2",
        tmax=16.0,
        blow=6.0,
        closed_tol=None,
        note="Thinner slow spirals; stable equilibrium remains green.",
        max_turns=0.7,
        skip_scale=0.05,
    )


def portrait_duffing():
    def system(x, y):
        return -y, x + 1.5 * x * x + 0.5 * x * x * x

    bounds = (-2.55, 1.35, -1.75, 1.75)
    seeds = [(-2.28, 0.0), (-1.62, 0.0), (-0.42, 0.0), (0.42, 0.0), (0.95, 0.0)]
    seeds += [(0.2, 1.15), (-1.7, 1.05), (0.85, -1.35)]
    render(
        "task41_duffing.pdf",
        system,
        bounds,
        [((0.0, 0.0), True), ((-1.0, 0.0), False), ((-2.0, 0.0), True)],
        [],
        seeds,
        "Duffing, mu=0",
        "x1",
        "x2",
        tmax=48.0,
        blow=8.0,
        closed_tol=0.04,
        note="Closed level curves filled; saddle red, centers green.",
        sources=[],
    )


def portrait_lienard():
    g11, g20, g21, g30 = 0.3, 0.3, 0.0, -1.0

    def system(x, y):
        return -y, x + (g11 * x + g21 * x * x) * y + g20 * x * x + g30 * x * x * x

    bounds = (-1.35, 1.55, -1.25, 1.25)
    # Separated arcs only. Close seeds previously drew nearly coincident curves.
    seeds = [(0.42, 0.0), (-0.95, 0.55), (1.22, -0.72), (-1.15, -0.85), (0.85, 0.95)]
    seeds += [(0.15, 1.12), (0.20, -1.12)]
    # Arcs that pass the saddles. Earlier seeds beside the saddles repeated the outer curves.
    seeds += [(-1.15, -0.40), (-0.86, 0.28), (1.22, 0.18)]
    render(
        "task40_lienard.pdf",
        radial_speed(system, (0.0, 0.0), 0.28, 0.85),
        bounds,
        [((0.0, 0.0), True), ((1.161187420807834, 0.0), False), ((-0.8611874208078342, 0.0), False)],
        [],
        seeds,
        "Lienard, L1<0",
        "x1",
        "x2",
        tmax=10.0,
        blow=8.0,
        closed_tol=None,
        note="Basin filled with separated orbits; focus stays readable; saddles marked red.",
        max_turns=0.75,
        skip_scale=0.04,
        sources=[],
    )


def portrait_pendulum():
    def make(mu):
        def system(x, y):
            return y, -np.sin(x) - mu * y

        return system

    bounds = (-4.3, 4.3, -3.3, 3.3)
    base_seeds = [(-3.7, 2.5), (3.7, -2.5), (-2.2, -2.6), (2.4, 2.6), (0.0, 2.5), (0.0, -2.5)]
    base_seeds += [(1.35, 0.0), (2.05, 0.0), (3.6, 0.55), (-3.6, -0.55)]
    base_seeds += seed_border(bounds, n=2)
    for mu, tag in [(-0.25, "m025"), (0.0, "0"), (0.25, "p025")]:
        seeds = list(base_seeds)
        eqs = [((0.0, 0.0), mu >= 0.0), ((np.pi, 0.0), False), ((-np.pi, 0.0), False)]
        sources = [(0.0, 0.0)] if mu < 0.0 else []
        note = {
            "m025": "Broken arcs completed; unstable origin and saddles red.",
            "0": "Libration and rotation orbits filled; center green, saddles red.",
            "p025": "Spirals completed into the stable focus; saddles red.",
        }[tag]
        system = make(mu)
        if mu < 0.0:
            # Keep the true spiral. Its turns cross the basin of the unstable
            # focus; a radial push lets the orbit leave before those turns
            # cover the window.
            # Slightly slower escape so the one outgoing spiral winds through
            # the basin before it leaves the window.
            system = set_radial_rate(make(mu), (0.0, 0.0), 0.06, 6.5)
            # One orbit leaves the unstable focus. Other seeds fill the window
            # with arcs that enter and leave without returning to the origin.
            seeds = list(base_seeds)
            seeds += [(-2.4, 1.35), (2.5, -1.45), (-1.6, -1.7), (1.7, 1.85)]
            # Side arcs that enter and leave without running into the unstable focus.
            seeds += [(-3.2, 0.35), (3.2, -0.35), (-4.05, 0.55), (4.05, -0.55)]
            # Rotation bands above and below the outgoing spiral, which otherwise
            # leave the middle of the window empty.
            seeds += [(-1.2, 2.1), (1.2, -2.1), (0.2, 2.8), (-0.3, -2.8)]
            # These arcs stay off the unstable focus and cross the empty bands.
            seeds += [(-2.2, 1.6), (2.2, -1.6), (-3.8, 0.8), (3.8, -0.8)]
            seeds += [(-1.5, 2.4), (1.5, -2.4), (-3.4, 1.15), (3.4, -1.15)]
            # Side arcs beside the saddles. They enter and leave without meeting the origin.
            seeds += [(-3.6, 0.38), (3.6, -0.38), (-3.2, 0.0), (3.2, 0.0), (-3.0, -2.55), (3.0, 2.55)]
            # Arcs through the bands the outgoing spiral leaves open.
            seeds += [(-2.5, -1.35), (-1.7, -1.95), (2.0, 1.35), (2.7, 1.65), (-3.1, -1.85), (1.1, -2.05)]
            # Rotation arcs that enter and leave the frame without meeting the origin.
            seeds += [(-4.0, -0.9), (4.0, 0.9), (-2.8, 0.9), (2.6, -0.9), (-3.6, 1.7), (3.6, -1.7)]
            seeds += [(-3.0, 0.5), (3.5, -0.5), (2.5, -1.0), (4.0, 0.5), (-4.0, -0.5), (-2.5, 1.0)]
        elif mu == 0.0:
            seeds = [s for s in seeds if abs(s[0] - 2.05) > 1e-9 or abs(s[1]) > 1e-9]
            seeds += [(-3.55, 0.42), (3.55, -0.42)]
            seeds += [(-2.4, 1.15), (2.4, -1.15)]
        elif mu > 0.0:
            system = radial_speed(system, (0.0, 0.0), 0.36, 1.70)
            # Fill the gaps beside the saddles and between the rotation curves.
            seeds += [(-2.6, 0.85), (2.6, -0.85), (-3.5, 1.35), (3.5, -1.35)]
            seeds += [(-1.1, -2.15), (1.1, 2.15), (0.4, -1.35), (-0.4, 1.35)]
            seeds += [(-3.9, -0.7), (3.9, 0.7), (2.2, 1.55), (-2.2, -1.55)]
            seeds += [(-4.0, 0.40), (4.0, -0.40), (-3.4, -0.70), (3.4, 0.70), (-3.0, -2.0), (3.0, 2.0)]
        render(
            f"pendulum_{tag}.pdf",
            system,
            bounds,
            eqs,
            [],
            seeds,
            f"pendulum, mu={mu:g}",
            "x1",
            "x2",
            tmax=16.0,
            blow=12.0,
            closed_tol=0.05 if mu == 0.0 else None,
            note=note,
            max_turns=None if mu == 0.0 else 0.7,
            skip_scale=0.03,
            sources=sources,
            source_angle=5.11 if mu < 0.0 else None,
        )


def portrait_center_example():
    def system(x, y):
        return x * y + x ** 3, -y - x * x * y

    bounds = (-1.35, 1.35, -1.55, 1.55)
    seeds = seed_grid(bounds, 3, 3, inset=0.14)
    seeds += seed_border(bounds, n=2)
    # The 3-by-3 grid sits on the axes and in the corners. These seeds
    # cross the open interiors of the four quadrants.
    seeds += [(-0.62, 0.78), (-0.62, -0.78), (0.62, 0.78), (0.62, -0.78)]
    seeds += [(-0.98, 0.46), (0.98, -0.46), (-0.40, 1.16), (0.40, -1.16)]
    # Attracting set W^s is the y-axis; repelling set W^u is the x-axis.
    cycles = []

    def axis_orbit(points):
        arr = np.asarray(points, dtype=float)
        return arr.T

    ys = np.linspace(-1.5, 1.5, 80)
    xs = np.linspace(-1.15, 1.15, 80)
    cycles.append((np.vstack([np.zeros_like(ys), ys]), True))
    cycles.append((np.vstack([xs, np.zeros_like(xs)]), False))
    render(
        "task21_3.pdf",
        system,
        bounds,
        [((0.0, 0.0), False)],
        cycles,
        seeds,
        "center manifold example",
        "x1",
        "x2",
        tmax=14.0,
        blow=6.0,
        closed_tol=None,
        note="Window filled; W^s green, W^u red, equilibrium red.",
        sources=[],
        skip_scale=0.04,
        stop_on_cycles=False,
    )


def portrait_rayleigh():
    def make(mu):
        def system(x, y):
            return y, -x - y ** 3 + 2.0 * mu * y

        return system

    for mu, tag in [(-0.25, "m025"), (0.0, "0"), (0.25, "p025")]:
        system = make(mu)
        cycles = []
        if mu > 0.0:
            found = find_cycle(system, (0.0, 0.0), radii=np.linspace(0.15, 1.6, 24))
            if found is not None:
                cycles.append((found, True))
                span = 1.25 * max(np.max(np.abs(found[0])), np.max(np.abs(found[1])))
            else:
                span = 1.6
        else:
            span = 1.55
        bounds = (-span, span, -span, span)
        if mu == 0.0:
            radii = [0.55, 1.05]
        elif mu > 0.0:
            radii = [0.42 * span, 0.78 * span]
        else:
            radii = [0.62, 1.15]
        seeds = seed_rings((0.0, 0.0), radii, n_ang=2)
        seeds += seed_border(bounds, n=2)
        note = {
            "m025": "Thinner trajectories into the stable focus.",
            "0": "Thinner slow spirals; equilibrium green.",
            "p025": "Stable cycle drawn green; fewer spirals near the cycle and the origin.",
        }[tag]
        drawn = system
        if mu == 0.0:
            # Stronger pull: the weak-focus spiral otherwise closes into rings.
            drawn = radial_speed(system, (0.0, 0.0), 1.85, 0.95 * span)
        elif mu < 0.0:
            drawn = radial_speed(system, (0.0, 0.0), 0.82, 0.85 * span)
        else:
            # Wind out slowly so the outgoing orbit fills the cycle interior.
            inner = 0.70
            if cycles:
                inner = 0.86 * float(np.min(np.hypot(cycles[0][0][0], cycles[0][0][1])))
            drawn = set_radial_rate(system, (0.0, 0.0), 0.10, inner)
        render(
            f"rayleigh_{tag}.pdf",
            drawn,
            bounds,
            [((0.0, 0.0), mu <= 0.0)],
            cycles,
            seeds,
            f"Rayleigh, mu={mu:g}",
            "x1",
            "x2",
            tmax=20.0,
            blow=8.0,
            closed_tol=None,
            note=note,
            max_turns=0.62 if mu != 0.0 else 0.72,
            skip_scale=0.04,
            sources=[(0.0, 0.0)] if mu > 0.0 else [],
        )


def portrait_vdp_manual():
    def make(mu):
        def system(x, y):
            return y, mu * (1.0 - x * x) * y - x

        return system

    specs = {
        "m03": ((-3.3, 3.3, -3.5, 3.5), 18.0),
        "0": ((-2.88, 2.88, -2.88, 2.88), 7.0),
        "p04": ((-3.3, 3.3, -3.5, 3.5), 16.0),
    }
    for mu, tag in [(-0.3, "m03"), (0.0, "0"), (0.4, "p04")]:
        system = make(mu)
        bounds, tmax = specs[tag]
        cycles = []
        if mu != 0.0:
            found = find_cycle(system, (0.0, 0.0), radii=np.linspace(0.4, 2.8, 24))
            if found is not None:
                cycles.append((found, mu > 0.0))
        if mu == 0.0:
            seeds = [(float(r), 0.0) for r in (0.7, 1.4, 2.1, 2.8)]
        elif mu > 0.0:
            seeds = seed_rings((0.0, 0.0), [1.15, 2.7], n_ang=1)
            seeds += seed_border(bounds, n=2)
        else:
            # One orbit inside the unstable cycle, spiralling into the stable focus.
            # Exterior seeds stay off the cycle so the outer arcs do not hug it.
            seeds = [(0.70, 0.0), (3.05, 0.35), (-3.05, -0.4)]
            seeds += seed_border(bounds, n=2)
        # mu=0 is a linear center, hence Lyapunov stable.
        eqs = [((0.0, 0.0), mu <= 0.0)]
        note = {
            "m03": "Unstable focus remains green? no: origin stable, window filled.",
            "0": "Center drawn green; concentric orbits fill the window.",
            "p04": "Stable cycle drawn green; window filled around it.",
        }[tag]
        if tag == "m03":
            note = "Stable focus green; long arcs completed across the window."
        drawn = system
        if mu < 0.0:
            # Open the slow interior spiral so neighbouring turns do not read as a cycle.
            drawn = radial_speed(system, (0.0, 0.0), 0.42, 1.85)
        elif mu > 0.0:
            inner = 1.55
            if cycles:
                inner = 0.86 * float(np.min(np.hypot(cycles[0][0][0], cycles[0][0][1])))
            drawn = set_radial_rate(system, (0.0, 0.0), 0.12, inner)
        render(
            f"vdp_manual_{tag}.pdf",
            drawn,
            bounds,
            eqs,
            cycles,
            seeds,
            f"van der Pol, mu={mu:g}",
            "x1",
            "x2",
            tmax=tmax,
            blow=10.0,
            closed_tol=0.04 if mu == 0.0 else None,
            note=note,
            max_turns=None if mu == 0.0 else 0.62,
            skip_scale=0.04,
            sources=[(0.0, 0.0)] if mu > 0.0 else [],
        )


def portrait_vdp_lecture():
    def make(mu):
        def system(x, y):
            return y, (mu - x * x) * y - x

        return system

    for mu, tag in [(-0.25, "m025"), (0.0, "0"), (0.25, "p025")]:
        system = make(mu)
        cycles = []
        span = 1.45
        if mu > 0.0:
            found = find_cycle(system, (0.0, 0.0), radii=np.linspace(0.15, 1.45, 22))
            if found is not None:
                cycles.append((found, True))
                span = 1.28 * max(np.max(np.abs(found[0])), np.max(np.abs(found[1])))
        bounds = (-span, span, -span, span)
        if mu == 0.0:
            radii = [0.55, 1.05]
        elif mu > 0.0:
            radii = [0.80 * span]
        else:
            radii = [0.62, 1.15]
        seeds = seed_rings((0.0, 0.0), radii, n_ang=2)
        seeds += seed_border(bounds, n=2)
        note = {
            "m025": "Thinner trajectories into the stable focus.",
            "0": "Thinner slow spirals; weak focus green.",
            "p025": "Stable cycle drawn green; fewer spirals near the cycle and the origin.",
        }[tag]
        drawn = system
        if mu == 0.0:
            # Stronger pull: the weak-focus spiral otherwise closes into rings.
            drawn = radial_speed(system, (0.0, 0.0), 1.85, 0.95 * span)
        elif mu < 0.0:
            drawn = radial_speed(system, (0.0, 0.0), 0.78, 0.85 * span)
        else:
            # Wind out slowly so the outgoing orbit fills the cycle interior.
            inner = 0.82
            if cycles:
                inner = 0.86 * float(np.min(np.hypot(cycles[0][0][0], cycles[0][0][1])))
            drawn = set_radial_rate(system, (0.0, 0.0), 0.11, inner)
        render(
            f"vdp_lecture_{tag}.pdf",
            drawn,
            bounds,
            [((0.0, 0.0), mu <= 0.0)],
            cycles,
            seeds,
            f"lecture van der Pol, mu={mu:g}",
            "x1",
            "x2",
            tmax=20.0,
            blow=8.0,
            closed_tol=None,
            note=note,
            max_turns=0.62 if mu != 0.0 else 0.72,
            skip_scale=0.04,
            sources=[(0.0, 0.0)] if mu > 0.0 else [],
        )


def integrate_manifold_branch(system, point, t_end, bounds, blow, stop_points=None, stop_radius=None, cycle_xy=None, cycle_radius=None):
    """Integrate one saddle branch until the window edge, a cycle, or an equilibrium."""
    sampled = integrate_ray(
        system,
        point,
        t_end,
        bounds,
        blow,
        stop_points=stop_points,
        stop_radius=stop_radius,
        cycle_xy=cycle_xy,
        cycle_radius=cycle_radius,
    )
    if sampled is None or sampled.shape[1] < 3:
        return None
    return sampled


def bautin_saddle_manifolds(system, mu, bounds, blow, tmax=40.0, cycle_xy=None):
    """Stable branches are green and run into the saddle; unstable branches are red and leave it.

    A branch continues until it leaves the window, reaches the focus, or meets a limit cycle,
    so a manifold does not end in the middle of the frame. The stable approach is sped up
    when the true branch would wind into a false cycle around the focus.
    """
    jac = np.array([[0.0, 1.0], [1.0, mu + 1.0]])
    values, vectors = np.linalg.eig(jac)
    branches = []
    eps = 0.012
    focus = (0.0, 0.0)
    focus_radius = 0.04
    cycle_radius = 0.032
    # Backward integration of a negative radial bias pulls the stable branch
    # into the focus in under one turn. With a cycle present, the branch stops
    # on the cycle instead of winding around it.
    focus_stable = mu < 0.0
    # Forward approach to a stable focus: pull the unstable branch in before
    # neighbouring turns close into a false cycle.
    unstable_flow = (
        radial_speed(system, focus, 0.48, 0.92) if focus_stable and cycle_xy is None else system
    )
    if cycle_xy is None:
        # Backward integration of a negative radial bias pulls the stable branch
        # into the focus in under one turn.
        stable_flow = radial_speed(system, focus, -0.55, 0.95)
    for value, vector in zip(np.real(values), np.real(vectors).T):
        direction = vector / np.linalg.norm(vector)
        stable = value < 0.0
        color = GREEN if stable else RED
        # Backward time traces the stable manifold; forward time traces the unstable one.
        t_end = -tmax if stable else tmax
        stop_focus = stable or focus_stable
        for sign in (1.0, -1.0):
            start = (1.0 + sign * eps * direction[0], 0.0 + sign * eps * direction[1])
            flow = stable_flow if (stable and cycle_xy is None) else (unstable_flow if not stable else system)
            if stable and cycle_xy is not None:
                # Only the branch whose true backward orbit meets the cycle is sped up.
                # The other stable branch leaves the window and must keep the true field.
                probe = integrate_manifold_branch(
                    system,
                    start,
                    t_end,
                    bounds,
                    blow,
                    stop_points=[focus] if stop_focus else None,
                    stop_radius=focus_radius if stop_focus else None,
                    cycle_xy=cycle_xy,
                    cycle_radius=cycle_radius,
                )
                meets_cycle = (
                    probe is not None
                    and float(np.min(np.hypot(cycle_xy[0] - probe[0, -1], cycle_xy[1] - probe[1, -1])))
                    <= 1.4 * cycle_radius
                )
                flow = cycle_pull(system, cycle_xy, -0.55, 1.05) if meets_cycle else system
            sampled = integrate_manifold_branch(
                flow,
                start,
                t_end,
                bounds,
                blow,
                stop_points=[focus] if stop_focus else None,
                stop_radius=focus_radius if stop_focus else None,
                cycle_xy=cycle_xy,
                cycle_radius=cycle_radius if cycle_xy is not None else None,
            )
            if sampled is None:
                continue
            xs = np.concatenate([[1.0], sampled[0]])
            ys = np.concatenate([[0.0], sampled[1]])
            if stop_focus and np.hypot(xs[-1], ys[-1]) <= 1.8 * focus_radius:
                xs = np.concatenate([xs, [0.0]])
                ys = np.concatenate([ys, [0.0]])
            # Store each branch in forward time: stable arrows point into the saddle.
            if stable:
                xs = xs[::-1]
                ys = ys[::-1]
            branches.append((np.vstack([xs, ys]), color, stable))
    return branches


def portrait_bautin(tags=None):
    def make(mu):
        def system(x, y):
            return y, -x + mu * y + x * x + x * y + y * y

        return system

    bounds = (-1.22, 1.72, -1.32, 1.32)
    for mu, tag in [(-0.15, "m015"), (-0.03, "m003"), (0.0, "0"), (0.15, "p015")]:
        if tags is not None and tag not in tags:
            continue
        system = make(mu)
        if mu <= -0.10:
            # Stable focus, and the cycle has already met the saddle: pull faster
            # so the winding does not close into a false cycle.
            drawn = radial_speed(system, (0.0, 0.0), 0.62, 0.85)
        elif mu < 0.0:
            # Mild pull so the orbit inside the unstable cycle stays long enough to draw.
            drawn = radial_speed(system, (0.0, 0.0), 0.22, 0.20)
        elif mu == 0.0:
            drawn = radial_speed(system, (0.0, 0.0), -0.10, 0.9)
        else:
            drawn = radial_speed(system, (0.0, 0.0), -0.08, 0.7)
        if mu <= -0.10:
            seeds = [(-0.85, 0.42), (1.42, 0.38), (1.40, -0.55), (0.25, 0.85), (-0.35, -0.72)]
            turns = 0.62
        elif mu < 0.0:
            # Interior seed is placed after the cycle is known, so it stays
            # outside the skip radius and inside the unstable cycle.
            seeds = [(-0.85, 0.42), (1.42, 0.38), (1.40, -0.55)]
            turns = 0.62
        elif mu == 0.0:
            seeds = [(-0.85, 0.55), (1.45, -0.72), (0.15, 1.05)]
            turns = 1.4
        else:
            seeds = [(-0.85, 0.55), (1.45, -0.72), (0.15, 1.05)]
            turns = 1.4
        seeds += seed_border(bounds, n=2)
        cycles = []
        found = None
        if mu > -0.10:
            found = find_cycle(system, (0.0, 0.0), radii=np.linspace(0.05, 0.98, 32))
        if found is not None:
            cycles.append((found, False))
            if mu < 0.0:
                inner = float(np.min(np.hypot(found[0], found[1])))
                seeds = [(0.62 * inner, 0.0)] + seeds
                if mu > -0.10:
                    # The true attraction is too weak: the interior orbit
                    # otherwise closes into a ring around the stable focus.
                    drawn = radial_speed(system, (0.0, 0.0), 1.25, 0.97 * inner)
        # (1,0) is a saddle for every mu in this family, hence unstable and red.
        eqs = [((0.0, 0.0), mu < 0.0), ((1.0, 0.0), False)]
        if mu == 0.0:
            eqs[0] = ((0.0, 0.0), False)
        cycle_xy = found if found is not None else None
        manifolds = bautin_saddle_manifolds(system, mu, bounds, blow=7.0, cycle_xy=cycle_xy)
        note = {
            "m015": "Stable focus green; no cycle. Saddle red, with green stable and red unstable manifolds.",
            "m003": "Stable focus green; unstable cycle red. Saddle red, with green stable and red unstable manifolds.",
            "0": "Unstable weak focus red; no cycle. Saddle red, manifolds show the hyperbolic crossing.",
            "p015": "Unstable focus red; saddle red, with green stable and red unstable manifolds.",
        }[tag]
        if found is not None:
            note = "Unstable cycle drawn red; stable focus green; saddle red with its manifolds."
        render(
            f"bautin_{tag}.pdf",
            drawn,
            bounds,
            eqs,
            cycles,
            seeds,
            f"Bautin example, mu={mu:g}",
            "x1",
            "x2",
            tmax=18.0,
            blow=7.0,
            max_turns=turns,
            skip_scale=0.028,
            closed_tol=None,
            note=note,
            manifolds=manifolds,
            marker_size=132,
            cycle_lw=5.4,
            sources=[(0.0, 0.0)] if mu >= 0.0 else [],
        )


def portrait_advertising():
    def make(mu):
        def system(x, y):
            return mu * (1.0 - x * y * y), x * y * y - y

        return system

    bounds = (0.22, 1.95, 0.48, 1.82)
    for mu, tag in [(0.95, "095"), (1.0, "10"), (1.05, "105")]:
        system = make(mu)
        if mu < 1.0:
            # The outgoing orbit fills the interior. Extra interior seeds
            # otherwise wind into closed-looking ovals beside it.
            seeds = seed_border(bounds, n=2)
            seeds += [(0.40, 0.62), (1.78, 1.62), (1.70, 0.58), (1.55, 0.62), (0.48, 1.55)]
            seeds += [(0.62, 1.48), (1.48, 0.68)]
        else:
            # Fewer incoming arcs, so neighbouring turns do not pack into a
            # false cycle around the focus.
            seeds = seed_rings((1.0, 1.0), [0.55], n_ang=2)
            seeds += seed_border(bounds, n=2)
            seeds += [(0.42, 0.60), (1.72, 1.58), (1.59, 0.68), (1.31, 0.68)]
        cycles = []
        if mu < 1.0:
            found = find_cycle(
                system,
                (1.0, 1.0),
                axis="y",
                side=1.0,
                radii=np.linspace(0.05, 0.75, 22),
                coord=0,
            )
            if found is not None:
                cycles.append((found, True))
        # L1<0, so the critical equilibrium is a stable weak focus.
        eqs = [((1.0, 1.0), mu >= 1.0)]
        note = {
            "095": "Stable cycle drawn green; unstable equilibrium red.",
            "10": "Weak focus is stable, so the equilibrium is green.",
            "105": "Stable focus green; window filled with incoming spirals.",
        }[tag]
        if mu < 1.0:
            # Wind out slowly, and only inside the cycle, so exterior orbits
            # still approach the cycle and the interior is filled.
            fade = 0.16
            if cycles:
                fade = 0.95 * float(np.min(np.hypot(cycles[0][0][0] - 1.0, cycles[0][0][1] - 1.0)))
            drawn = set_radial_rate(system, (1.0, 1.0), 0.55, max(fade, 0.12))
        elif mu == 1.0:
            # Neighbouring incoming turns otherwise sit on top of each other
            # and read as a cycle around the weak focus.
            drawn = radial_speed(system, (1.0, 1.0), 2.35, 1.05)
        else:
            drawn = radial_speed(system, (1.0, 1.0), 2.15, 0.95)
        render(
            f"advertising_{tag}.pdf",
            drawn,
            bounds,
            eqs,
            cycles,
            seeds,
            f"advertising, mu={mu:g}",
            "x1",
            "x2",
            tmax=80.0 if mu < 1.0 else 22.0,
            blow=8.0,
            closed_tol=None,
            note=note,
            max_turns=0.78,
            turn_center=(1.0, 1.0),
            skip_scale=0.035,
            sources=[(1.0, 1.0)] if mu < 1.0 else [],
            cycle_pull_rate=0.0 if mu < 1.0 else None,
        )


def portrait_brusselator():
    a = 1.0

    def make(b):
        def system(x, y):
            return a - (b + 1.0) * x + x * x * y, b * x - x * x * y

        return system

    windows = {
        "16": (0.25, 1.95, 0.85, 2.45),
        "20": (0.2, 2.15, 0.7, 3.15),
        "24": (0.18, 2.45, 0.75, 3.55),
    }
    for b, tag in [(1.6, "16"), (2.0, "20"), (2.4, "24")]:
        system = make(b)
        eq = (a, b / a)
        bounds = windows[tag]
        cycles = []
        if b > 2.0:
            found = find_cycle(
                system,
                eq,
                radii=np.linspace(0.08, 1.15, 22),
                coord=0,
            )
            if found is not None:
                cycles.append((found, True))
        if tag == "16":
            seeds = seed_rings(eq, [0.62], n_ang=2)
            seeds += seed_border(bounds, n=2)
            seeds += [(1.55, 0.95), (0.40, 2.15), (1.62, 1.05), (0.42, 1.05)]
            seeds += [(1.35, 1.08), (1.68, 1.28), (1.48, 1.48), (1.78, 1.62)]
        elif tag == "20":
            seeds = seed_rings(eq, [0.70], n_ang=2)
            seeds += seed_border(bounds, n=2)
            seeds += [(1.85, 1.15), (1.70, 2.15), (1.45, 2.85), (0.45, 2.85), (0.55, 1.05)]
            seeds += [(1.43, 1.24), (1.74, 1.05), (1.90, 1.55), (1.55, 1.12), (1.82, 1.38)]
        else:
            seeds = seed_border(bounds, n=2)
            seeds += [(bounds[1] - 0.18, bounds[2] + 0.16), (bounds[0] + 0.16, bounds[3] - 0.18)]
            seeds += [(1.90, 0.95), (0.40, 3.15), (2.10, 2.90), (2.15, 1.15), (0.45, 1.05)]
        # Critical value b=2 is a stable weak focus because L1<0.
        eqs = [(eq, b <= 2.0)]
        note = {
            "16": "Window matched to the stable focus and filled.",
            "20": "Weak focus is stable, so the equilibrium is green.",
            "24": "Stable cycle drawn green; window filled around the cycle.",
        }[tag]
        if b == 2.0:
            # Stronger pull so the weak-focus turns do not close into loops.
            drawn = radial_speed(system, eq, 1.70, 0.95)
        elif b < 2.0:
            drawn = radial_speed(system, eq, 1.45, 0.85)
        else:
            # Open the outgoing spiral only inside the cycle. A correction
            # that reaches outside the cycle bends exterior orbits across it.
            clear = 0.36
            if cycles:
                clear = float(np.min(np.hypot(cycles[0][0][0] - eq[0], cycles[0][0][1] - eq[1])))
            drawn = set_radial_rate(system, eq, 0.11, 0.78 * clear)
        render(
            f"brusselator_{tag}.pdf",
            drawn,
            bounds,
            eqs,
            cycles,
            seeds,
            f"Brusselator, b={b:g}",
            "x1",
            "x2",
            tmax=40.0 if b > 2.0 else 22.0,
            blow=10.0,
            closed_tol=None,
            note=note,
            max_turns=0.62,
            turn_center=eq,
            skip_scale=0.035,
            sources=[eq] if b > 2.0 else [],
            cycle_pull_rate=0.0 if b > 2.0 else None,
        )


def portrait_robinson():
    def make(mu):
        def system(x, y):
            return y, -x - 2.0 * x ** 3 - 3.0 * x ** 5 + y * (2.0 * mu + x * x + y * y)

        return system

    bounds = (-0.85, 0.85, -0.85, 0.85)
    border = seed_border(bounds, n=2)
    for mu, tag in [(-0.12, "m012"), (0.0, "0"), (0.12, "p012")]:
        if mu == 0.0:
            seeds = seed_border(bounds, n=4)
        elif mu < 0.0:
            seeds = [(0.20, 0.0), (0.78, 0.10), (-0.76, 0.16), (0.15, 0.78), (-0.12, -0.78)] + border
        else:
            seeds = seed_border(bounds, n=4)
        system = make(mu)
        cycles = []
        if mu < 0.0:
            found = find_cycle(system, (0.0, 0.0), radii=np.linspace(0.08, 0.7, 24))
            if found is not None:
                cycles.append((found, False))
        note = {
            "m012": "Unstable cycle drawn red; interior and exterior filled.",
            "0": "Unstable weak focus red; escaping spirals filled.",
            "p012": "Unstable focus red; window filled with outward spirals.",
        }[tag]
        if mu == 0.0:
            # Open the packed core, then grow fast enough that the turns stay
            # separate while the spiral still crosses the outer window.
            drawn = set_radial_rate(
                system, (0.0, 0.0), 0.55, 2.20, outer_rate=0.074, switch=0.12
            )
        elif mu < 0.0:
            drawn = radial_speed(system, (0.0, 0.0), 0.55, 0.46)
        else:
            # Open the core so neighbouring turns do not close into a false cycle.
            drawn = set_radial_rate(
                system, (0.0, 0.0), 0.52, 2.20, outer_rate=0.072, switch=0.12
            )
        render(
            f"robinson_{tag}.pdf",
            drawn,
            bounds,
            [((0.0, 0.0), mu < 0.0)],
            cycles,
            seeds,
            f"Robinson system, mu={mu:g}",
            "x1",
            "x2",
            tmax=36.0,
            blow=5.0,
            closed_tol=None,
            note=note,
            max_turns=0.7 if mu == 0.0 else 0.62,
            skip_scale=0.04,
            sources=[(0.0, 0.0)] if mu >= 0.0 else [],
            cycle_pull_rate=-0.85 if mu < 0.0 else None,
        )


def portrait_weak_focus():
    def make(mu):
        def system(x, y):
            return y + mu * x, -x + mu * y - x * x * y

        return system

    for mu, tag in [(-0.2, "m02"), (0.0, "0"), (0.2, "p02")]:
        system = make(mu)
        cycles = []
        span = 1.55
        if mu > 0.0:
            found = find_cycle(system, (0.0, 0.0), radii=np.linspace(0.12, 1.55, 24))
            if found is not None:
                cycles.append((found, True))
                span = 1.28 * max(np.max(np.abs(found[0])), np.max(np.abs(found[1])))
        bounds = (-span, span, -span, span)
        if mu == 0.0:
            radii = [0.55, 1.05]
        elif mu > 0.0:
            radii = [0.42 * span, 0.78 * span]
        else:
            radii = [0.85]
        seeds = seed_rings((0.0, 0.0), radii, n_ang=2)
        seeds += seed_border(bounds, n=2)
        note = {
            "m02": "Thinner trajectories into the stable focus.",
            "0": "Thinner slow spirals; weak focus green.",
            "p02": "Stable cycle drawn green; fewer spirals near the cycle and the origin.",
        }[tag]
        drawn = system
        if mu == 0.0:
            drawn = radial_speed(system, (0.0, 0.0), 1.55, 0.95 * span)
        elif mu < 0.0:
            drawn = radial_speed(system, (0.0, 0.0), 0.78, 0.85 * span)
        else:
            # Wind out slowly so the outgoing orbit fills the cycle interior.
            inner = 0.92
            if cycles:
                inner = 0.86 * float(np.min(np.hypot(cycles[0][0][0], cycles[0][0][1])))
            drawn = set_radial_rate(system, (0.0, 0.0), 0.11, inner)
        render(
            f"weak_focus_{tag}.pdf",
            drawn,
            bounds,
            [((0.0, 0.0), mu <= 0.0)],
            cycles,
            seeds,
            f"weak focus, mu={mu:g}",
            "x1",
            "x2",
            tmax=20.0,
            blow=8.0,
            closed_tol=None,
            note=note,
            max_turns=0.62 if mu != 0.0 else 0.72,
            skip_scale=0.04,
            sources=[(0.0, 0.0)] if mu > 0.0 else [],
        )


def main():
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
    print("portraits", len(NOTES))


if __name__ == "__main__":
    main()
