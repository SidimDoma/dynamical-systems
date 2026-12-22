from drawing import portrait, finish, np
from scipy.integrate import solve_ivp


def field(t, x):
    x1, x2 = x
    return x2, (1-x1*x1)*x2-x1


def section(t, x):
    return x[0]


section.direction = 1
p = portrait(field, 3.15, 3.35, 3.6)


def curve(start, end, color, width, marks):
    t = np.linspace(0, end, 1500)
    x = solve_ivp(field, (0, end), start, t_eval=t,
                  rtol=1e-10, atol=1e-12).y
    p.ax.plot(*x, color=color, lw=width)
    for fraction in marks:
        k = int(fraction*len(t))
        v = np.array(field(0, x[:, k]))
        v *= 0.19/np.linalg.norm(v)
        p.ax.annotate("", x[:, k]+v/2, x[:, k]-v/2,
                      arrowprops=dict(arrowstyle="-|>",
                                      color="black",
                                      shrinkA=0, shrinkB=0))


orbit = solve_ivp(field, (0, 60), (0, 2), events=section,
                  rtol=1e-11, atol=1e-13)
period = np.diff(orbit.t_events[0])[-1]
curve((0.15, 0), 6.6, "black", 0.9, [0.43, 0.78])
for sign in [-1, 1]:
    curve((2.72*sign, 2.45*sign), 1.65,
          "black", 0.9, [0.11, 0.68])
curve(orbit.y_events[0][-1], period, "green",
      2.8, [0.08, 0.32, 0.58, 0.82])
finish(p, "vdp", [((0, 0), False)])
