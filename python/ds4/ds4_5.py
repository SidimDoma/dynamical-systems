from drawing import portrait, flow, finish, np

def focus(t, state):
    x, y = state
    return [x-y, x+y]

p = portrait(focus)
for theta in np.arange(8)*np.pi/4:
    start = 0.04*np.array([np.cos(theta), np.sin(theta)])
    flow(p, start, np.log(1.47/0.04))
finish(p, 5, [((0, 0), False)])
