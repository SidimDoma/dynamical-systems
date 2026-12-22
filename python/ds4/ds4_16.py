from drawing import portrait, flow, cycle, ring, finish, np

p = portrait(cycle)
for theta in np.arange(4)*np.pi/2 + 0.21:
    direction = np.array([np.cos(theta), np.sin(theta)])
    flow(p, 0.095*direction, 3.2)
    flow(p, 1.49*direction, 0.62)
ring(p, "green")
finish(p, 16, [((0, 0), False)])
