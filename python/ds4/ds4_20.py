from drawing import portrait, flow, loop, ring, finish, np

p = portrait(loop)
for theta in np.arange(4)*np.pi/2 + 0.21:
    direction = np.array([np.cos(theta), np.sin(theta)])
    flow(p, 0.095*direction, 3.2)
    flow(p, 1.48*direction, 1.15 if theta < 1 else 0.38)
ring(p, "black")
finish(p, 20, [((0, 0), False), ((1, 0), False)])
