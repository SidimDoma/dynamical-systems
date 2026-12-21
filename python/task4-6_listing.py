from mpl_toolkits.mplot3d import Axes3D
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

def dx_dt(x, y, z, alpha):
    return -y + x * (1 - x**2 - y**2)

def dy_dt(x, y, z, alpha):
    return x + y * (1 - x**2 - y**2)

def dz_dt(x, y, z, alpha):
    return alpha * z

alpha = 0.7
t_span = np.linspace(0, 10, 10000)

# System of equations for 3D integration
def system_3d(state, t, alpha):
    x, y, z = state
    dx = dx_dt(x, y, z, alpha)
    dy = dy_dt(x, y, z, alpha)
    dz = dz_dt(x, y, z, alpha)
    return [dx, dy, dz]

initial_conditions = [
    (0.01, 0.01, 0),   # Inside cylinder
    (1, 0, 0.7),       # On cylinder
    (1.8, 2, 0.2),       # Outside cylinder
    (2, 2, -0.2)       # Outside cylinder
]

trajectories = []
for ic in initial_conditions:
    trajectory = np.zeros((len(t_span), 3))
    trajectory[0] = ic  # Set the initial condition
    for i in range(1, len(t_span)):
        x, y, z = trajectory[i - 1]
        dx, dy, dz = system_3d((x, y, z), t_span[i], alpha)
        trajectory[i] = trajectory[i - 1] + np.array([dx, dy, dz]) * (t_span[1] - t_span[0])
    trajectories.append(trajectory)

fig = plt.figure(figsize=(10, 6))
ax = fig.add_subplot(111, projection='3d')

# Plot cylinder
cylinder_z = np.linspace(-200, 200, 100)
for theta in np.linspace(0, 2 * np.pi, 200):
    x_cyl = np.cos(theta)
    y_cyl = np.sin(theta)
    ax.plot(x_cyl * np.ones_like(cylinder_z), y_cyl * np.ones_like(cylinder_z), cylinder_z, "r--", alpha=0.1)





colors = ['r', 'g', 'm', 'b']
offsets = [6000,3300,8000,8000]
for traj, color, offset in zip(trajectories, colors, offsets):
    if color == 'g':
        ax.plot(traj[:8000, 0], traj[:8000, 1], traj[:8000, 2], color=color, label=f"initial: {traj[0]}", marker = "<" if i!=1 else ">",markeredgecolor='black', markeredgewidth=0.1, markevery=offset)
        
    else:
        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], color=color, label=f"initial: {traj[0]}", marker = "<" if i!=1 else ">",markeredgecolor='black', markeredgewidth=0.1, markevery=offset)

        # Plot the triangles with direction

ax.scatter(0,0,0,color = 'r',s = 50, label= "unstable equilibrium")
plt.title(f"Phase portrait with $\\alpha$ = {alpha}")
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.set_zlabel("$x_3$")
ax.legend()
plt.show()
