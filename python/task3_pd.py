import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import Normalize

alpha = np.linspace(-2, 2, 500)
beta = np.linspace(-1, 3, 500)
ALPHA, BETA = np.meshgrid(alpha, beta)

# solution existence condition
condition1 = 1 + ALPHA - BETA > 0
condition2 = 1 - ALPHA - BETA < 0

# solution count
solutions = condition1.astype(int) + condition2.astype(int)

# plot
plt.figure(figsize=(6, 6))
cmap = plt.get_cmap("coolwarm", 3)
norm = Normalize(vmin=0, vmax=2) 

# filling
plt.contourf(ALPHA, BETA, solutions, levels=[-0.5, 0.5, 1.5, 2.5], cmap=cmap)

# colors for contours
plt.contour(
    ALPHA, BETA, solutions, levels=[0.5,1.5],
    colors=[cmap(norm(0)), cmap(norm(1))], linewidths=2
)

# base black contour
plt.contour(
    ALPHA, BETA, solutions, levels=[0.5, 1.5],
    colors="black",linestyles="--", linewidths=2
)

# legend
legend_colors = [cmap(0), cmap(1), cmap(2)]
legend_labels = ["no solutions", "1 solution", "2 solutions"]
patches = [Patch(color=legend_colors[i], label=legend_labels[i]) for i in range(3)]
plt.legend(handles=patches, loc="upper left", title="number of solutions")


plt.xlabel("\u03b1")
plt.ylabel("\u03b2")
plt.grid(True, linestyle='--', alpha=0.7)

plt.show()