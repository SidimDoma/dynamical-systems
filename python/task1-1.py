import numpy as np
import matplotlib.pyplot as plt

t = np.linspace(0, 2 * np.pi, 500)
x = np.sin(t)
y = np.sin(2 * t)


plt.figure(figsize=(8, 6))
plt.plot(x, y, label=r"$\varphi^t = (\sin t, \sin(2t))$", color='black')
plt.xlabel(r"$\sin(t)$")
plt.ylabel(r"$\sin(2t)$")
for i in range(0, len(t), 50):
    plt.arrow(x[i], y[i], x[i + 1] - x[i], y[i + 1] - y[i],
              shape='full', lw=0, length_includes_head=True, head_width=0.05, color="black")
plt.legend()
plt.grid()
plt.axis('equal')
plt.show()
