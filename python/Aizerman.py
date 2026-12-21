import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

def f(x):
    return np.tanh(3 * x) - np.tanh(x) + x

def system(t, state):
    x, y, z = state
    dxdt = y - f(x)
    dydt = z - x
    dzdt = -x
    return [dxdt, dydt, dzdt]



def plot_trajectories(initial_conditions, t_span=(0, 20), t_eval=None, save_as=None):
    if t_eval is None:
        t_eval = np.linspace(t_span[0], t_span[1], 1000)

    colors = ['green', 'black', 'gray', 'blue']

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    for i, initial_condition in enumerate(initial_conditions):
        solution = solve_ivp(system, t_span, initial_condition, t_eval=t_eval, method='RK45')

        if solution.success:
            x, y, z = solution.y

            color = colors[i] if i < len(colors) else 'blue'
            ax.plot(x, y, z, color=color)

            ax.scatter(initial_condition[0], initial_condition[1], initial_condition[2], color=color, s=50)
            ax.text(initial_condition[0], initial_condition[1], initial_condition[2] + 0.5,
                    f'{chr(65 + i)}',
                    color='red', fontsize=12)


        else:
            print(f"Failed to solve the system for initial condition {initial_condition}.")


    ax.scatter(0, 0, 0, color='blue', s=50)
    ax.text(0, 0, 0 + 0.5, 'O', color='red', fontsize=12)

    ax.set_xlabel('$x_1$')
    ax.set_ylabel('$x_2$')
    ax.set_zlabel('$x_3$')

    if save_as:
        plt.savefig(save_as, format='svg')

    plt.show()

initial_points = [[-6.5, -12.8, -6.12], [-10, -10, -2], [-8, -9.92, -1], [1, 3, 2]]
t_span = (0, 100)
t_eval = np.linspace(t_span[0], t_span[1], 1000)

plot_trajectories(initial_points, t_span=t_span, t_eval=t_eval, save_as='trajectories.svg')