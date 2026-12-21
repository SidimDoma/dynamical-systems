import numpy as np
import matplotlib.pyplot as plt

def dx_dt(x, v):
    return v

def dv_dt(x, v):
    return -x - v + x**2 + v**2

N = 1500
t = np.linspace(0, 50, N)
t_neg = np.linspace(0, -50, N)
N1 = 700
t_in = np.linspace(0, 7, N1)

def runge_kutta(x, v, dt):
    k1x = dt * dx_dt(x, v)
    if abs(k1x) > 100000:
        return x, v
    k1v = dt * dv_dt(x, v)
    if abs(k1v) > 100000:
        return x, v

    k2x = dt * dx_dt(x + 0.5 * k1x, v + 0.5 * k1v)
    if abs(k2x) > 100000:
        return x, v
    k2v = dt * dv_dt(x + 0.5 * k1x, v + 0.5 * k1v)
    if abs(k2v) > 100000:
        return x, v

    k3x = dt * dx_dt(x + 0.5 * k2x, v + 0.5 * k2v)
    if abs(k3x) > 100000:
        return x, v
    k3v = dt * dv_dt(x + 0.5 * k2x, v + 0.5 * k2v)
    if abs(k3v) > 100000:
        return x, v

    k4x = dt * dx_dt(x + k3x, v + k3v)
    if abs(k4x) > 100000:
        return x, v
    k4v = dt * dv_dt(x + k3x, v + k3v)
    if abs(k4v) > 100000:
        return x, v

    x_new = x + (k1x + 2 * k2x + 2 * k3x + k4x) / 6
    v_new = v + (k1v + 2 * k2v + 2 * k3v + k4v) / 6
    if abs(x_new) > 2:
        return x, v
    if abs(v_new) > 2:
        return x, v
    return x_new, v_new

def runge_kutta_2(x, v, dt):
    k1x = dt * dx_dt(x, v)
    k1v = dt * dv_dt(x, v)
    k2x = dt * dx_dt(x + 0.5 * k1x, v + 0.5 * k1v)
    k2v = dt * dv_dt(x + 0.5 * k1x, v + 0.5 * k1v)
    k3x = dt * dx_dt(x + 0.5 * k2x, v + 0.5 * k2v)
    k3v = dt * dv_dt(x + 0.5 * k2x, v + 0.5 * k2v)
    k4x = dt * dx_dt(x + k3x, v + k3v)
    k4v = dt * dv_dt(x + k3x, v + k3v)
    x_new = x + (k1x + 2 * k2x + 2 * k3x + k4x) / 6
    v_new = v + (k1v + 2 * k2v + 2 * k3v + k4v) / 6
    return x_new, v_new

def func(t, runge_kutta, x0, v0):
    x = x0
    v = v0
    x_values = []
    v_values = []
    for i in range(len(t)):
        x_values.append(x)
        v_values.append(v)
        x, v = runge_kutta(x, v, t[1] - t[0])
    return x_values, v_values

def func_2(t, runge_kutta_2, x0, v0):
    x = x0
    v = v0
    x_values = []
    v_values = []
    for i in range(len(t)):
        x_values.append(x)
        v_values.append(v)
        x, v = runge_kutta_2(x, v, t[1] - t[0])
    return x_values, v_values

def arrows(N, x_values, y_values, a, b, c, d):
    str = np.zeros((N, 2))
    for i in range(N):
        str[i][0] = x_values[i]
        str[i][1] = y_values[i]
    for i in range(a, N - b, c):
        plt.quiver(
            str[i][0], str[i][1],
            str[i + d][0] - str[i][0],
            str[i + d][1] - str[i][1],
            scale_units="xy", angles="xy", scale=1, color="black", alpha=1, width=0.02
        )

def arrows_neg(N, x_values, y_values, a, b, c, d):
    str = np.zeros((N, 2))
    for i in range(N):
        str[i][0] = x_values[i]
        str[i][1] = y_values[i]
    for i in range(a, N - b, c):
        plt.quiver(
            str[i][0], str[i][1],
            str[i][0] - str[i + d][0],
            str[i][1] - str[i + d][1],
            scale_units="xy", angles="xy", scale=1, color="black", alpha=1, width=0.02
        )


# Initialize the plot
fig, ax = plt.subplots()
ax.set_xlim(-1., 1.9)
ax.set_ylim(-1.4, 1.5)

x0 = 0.5
v0 = -1.5
x_values1 , v_values1 = func ( t , runge_kutta , x0 , v0 )
plt.plot( x_values1 , v_values1 , color="black" )
arrows(N, x_values1 , v_values1 , 10, 1480 , 20 , 3 ) 


x0 = -0.3
v0 = -1.5
x_values1 , v_values1 = func ( t , runge_kutta , x0 , v0 )
plt.plot( x_values1 , v_values1 , color="black" )
arrows(N, x_values1 , v_values1 , 20, 1400 , 50 , 5 ) 


x0 = -0.407
v0 = -1.5
x_values1 , v_values1 = func ( t , runge_kutta , x0 , v0 )
plt.plot( x_values1 , v_values1 , color="black" )
arrows(N, x_values1 , v_values1 , 20, 1400 , 20 , 4 ) 
arrows(N, x_values1 , v_values1 , 400, 0 , 100 , 10 ) 


x0 = 0.9
v0 = -1.5
x_values1 , v_values1 = func ( t , runge_kutta , x0 , v0 )
plt.plot( x_values1 , v_values1 , color="black" )
arrows(N, x_values1 , v_values1 , 20, 1470 , 20 , 6 ) 


x0 = -0.49
v0 = -1.5
x_values1 , v_values1 = func ( t , runge_kutta , x0 , v0 )
plt.plot( x_values1 , v_values1 , color="black" )
arrows(N, x_values1 , v_values1 , 20, 1000 , 60 , 4 ) 


x0 = 1.5
v0 = -1.5
x_values1 , v_values1 = func ( t , runge_kutta , x0 , v0 )
plt.plot( x_values1 , v_values1 , color="black" )
arrows(N, x_values1 , v_values1 , 20, 1470 , 20 , 6 ) 


x0 = 1.64
v0 = -1.5
x_values1 , v_values1 = func ( t , runge_kutta , x0 , v0 )
plt.plot( x_values1 , v_values1 , color="black" )
arrows(N, x_values1 , v_values1 , 20, 1470 , 20 , 6 ) 

x0 = x_values1[100]
v0 = v_values1[100]
x_values1 , v_values1 = func ( t , runge_kutta , x0 , v0 )
plt.plot( x_values1 , v_values1 , color="black" )
arrows(N, x_values1 , v_values1 , 150, 1300 , 200 , 25 ) 


x0 = 1.9
v0 = -1.5
x_values1 , v_values1 = func ( t , runge_kutta , x0 , v0 )
plt.plot( x_values1 , v_values1 , color="black" )
arrows(N, x_values1 , v_values1 , 20, 1470 , 20 , 6 ) 


plt.scatter([0],[0], s=50, color='green', alpha=1, zorder=2)
plt.scatter([1],[0] , s=50, color='red', alpha=1, zorder=2)



plt.xlabel( "x" )
plt.ylabel( "y" )
plt.grid()
plt.show()

