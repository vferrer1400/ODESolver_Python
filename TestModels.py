# First Order ODE
import numpy as np

# -----------------------------
# Example: Lotka–Volterra system (2D)
# y = [x, y] with parameters alpha, beta, delta, gamma
def lotka_volterra(t, y, alpha=1.1, beta=0.4, delta=0.1, gamma=0.4):
    x, z = y
    dxdt = alpha * x - beta * x * z
    dzdt = delta * x * z - gamma * z
    return np.array([dxdt, dzdt])

# -----------------------------
# Mixing Tanks
# y =[y1, y2, y3] with parameters a11, a12, a21, a22
def mixing_tanks(t, y, 
                 a11=0.02, a12=0.02, a13 = 0.01, 
                 a21=0.02, a22=0.02, a23 = 0.01,
                 a31=0.01, a32=0.01, a33 = 0.03):
    y1, y2, y3= y
    dy1dt = - a11 * y1 + a12 * y2 + a13 * y3
    dy2dt = a21 * y1 - a22 * y2 + a23 * y3
    dy3dt = a31 * y1 - a32 * y2 - a33 * y3
    return np.array([dy1dt, dy2dt, dy3dt])