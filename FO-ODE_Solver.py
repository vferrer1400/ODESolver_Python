
# requirements:
#   pip install numpy scipy matplotlib

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

import TestModels
import ATSModel

def solve_odes_scipy(
    f,                  # callable f(t, y, **params) -> dy/dt (shape: (n,))
    t_span,             # (t0, tf)
    y0,                 # initial state, array-like shape (n,)
    t_eval=None,        # optional time grid for saved output (array-like)
    method="RK45",      # "RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA"
    rtol=1e-6,
    atol=1e-9,
    jac=None,           # optional Jacobian: jac(t, y, **params) -> (n, n)
    vectorized=False,
    **params            # keyword parameters passed to f (and jac)
):
    """
    Solve a system of n first-order ODEs: y'(t) = f(t, y, **params)
    """
    y0 = np.asarray(y0, dtype=float)

    # If not provided, build a reasonable evaluation grid (useful for plotting)
    if t_eval is None:
        t_eval = np.linspace(t_span[0], t_span[1], 500)

    # Wrap f and jac to match solve_ivp signature f(t,y)
    def f_wrapped(t, y):
        return np.asarray(f(t, y, **params), dtype=float)

    def jac_wrapped(t, y):
        return None if jac is None else np.asarray(jac(t, y, **params), dtype=float)

    sol = solve_ivp(
        fun=f_wrapped,
        t_span=t_span,
        y0=y0,
        t_eval=t_eval,
        method=method,
        rtol=rtol,
        atol=atol,
        jac=jac_wrapped if jac is not None else None,
        vectorized=vectorized,
        dense_output=False,
    )

    if not sol.success:
        raise RuntimeError(f"Integration failed: {sol.message}")

    return sol.t, sol.y  # t shape (m,), y shape (n, m)

if __name__ == "__main__":
    # # Initial conditions
    # y0 = [10.0, 5.0]
    # # Time span
    # t_span = (0.0, 40.0)
    # # Optional sampling points for output
    # t_eval = np.linspace(t_span[0], t_span[1], 800)

    # # Solve (non-stiff) 
    # t, y = solve_odes_scipy(
    #     f=mixing_tanks,
    #     t_span=t_span,
    #     y0=y0,
    #     t_eval=t_eval,
    #     method="RK45",   # try "BDF" or "Radau" if your system is stiff
    #     rtol=1e-6,
    #     atol=1e-9,
    #     alpha=1.1, beta=0.4, delta=0.1, gamma=0.4,
    # )

    # # Initial conditions
    # y0 = [0.0, 150.0, 75.0]
    # # Time span
    # t_span = (0.0, 100.0)
    # # Optional sampling points for output
    # t_eval = np.linspace(t_span[0], t_span[1], 800)

    # # Solve (non-stiff)
    # t, y = solve_odes_scipy(
    #     f=TestModels.mixing_tanks,
    #     t_span=t_span,
    #     y0=y0,
    #     t_eval=t_eval,
    #     method="RK45",   # try "BDF" or "Radau" if your system is stiff
    #     rtol=1e-6,
    #     atol=1e-9,
    #     a11=0.02, a12=0.02, a13 = 0.01, 
    #     a21=0.02, a22=0.02, a23 = 0.01,
    #     a31=0.01, a32=0.01, a33 = 0.03
    # )

    # # Plot
    # plt.figure(figsize=(8, 4))
    # plt.plot(t, y[0], label="m(t)")
    # plt.plot(t, y[1], label="M(t)")
    # plt.plot(t, y[2], label="L(t)")
    # plt.plot(t, y[3], label="F(t)")
    # plt.xlabel("t")
    # plt.ylabel("state")
    # plt.title("Time evolution of atherosclerotic plaques")
    # plt.grid(True, alpha=0.3)
    # plt.legend()
    # plt.tight_layout()
    # plt.show()


    # Initial conditions
    y0 = [1.0, 1.0, 1.0, 0.0]
    # Time span
    t_span = (0.0, 500.0)
    # Optional sampling points for output
    t_eval = np.linspace(t_span[0], t_span[1], 800)

    # Solve (non-stiff)
    t, y = solve_odes_scipy(
        f=ATSModel.atherosclerotic_plaques,
        t_span=t_span,
        y0=y0,
        t_eval=t_eval,
        method="RK45",   # try "BDF" or "Radau" if your system is stiff
        rtol=1e-6,
        atol=1e-9,
        k11=ATSModel.paramms['k11'], k12=ATSModel.paramms['k12'], k13=ATSModel.paramms['k13'], k14=ATSModel.paramms['k14'],
        k21=ATSModel.paramms['k21'], k22=ATSModel.paramms['k22'], k23=ATSModel.paramms['k23'], k24=ATSModel.paramms['k24'],
        k31=ATSModel.paramms['k31'], k32=ATSModel.paramms['k32'], k33=ATSModel.paramms['k33'], k34=ATSModel.paramms['k34'],
        k41=ATSModel.paramms['k41'], k42=ATSModel.paramms['k42'], k43=ATSModel.paramms['k43'], k44=ATSModel.paramms['k44']
    )

    fig, axes = plt.subplots(nrows = 2, ncols = 2, figsize=(12, 8))
    axes[1, 0].plot(t, y[0], label="m(t)", color='blue')
    axes[1, 0].set_xlabel("t")
    axes[1, 0].set_ylabel("m(t)")
    axes[1, 0].set_xlim(0, 500)
    axes[1, 0].set_ylim(0, 3)
    axes[1, 0].grid(True)

    axes[0, 0].plot(t, y[1], label="M(t)", color='orange')
    axes[0, 0].set_xlabel("t")
    axes[0, 0].set_ylabel("M(t)")
    axes[0, 0].set_xlim(0, 500)
    axes[0, 0].set_ylim(0, 2)
    axes[0, 0].grid(True)

    axes[0, 1].plot(t, y[2], label="L(t)", color='green')
    axes[0, 1].set_xlabel("t")
    axes[0, 1].set_ylabel("L(t)")
    axes[0, 1].set_xlim(0, 500)
    axes[0, 1].set_ylim(0, 0.4)
    axes[0, 1].grid(True)

    axes[1, 1].plot(t, y[3], label="F(t)", color='red')
    axes[1, 1].set_xlabel("t")
    axes[1, 1].set_ylabel("F(t)")
    axes[1, 1].set_xlim(0, 500)
    axes[1, 1].set_ylim(0, 75)
    axes[1, 1].grid(True)

    plt.show()