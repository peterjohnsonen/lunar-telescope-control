"""Performance metrics (thesis section 4) and optimization costs (eq. 60)."""

from __future__ import annotations

import numpy as np


def thesis_cost(X, dt):
    """f = sum_n x[n]^T x[n] dt (eq. 60). Mixes m, m/s, rad and rad/s."""
    return float(np.sum(X * X) * dt)


def normalized_cost(X, U, dt, x_ref, th_ref, u_ref, rho=0.0):
    """Unit-consistent alternative: each output scaled by an allowable value.

        J = sum [ (x/x_ref)^2 + (theta/th_ref)^2 + rho (u/u_ref)^2 ] dt
    """
    return float(np.sum((X[:, 0] / x_ref) ** 2 + (X[:, 2] / th_ref) ** 2
                        + rho * (U / u_ref) ** 2) * dt)


def report(X, U, t=None, final_window=None):
    """MSE of x and theta (eq. 62), peak control force (kN) and steady-state error.

    The thesis takes the steady-state error at the last sample; ``final_window``
    (seconds, requires t) gives the more robust RMS over the end of the record."""
    out = {
        "mse_x": float(np.mean(X[:, 0] ** 2)),
        "mse_th": float(np.mean(X[:, 2] ** 2)),
        "umax_kN": float(np.max(np.abs(U)) / 1e3),
        "ss_x": float(abs(X[-1, 0])),
        "ss_th": float(abs(X[-1, 2])),
        "peak_x": float(np.max(np.abs(X[:, 0]))),
        "peak_th": float(np.max(np.abs(X[:, 2]))),
    }
    if final_window is not None and t is not None:
        w = t >= t[-1] - final_window
        out["rms_end_x"] = float(np.sqrt(np.mean(X[w, 0] ** 2)))
        out["rms_end_th"] = float(np.sqrt(np.mean(X[w, 2] ** 2)))
    return out
