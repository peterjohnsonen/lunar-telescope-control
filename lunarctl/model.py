"""Equations of motion, state-space realization and linear analysis.

State vector s = [x, x_dot, theta, theta_dot]; control u = F (base force, N);
disturbance d = [y, y_dot] (filtered ground displacement and velocity).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg, signal

from .params import Params


# ---------------------------------------------------------------------------
# State space (thesis eqs. 28-35, with the B matrix corrected; see report)
# ---------------------------------------------------------------------------
def state_space(p: Params):
    """Continuous-time (A, B, E, C) of the linearized model.

    Note: the thesis prints B = [0, -Ml/alpha, 0, (m+M)/alpha]^T (eq. 33), which
    is the response to a *torque*. The numbers it reports (G(s), controllability
    matrix) correspond to the force input below, B = [0, I_O/alpha, 0, -Ml/alpha]^T.
    """
    m, M, l, g = p.m, p.M, p.l, p.g
    k, c, K, ct, IO, a = p.k, p.c, p.K, p.ct, p.IO, p.alpha
    A = np.array([
        [0.0, 1.0, 0.0, 0.0],
        [-IO * k / a, -IO * c / a, (M * l * K - M**2 * l**2 * g) / a, M * l * ct / a],
        [0.0, 0.0, 0.0, 1.0],
        [M * l * k / a, M * l * c / a, (m + M) * (M * l * g - K) / a, -(m + M) * ct / a],
    ])
    B = np.array([[0.0], [IO / a], [0.0], [-M * l / a]])
    E = np.array([
        [0.0, 0.0],
        [IO * k / a, IO * c / a],
        [0.0, 0.0],
        [-M * l * k / a, -M * l * c / a],
    ])
    C = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    return A, B, E, C


@dataclass
class Discrete:
    Ad: np.ndarray
    Bd: np.ndarray
    Ed: np.ndarray
    C: np.ndarray
    dt: float


def discretize(p: Params, dt: float = 0.01) -> Discrete:
    """Zero-order-hold discretization (thesis eqs. 36-40), via the matrix exponential
    of the augmented matrix (no inverse of A needed)."""
    A, B, E, C = state_space(p)
    n, nb, ne = A.shape[0], B.shape[1], E.shape[1]
    big = np.zeros((n + nb + ne, n + nb + ne))
    big[:n, :n] = A
    big[:n, n:n + nb] = B
    big[:n, n + nb:] = E
    Phi = linalg.expm(big * dt)
    return Discrete(Phi[:n, :n], Phi[:n, n:n + nb], Phi[:n, n + nb:], C, dt)


# ---------------------------------------------------------------------------
# Continuous dynamics for simulation (thesis eqs. 22-26)
# ---------------------------------------------------------------------------
def accelerations_linear(p: Params, s, y, yd, F=0.0):
    """x_ddot, theta_ddot of the linearized model (eqs. 22-23)."""
    x, xd, th, thd = s
    m, M, l, g, k, c, K, ct, IO, a = (p.m, p.M, p.l, p.g, p.k, p.c, p.K, p.ct, p.IO, p.alpha)
    xdd = (M * l * (th * (K - M * g * l) + ct * thd) + IO * (k * (y - x) + c * (yd - xd) + F)) / a
    thdd = ((m + M) * (th * (M * g * l - K) - ct * thd) + M * l * (k * (x - y) + c * (xd - yd) - F)) / a
    return xdd, thdd


def accelerations_nonlinear(p: Params, s, y, yd, F=0.0):
    """x_ddot, theta_ddot of the full nonlinear model (eqs. 25-26)."""
    x, xd, th, thd = s
    m, M, l, g, k, c, K, ct, IO = (p.m, p.M, p.l, p.g, p.k, p.c, p.K, p.ct, p.IO)
    cs, sn = np.cos(th), np.sin(th)
    den = IO * (m + M) - M**2 * l**2 * cs**2
    xdd = (M * l * cs * (K * th - M * g * l * sn) + M * l * thd * (IO * thd * sn + ct * cs)
           + IO * (k * (y - x) + c * (yd - xd) + F)) / den
    thdd = ((m + M) * (M * g * l * sn - K * th - ct * thd) - M**2 * l**2 * thd**2 * cs * sn
            + M * l * cs * (k * (x - y) + c * (xd - yd) - F)) / den
    return xdd, thdd


# ---------------------------------------------------------------------------
# Linear analysis (thesis section 3.1.1 - 3.1.3)
# ---------------------------------------------------------------------------
def transfer_functions(p: Params):
    """Numerator/denominator coefficients of G(s) (u -> [x, theta]) and
    Gd(s) (d -> [x, theta]), as in the thesis."""
    A, B, E, C = state_space(p)
    D = np.zeros((2, 1))
    G = signal.ss2tf(A, B, C, D, input=0)
    Gd_y = signal.ss2tf(A, E, C, np.zeros((2, 2)), input=0)
    Gd_yd = signal.ss2tf(A, E, C, np.zeros((2, 2)), input=1)
    return G, Gd_y, Gd_yd


def poles(p: Params):
    A, *_ = state_space(p)
    return np.linalg.eigvals(A)


def modal_table(p: Params):
    """Natural frequency and damping ratio of each mode."""
    lam = poles(p)
    lam = lam[np.imag(lam) > 0]
    lam = lam[np.argsort(np.abs(lam))]
    wn = np.abs(lam)
    return [(float(w), float(-np.real(z) / w)) for z, w in zip(lam, wn)]


def lyapunov_P(p: Params, Q=None, convention: str = "eq46"):
    """Lyapunov matrix for the stability test.

    convention="eq46":   solve A^T P + P A + Q = 0, the equation written in the thesis.
    convention="matlab": solve A X + X A^T + Q = 0, which is what MATLAB's lyap(A, Q)
                         computes; this reproduces the matrix printed in the thesis.
    Both are positive definite exactly when A is Hurwitz, so either proves stability.
    """
    A, *_ = state_space(p)
    Q = np.eye(4) if Q is None else Q
    if convention == "matlab":
        return linalg.solve_continuous_lyapunov(A, -Q)
    return linalg.solve_continuous_lyapunov(A.T, -Q)


def controllability(p: Params):
    A, B, *_ = state_space(p)
    return np.hstack([np.linalg.matrix_power(A, i) @ B for i in range(4)])


def observability(p: Params):
    A, _, _, C = state_space(p)
    return np.vstack([C @ np.linalg.matrix_power(A, i) for i in range(4)])


def bode(p: Params, w):
    """Magnitude (dB) and unwrapped phase (deg) of every input/output pair,
    H(jw) = C (jw I - A)^-1 b."""
    A, B, E, C = state_space(p)
    Bfull = np.hstack([B, E])
    names_in = ["F", "y", "y_dot"]
    names_out = ["x", "theta"]
    n = A.shape[0]
    H = np.empty((len(w), 2, 3), dtype=complex)
    for i, wi in enumerate(w):
        H[i] = C @ np.linalg.solve(1j * wi * np.eye(n) - A, Bfull)
    out = {}
    for j, nin in enumerate(names_in):
        for i, nout in enumerate(names_out):
            h = H[:, i, j]
            out[(nin, nout)] = (20 * np.log10(np.abs(h)), np.degrees(np.unwrap(np.angle(h))))
    return out
