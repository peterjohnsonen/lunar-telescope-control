"""Controller design: discrete LQR and the thesis sliding surface."""

from __future__ import annotations

import numpy as np
from scipy import linalg

THESIS_SURFACE = np.array([0.0, 1.0, 0.0, 1.0])   # S = x_dot + theta_dot (eq. 54)


def dlqr(disc, Q, R):
    """Discrete-time LQR gain K = (R + Bd^T P Bd)^-1 Bd^T P Ad, with P from the DARE."""
    Q = np.atleast_2d(np.asarray(Q, dtype=float))
    R = np.atleast_2d(np.asarray(R, dtype=float))
    P = linalg.solve_discrete_are(disc.Ad, disc.Bd, Q, R)
    K = np.linalg.solve(R + disc.Bd.T @ P @ disc.Bd, disc.Bd.T @ P @ disc.Ad)
    return K.ravel(), P


def lqr_from_diag(disc, q_x, q_th, r, q_xd=0.0, q_thd=0.0):
    """Thesis parameterization: Q = diag(q_x, q_xd, q_th, q_thd), R = r."""
    return dlqr(disc, np.diag([q_x, q_xd, q_th, q_thd]), [[r]])[0]


def closed_loop_poles(disc, K):
    Acl = disc.Ad - disc.Bd @ np.atleast_2d(K)
    return np.linalg.eigvals(Acl)


def sliding_surface_lqr(disc, Q, R=1.0):
    """Design a sliding surface from an LQR solution (improvement).

    With P the DARE solution, choosing c = Bd^T P makes the sliding variable the
    direction along which the optimal cost-to-go decreases fastest; the surface
    then contains position terms, so the motion on S = 0 also drives x and theta
    to zero.
    """
    P = linalg.solve_discrete_are(disc.Ad, disc.Bd, np.atleast_2d(Q), np.atleast_2d(R))
    c = (disc.Bd.T @ P).ravel()
    return c / np.linalg.norm(c)


def kalman_gain(disc, W, V):
    """Steady-state Kalman filter gain (filter form) for
        x[n+1] = Ad x[n] + Bd u[n] + w[n],  y[n] = C x[n] + v[n],
    with cov(w) = W (4x4) and cov(v) = V (2x2). Returns L (4x2)."""
    P = linalg.solve_discrete_are(disc.Ad.T, disc.C.T, W, V)
    S = disc.C @ P @ disc.C.T + V
    return P @ disc.C.T @ np.linalg.inv(S)


def disturbance_covariance(disc, d):
    """Process-noise covariance W = Ed cov(d) Ed^T estimated from a ground-motion record
    (plus a tiny regularization so the Riccati equation is well posed)."""
    W = disc.Ed @ np.cov(d.T) @ disc.Ed.T
    return W + 1e-18 * np.eye(4)
