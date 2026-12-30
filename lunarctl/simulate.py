"""Fast simulators (numba-compiled when available, pure numpy fallback otherwise).

Open loop:   continuous linear / nonlinear EOM, fixed-step RK4 at the record's dt.
Closed loop: ZOH-discretized model x[n+1] = Ad x[n] + Bd u[n] + Ed d[n] with
             LQR or discrete sliding-mode control (thesis eqs. 36, 51-56).
"""

from __future__ import annotations

import numpy as np

try:  # numba makes each 100,000-step simulation take ~1 ms
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        def wrap(f):
            return f
        return wrap(args[0]) if args and callable(args[0]) else wrap

from .params import Params


# ---------------------------------------------------------------------------
# Open-loop continuous simulation
# ---------------------------------------------------------------------------
@njit(cache=True)
def _deriv(s, y, yd, F, prm, nonlinear):
    m, M, l, g, k, c, K, ct, IO = prm[0], prm[1], prm[2], prm[3], prm[4], prm[5], prm[6], prm[7], prm[8]
    x, xd, th, thd = s[0], s[1], s[2], s[3]
    if nonlinear:
        cs = np.cos(th)
        sn = np.sin(th)
        den = IO * (m + M) - M * M * l * l * cs * cs
        xdd = (M * l * cs * (K * th - M * g * l * sn) + M * l * thd * (IO * thd * sn + ct * cs)
               + IO * (k * (y - x) + c * (yd - xd) + F)) / den
        thdd = ((m + M) * (M * g * l * sn - K * th - ct * thd) - M * M * l * l * thd * thd * cs * sn
                + M * l * cs * (k * (x - y) + c * (xd - yd) - F)) / den
    else:
        a = IO * (m + M) - M * M * l * l
        xdd = (M * l * (th * (K - M * g * l) + ct * thd) + IO * (k * (y - x) + c * (yd - xd) + F)) / a
        thdd = ((m + M) * (th * (M * g * l - K) - ct * thd) + M * l * (k * (x - y) + c * (xd - yd) - F)) / a
    out = np.empty(4)
    out[0] = xd
    out[1] = xdd
    out[2] = thd
    out[3] = thdd
    return out


@njit(cache=True)
def _rk4_open_loop(d, dt, prm, nonlinear, s0):
    n = d.shape[0]
    S = np.empty((n, 4))
    s = s0.copy()
    S[0] = s
    for i in range(n - 1):
        y0, v0 = d[i, 0], d[i, 1]
        y1, v1 = d[i + 1, 0], d[i + 1, 1]
        ym, vm = 0.5 * (y0 + y1), 0.5 * (v0 + v1)
        k1 = _deriv(s, y0, v0, 0.0, prm, nonlinear)
        k2 = _deriv(s + 0.5 * dt * k1, ym, vm, 0.0, prm, nonlinear)
        k3 = _deriv(s + 0.5 * dt * k2, ym, vm, 0.0, prm, nonlinear)
        k4 = _deriv(s + dt * k3, y1, v1, 0.0, prm, nonlinear)
        s = s + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        S[i + 1] = s
    return S


def _prm(p: Params):
    return np.array([p.m, p.M, p.l, p.g, p.k, p.c, p.K, p.ct, p.IO], dtype=np.float64)


def open_loop(p: Params, d: np.ndarray, dt: float, nonlinear: bool = False, s0=None):
    """Uncontrolled response to the ground motion d = [y, y_dot] (shape (N, 2))."""
    s0 = np.zeros(4) if s0 is None else np.asarray(s0, dtype=np.float64)
    return _rk4_open_loop(np.ascontiguousarray(d, dtype=np.float64), dt, _prm(p), nonlinear, s0)


# ---------------------------------------------------------------------------
# Closed-loop discrete simulation
# ---------------------------------------------------------------------------
@njit(cache=True)
def _step(Ad, Bd, Ed, x, u, d0, d1, xn):
    """xn = Ad x + Bd u + Ed [d0, d1], written out to avoid temporaries."""
    for r in range(4):
        acc = Bd[r] * u + Ed[r, 0] * d0 + Ed[r, 1] * d1
        for j in range(4):
            acc += Ad[r, j] * x[j]
        xn[r] = acc


@njit(cache=True)
def _sim_lqr(Ad, Bd, Ed, Kg, d, x0, umax):
    n = d.shape[0]
    X = np.empty((n, 4))
    U = np.empty(n)
    x = x0.copy()
    xn = np.empty(4)
    for i in range(n):
        for j in range(4):
            X[i, j] = x[j]
        u = 0.0
        for j in range(4):
            u -= Kg[j] * x[j]
        if umax > 0:
            u = min(max(u, -umax), umax)
        U[i] = u
        _step(Ad, Bd, Ed, x, u, d[i, 0], d[i, 1], xn)
        for j in range(4):
            x[j] = xn[j]
    return X, U


@njit(cache=True)
def _sim_smc(Ad, Bd, Ed, cs, eps, beta, phi, d, x0, umax):
    """Discrete SMC with a smoothed Gao reaching law (thesis eqs. 49-53):
        S[n+1] = eps S[n] - beta tanh(S[n] / phi)
        u[n]   = -(c^T Bd)^-1 ( -eps S[n] + beta tanh(S[n]/phi) + c^T Ad x[n] )
    The thesis uses phi = 1 (plain tanh(S))."""
    n = d.shape[0]
    X = np.empty((n, 4))
    U = np.empty(n)
    Sv = np.empty(n)
    cAd = np.zeros(4)
    for j in range(4):
        for r in range(4):
            cAd[j] += cs[r] * Ad[r, j]
    cBd = 0.0
    for j in range(4):
        cBd += cs[j] * Bd[j]
    x = x0.copy()
    xn = np.empty(4)
    for i in range(n):
        s = 0.0
        cax = 0.0
        for j in range(4):
            X[i, j] = x[j]
            s += cs[j] * x[j]
            cax += cAd[j] * x[j]
        Sv[i] = s
        u = -(-eps * s + beta * np.tanh(s / phi) + cax) / cBd
        if umax > 0:
            u = min(max(u, -umax), umax)
        U[i] = u
        _step(Ad, Bd, Ed, x, u, d[i, 0], d[i, 1], xn)
        for j in range(4):
            x[j] = xn[j]
    return X, U, Sv


def _c(a):
    return np.ascontiguousarray(a, dtype=np.float64)


def lqr_closed_loop(disc, K, d, x0=None, umax=0.0):
    x0 = np.zeros(4) if x0 is None else np.asarray(x0, dtype=np.float64)
    return _sim_lqr(_c(disc.Ad), _c(disc.Bd.ravel()), _c(disc.Ed), _c(np.asarray(K, dtype=np.float64).ravel()),
                    np.ascontiguousarray(d, dtype=np.float64), x0, float(umax))


def smc_closed_loop(disc, c, eps, beta, d, phi=1.0, x0=None, umax=0.0):
    x0 = np.zeros(4) if x0 is None else np.asarray(x0, dtype=np.float64)
    return _sim_smc(_c(disc.Ad), _c(disc.Bd.ravel()), _c(disc.Ed), _c(np.asarray(c, dtype=np.float64).ravel()),
                    float(eps), float(beta), float(phi),
                    np.ascontiguousarray(d, dtype=np.float64), x0, float(umax))


def open_loop_discrete(disc, d, x0=None):
    """Discrete open loop (K = 0), for like-for-like comparisons with the controllers."""
    return lqr_closed_loop(disc, np.zeros(4), d, x0)[0]


# ---------------------------------------------------------------------------
# Output feedback: steady-state Kalman filter + LQR (LQG)
# ---------------------------------------------------------------------------
@njit(cache=True)
def _sim_lqg(Ad, Bd, Ed, C, Kg, L, d, v, x0):
    """Plant measured as y = C x + v. The estimator only knows Ad, Bd and C (the
    ground motion is unmeasured, so it acts as process noise):
        xhat_pred = Ad xhat + Bd u
        xhat      = xhat_pred + L (y - C xhat_pred)
        u         = -K xhat
    """
    n = d.shape[0]
    X = np.empty((n, 4))
    Xh = np.empty((n, 4))
    U = np.empty(n)
    x = x0.copy()
    xh = np.zeros(4)
    xn = np.empty(4)
    for i in range(n):
        # measurement update with y[i]
        y0 = x[0] * C[0, 0] + x[2] * C[0, 2] + v[i, 0]
        y1 = x[0] * C[1, 0] + x[2] * C[1, 2] + v[i, 1]
        r0 = y0 - (C[0, 0] * xh[0] + C[0, 2] * xh[2])
        r1 = y1 - (C[1, 0] * xh[0] + C[1, 2] * xh[2])
        for j in range(4):
            xh[j] += L[j, 0] * r0 + L[j, 1] * r1
        u = 0.0
        for j in range(4):
            u -= Kg[j] * xh[j]
            X[i, j] = x[j]
            Xh[i, j] = xh[j]
        U[i] = u
        _step(Ad, Bd, Ed, x, u, d[i, 0], d[i, 1], xn)
        for j in range(4):
            x[j] = xn[j]
        # time update of the estimate (no knowledge of d)
        for r in range(4):
            acc = Bd[r] * u
            for j in range(4):
                acc += Ad[r, j] * xh[j]
            xn[r] = acc
        for j in range(4):
            xh[j] = xn[j]
    return X, Xh, U


def lqg_closed_loop(disc, K, L, d, v, x0=None):
    """Closed loop with the Kalman gain L (from ``control.kalman_gain``) and
    measurement noise v (shape (N, 2))."""
    x0 = np.zeros(4) if x0 is None else np.asarray(x0, dtype=np.float64)
    return _sim_lqg(_c(disc.Ad), _c(disc.Bd.ravel()), _c(disc.Ed), _c(disc.C),
                    _c(np.asarray(K).ravel()), _c(L), _c(d), _c(v), x0)
