"""Non-stationary moonquake ground motion (thesis eqs. 1-4 and 27).

y_ddot(t) = psi(t) * y0_ddot(t), where y0_ddot is a stationary Gaussian process
with the Kanai-Tajimi power spectral density, synthesized by the spectral
representation method with random phases.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import integrate, signal


@dataclass(frozen=True)
class QuakeParams:
    t1: float = 100.0          # end of build-up [s]
    t2: float = 130.0          # end of strong motion [s]
    tau: float = 0.005         # coda decay rate [1/s]
    zeta_g: float = 8.3e-5     # "ground" damping ratio
    omega_g: float = 117.0     # "ground" frequency [rad/s]
    S0: float = 0.01           # white-noise intensity [m^2/s^3]
    f_max: float = 50.0        # bandwidth [Hz]
    n_freq: int = 1000         # number of frequency components (not stated in the thesis)
    include_dc: bool = True    # include the omega = 0 component (a naive grid does)
    noise_std: float = 0.1     # additive white "measurement" noise [m/s^2]
    fc: float = 0.08           # high-pass cutoff [Hz]
    T: float = 1000.0          # duration [s]
    dt: float = 0.01           # sample time [s]


def envelope(t, t1=100.0, t2=130.0, tau=0.005):
    """Deterministic envelope psi(t) (eq. 2)."""
    t = np.asarray(t, dtype=float)
    out = np.zeros_like(t)
    a = (t >= 0) & (t <= t1)
    out[a] = (t[a] / t1) ** 2
    b = (t > t1) & (t <= t2)
    out[b] = 1.0
    c = t > t2
    out[c] = np.exp(-tau * (t[c] - t2))
    return out


def kanai_tajimi(w, zeta_g, omega_g, S0):
    """Kanai-Tajimi acceleration PSD (eq. 3), two-sided, in m^2/s^3."""
    r2 = (np.asarray(w, dtype=float) / omega_g) ** 2
    return S0 * (1 + 4 * zeta_g**2 * r2) / ((1 - r2) ** 2 + 4 * zeta_g**2 * r2)


def clough_penzien(w, zeta_g, omega_g, S0, zeta_f=0.6, omega_f=None):
    """Kanai-Tajimi times the Clough-Penzien high-pass factor, which removes the
    unphysical finite PSD at omega -> 0 (suggested improvement)."""
    omega_f = 0.1 * omega_g if omega_f is None else omega_f
    rf2 = (np.asarray(w, dtype=float) / omega_f) ** 2
    hp = rf2**2 / ((1 - rf2) ** 2 + 4 * zeta_f**2 * rf2)
    return kanai_tajimi(w, zeta_g, omega_g, S0) * hp


def stationary_acceleration(t, q: QuakeParams, rng: np.random.Generator, psd=None):
    """Spectral representation (eq. 4):

        y0_ddot(t) = sqrt(2 dw) * sum_k sqrt(2 S(w_k)) cos(w_k t + phi_k)

    (In the thesis the factor e^{i w_k t} is printed outside the sum; it belongs
    inside, as written here.)
    """
    psd = kanai_tajimi if psd is None else psd
    w_max = 2 * np.pi * q.f_max
    dw = w_max / q.n_freq
    k0 = 0 if q.include_dc else 1
    w = (np.arange(k0, q.n_freq + k0)) * dw
    amp = np.sqrt(2 * dw) * np.sqrt(2 * psd(w, q.zeta_g, q.omega_g, q.S0))
    phi = rng.uniform(0, 2 * np.pi, size=w.size)
    out = np.zeros_like(t)
    chunk = 4096
    for i in range(0, t.size, chunk):
        tt = t[i:i + chunk, None]
        out[i:i + chunk] = np.cos(tt * w[None, :] + phi[None, :]) @ amp
    return out


def highpass(x, fc, dt, zero_phase=False):
    """First-order high-pass H(s) = s / (s + 2 pi fc) (eq. 27), discretized with
    the bilinear transform."""
    wc = 2 * np.pi * fc
    b, a = signal.bilinear([1.0, 0.0], [1.0, wc], fs=1.0 / dt)
    return signal.filtfilt(b, a, x) if zero_phase else signal.lfilter(b, a, x)


@dataclass
class GroundMotion:
    t: np.ndarray
    acc_raw: np.ndarray
    vel_raw: np.ndarray
    disp_raw: np.ndarray
    acc: np.ndarray       # filtered
    vel: np.ndarray
    disp: np.ndarray

    @property
    def d(self) -> np.ndarray:
        """Disturbance vector d[n] = [y, y_dot], shape (N, 2)."""
        return np.column_stack([self.disp, self.vel])


def generate(q: QuakeParams = QuakeParams(), seed: int = 0, psd=None,
             filter_each_stage: bool = True) -> GroundMotion:
    """Synthesize, integrate and high-pass filter one ground-motion record.

    filter_each_stage=True high-passes the acceleration, the velocity and the
    displacement (the standard way to remove integration drift). With False only
    the acceleration is filtered, as literally described in the thesis; that leaves
    a residual drift in displacement.
    """
    rng = np.random.default_rng(seed)
    n = int(round(q.T / q.dt)) + 1
    t = np.arange(n) * q.dt
    acc = envelope(t, q.t1, q.t2, q.tau) * stationary_acceleration(t, q, rng, psd)
    if q.noise_std > 0:
        acc = acc + q.noise_std * rng.standard_normal(n)
    vel = integrate.cumulative_trapezoid(acc, t, initial=0.0)
    disp = integrate.cumulative_trapezoid(vel, t, initial=0.0)

    a_f = highpass(acc, q.fc, q.dt)
    v_f = integrate.cumulative_trapezoid(a_f, t, initial=0.0)
    if filter_each_stage:
        v_f = highpass(v_f, q.fc, q.dt)
    d_f = integrate.cumulative_trapezoid(v_f, t, initial=0.0)
    if filter_each_stage:
        d_f = highpass(d_f, q.fc, q.dt)
    return GroundMotion(t, acc, vel, disp, a_f, v_f, d_f)
