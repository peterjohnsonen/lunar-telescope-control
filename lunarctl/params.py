"""System parameters.

Two parameter sets are provided:

* ``thesis_params()`` reproduces the numbers used in the M.S. thesis
  (Nobre, Rutgers, 2025). Three values are *not* printed in the thesis and were
  recovered from its state-space matrices and transfer functions:

    - regolith damping ratio zeta = 8.3e-5 exactly (the rounded value of Table 1);

    - lunar gravity g = 1.62 m/s^2 (reproduces A[1,2] = 3.73 and the
      s^2 coefficient 207.8 of the characteristic polynomial);
    - telescope damping c_t = 2*zeta*sqrt(K*M)/l = 9165 N m s/rad
      (reproduces A[1,3] = 4.9e-4, A[3,3] = -0.0272 and the poles
      -0.0136 +/- 14.408i).

* ``corrected_params()`` fixes the physical inconsistencies discussed in the
  report: the rocking moment of inertia of a rod about its transverse axis,
  and a telescope damper sized so the rocking mode really has zeta = 0.1.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

G_MOON = 1.62  # m/s^2


@dataclass(frozen=True)
class Params:
    # --- regolith foundation (Table 1) ---
    E: float = 2.4e5          # Young's modulus of regolith at 200 cm [Pa]
    A0: float = 35.0          # foundation cross-sectional area [m^2]
    L0: float = 25.0          # foundation length [m]
    rho: float = 1900.0       # regolith density [kg/m^3]
    Q: float = 6000.0         # seismic quality factor (zeta = 1/(2Q))
    # --- telescope (Table 2) ---
    K: float = 7e7            # rotational spring at the base [N m/rad]
    M: float = 3000.0         # telescope mass [kg]
    IG: float = 37500.0       # moment of inertia about the center of mass [kg m^2]
    l: float = 10.0           # base-to-center-of-mass distance [m]
    ct: float = 9165.15       # rotational damper [N m s/rad]
    g: float = G_MOON         # gravity [m/s^2]

    # ---- derived quantities ----
    @property
    def k(self) -> float:
        """Foundation stiffness k = E A / L0 [N/m]."""
        return self.E * self.A0 / self.L0

    @property
    def m(self) -> float:
        """Foundation mass m = rho A L0 [kg]."""
        return self.rho * self.A0 * self.L0

    @property
    def zeta(self) -> float:
        """Regolith damping ratio zeta = 1/(2Q)."""
        return 1.0 / (2.0 * self.Q)

    @property
    def c(self) -> float:
        """Foundation viscous damping c = 2 zeta sqrt(m k) [N s/m]."""
        return 2.0 * self.zeta * np.sqrt(self.m * self.k)

    @property
    def IO(self) -> float:
        """Moment of inertia about the base, I_O = I_G + M l^2 [kg m^2]."""
        return self.IG + self.M * self.l ** 2

    @property
    def alpha(self) -> float:
        """Determinant of the linear mass matrix, I_O (m + M) - M^2 l^2."""
        return self.IO * (self.m + self.M) - (self.M * self.l) ** 2

    @property
    def wn_foundation(self) -> float:
        """sqrt(k/m) [rad/s] (Table 1 reports 0.4495)."""
        return np.sqrt(self.k / self.m)

    @property
    def wn_rocking_uncoupled(self) -> float:
        """Uncoupled rocking frequency sqrt((K - M g l)/I_O) [rad/s]."""
        return np.sqrt((self.K - self.M * self.g * self.l) / self.IO)

    def summary(self) -> dict:
        return {
            "k [N/m]": self.k, "m [kg]": self.m, "zeta": self.zeta, "c [N s/m]": self.c,
            "wn_foundation [rad/s]": self.wn_foundation, "IO [kg m^2]": self.IO,
            "ct [N m s/rad]": self.ct, "wn_rocking [rad/s]": self.wn_rocking_uncoupled,
            "zeta_rocking (ct / 2 sqrt((K-Mgl) IO))":
                self.ct / (2 * np.sqrt((self.K - self.M * self.g * self.l) * self.IO)),
        }


def thesis_params() -> Params:
    """Parameters exactly as used in the thesis (see module docstring)."""
    # The thesis uses the rounded zeta = 8.3e-5 of Table 1 (not 1/(2*6000) = 8.33e-5);
    # this reproduces its Gd(s) coefficients and pole -3.725e-5 to all printed digits.
    p = Params(Q=1.0 / (2 * 8.3e-5))
    zeta_t = 0.1
    ct = 2 * zeta_t * np.sqrt(p.K * p.M) / p.l     # reproduces the thesis matrices
    return replace(p, ct=float(ct))


def corrected_params(zeta_t: float = 0.1) -> Params:
    """Physically consistent variant.

    * I_G of a slender rod of length 2l about its transverse axis: M (2l)^2 / 12.
    * c_t chosen so the uncoupled rocking mode has damping ratio ``zeta_t``.
    """
    p = Params()
    IG = p.M * (2 * p.l) ** 2 / 12.0
    p = replace(p, IG=IG)
    ct = 2 * zeta_t * np.sqrt((p.K - p.M * p.g * p.l) * p.IO)
    return replace(p, ct=float(ct))
