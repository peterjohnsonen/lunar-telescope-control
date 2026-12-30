"""Figures shared by the notebooks and the report.

One fixed color per role, so a controller keeps its color in every figure.
"""

from __future__ import annotations

import matplotlib
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")
INK, MUTED, GRID = "#2b2b2a", "#8a897f", "#e6e5e0"


def style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "normal",
        "axes.titlelocation": "left", "axes.labelcolor": INK, "axes.edgecolor": MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
        "lines.linewidth": 1.4, "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, AQUA, YELLOW, MAGENTA]),
    })


style()


def _finish(fig, path=None):
    fig.tight_layout()
    if path:
        path = str(path)
        fig.savefig(path)
        if path.endswith(".pdf"):          # PNG copy for the README and notebooks
            fig.savefig(path[:-4] + ".png", dpi=150)
        plt.close(fig)
    return fig


# ---------------------------------------------------------------------------
def ground_motion(g, path=None):
    fig, ax = plt.subplots(4, 1, figsize=(7.2, 7.6), sharex=True)
    ax[0].plot(g.t, g.acc_raw, color=BLUE, lw=0.5)
    ax[0].set_ylabel("m/s$^2$")
    ax[0].set_title("Ground acceleration (Kanai–Tajimi, 0–50 Hz)")
    ax[1].plot(g.t, g.vel_raw, color=ORANGE, label="velocity [m/s]")
    ax[1].plot(g.t, g.disp_raw / 1e3, color=BLUE, label="displacement [km]")
    ax[1].set_title("Unfiltered integration drifts")
    ax[1].legend(loc="lower left")
    ax[2].plot(g.t, g.vel, color=ORANGE, lw=0.6)
    ax[2].set_ylabel("m/s")
    ax[2].set_title("Filtered ground velocity (high-pass 0.08 Hz)")
    ax[3].plot(g.t, g.disp, color=BLUE, lw=0.6)
    ax[3].set_ylabel("m")
    ax[3].set_title("Filtered ground displacement")
    ax[3].set_xlabel("time [s]")
    return _finish(fig, path)


def psd_and_envelope(q, path=None):
    from .ground_motion import clough_penzien, envelope, kanai_tajimi
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 2.9))
    t = np.linspace(0, q.T, 2000)
    ax[0].plot(t, envelope(t, q.t1, q.t2, q.tau), color=BLUE)
    ax[0].set_title(r"Envelope $\psi(t)$")
    ax[0].set_xlabel("time [s]")
    w = np.linspace(0.01, 2 * np.pi * q.f_max, 200_000)
    ax[1].semilogy(w, kanai_tajimi(w, q.zeta_g, q.omega_g, q.S0), color=BLUE, label="Kanai–Tajimi")
    ax[1].semilogy(w, clough_penzien(w, q.zeta_g, q.omega_g, q.S0), color=ORANGE, label="with Clough–Penzien filter")
    ax[1].set_title(r"Acceleration PSD [m$^2$/s$^3$]")
    ax[1].set_xlabel(r"$\omega$ [rad/s]")
    ax[1].set_ylim(1e-6, 1e8)
    ax[1].legend(loc="upper left", fontsize=8)
    return _finish(fig, path)


def amplitude_vs_grid(ns, peaks, path=None):
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    ax.plot(ns, peaks, "o", color=BLUE, ms=6, mec="white", mew=1.5)
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks([200, 500, 1000, 2000, 5000])
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("number of frequency components N")
    ax.set_ylabel("peak |acceleration| [m/s$^2$]")
    ax.set_title("Synthesized amplitude depends on the frequency grid")
    return _finish(fig, path)


def open_loop(t, S_lin, S_nl, path=None):
    fig, ax = plt.subplots(3, 1, figsize=(7.2, 5.8), sharex=True)
    ax[0].plot(t, S_nl[:, 2], color=BLUE, lw=0.6, label="nonlinear")
    ax[0].set_ylabel(r"$\theta$ [rad]")
    ax[0].set_title("Telescope rotation")
    ax[1].plot(t, S_nl[:, 0], color=BLUE, lw=0.6)
    ax[1].set_ylabel("x [m]")
    ax[1].set_title("Foundation displacement")
    ax[2].plot(t, np.abs(S_lin[:, 2] - S_nl[:, 2]), color=ORANGE, lw=0.6)
    ax[2].set_yscale("log")
    ax[2].set_ylabel("rad")
    ax[2].set_title(r"|$\theta_{linear} - \theta_{nonlinear}$|")
    ax[2].set_xlabel("time [s]")
    return _finish(fig, path)


def bode(resp, w, path=None):
    fig, ax = plt.subplots(2, 2, figsize=(7.6, 5.0), sharex=True)
    pairs = [("F", "x", BLUE), ("F", "theta", ORANGE), ("y", "x", BLUE), ("y", "theta", ORANGE)]
    for i, (src, dst, col) in enumerate(pairs):
        mag, ph = resp[(src, dst)]
        a = ax[0, i // 2]
        a.semilogx(w, mag, color=col, label=rf"{src} $\to$ {'θ' if dst == 'theta' else dst}")
        b = ax[1, i // 2]
        b.semilogx(w, ph, color=col)
    ax[0, 0].set_title("Control force input")
    ax[0, 1].set_title("Ground displacement input")
    for a in ax[0]:
        a.set_ylabel("magnitude [dB]")
        a.legend(fontsize=8, loc="lower left")
    for b in ax[1]:
        b.set_ylabel("phase [deg]")
        b.set_xlabel(r"$\omega$ [rad/s]")
    return _finish(fig, path)


def closed_loop(t, X, U, title, path=None):
    fig, ax = plt.subplots(3, 1, figsize=(7.2, 5.6), sharex=True)
    ax[0].plot(t, X[:, 0], color=BLUE, lw=0.6)
    ax[0].set_ylabel("x [m]")
    ax[0].set_title(title + ": foundation displacement")
    ax[1].plot(t, X[:, 2], color=ORANGE, lw=0.6)
    ax[1].set_ylabel(r"$\theta$ [rad]")
    ax[1].set_title("Telescope rotation")
    ax[2].plot(t, U / 1e3, color=AQUA, lw=0.6)
    ax[2].set_ylabel("F [kN]")
    ax[2].set_title("Control force")
    ax[2].set_xlabel("time [s]")
    for a in ax[:2]:
        a.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    return _finish(fig, path)


def phase_portrait(X_open, X_ctrl, c, path=None, stride=20):
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.4))
    for a, X, title in ((ax[0], X_open, "Uncontrolled"), (ax[1], X_ctrl, "Sliding mode control")):
        S = np.abs(X[::stride] @ c)
        sc = a.scatter(X[::stride, 0], X[::stride, 1], c=S, s=1.5, cmap="Blues", rasterized=True)
        a.set_title(title)
        a.set_xlabel("x [m]")
        a.ticklabel_format(style="sci", scilimits=(-2, 2))
        fig.colorbar(sc, ax=a, label="|S|")
    ax[0].set_ylabel(r"$\dot{x}$ [m/s]")
    return _finish(fig, path)


def convergence(curves, title, path=None, ylabel="best cost so far"):
    """curves: list of (label, color, i, f, style)."""
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    for label, col, i, f, ls in curves:
        f = np.asarray(f, float)
        ok = f < 1e29  # hide the infeasible-start placeholder values
        ax.plot(np.asarray(i)[ok], f[ok], color=col, ls=ls, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("objective evaluations")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8)
    return _finish(fig, path)


def smc_landscape(betas, epss, F, points, path=None):
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    Fl = np.log10(np.clip(F, 1e-12, 1e30))
    im = ax.pcolormesh(betas, epss, Fl.T, cmap="Blues_r", shading="auto",
                       vmin=np.nanmin(Fl), vmax=np.nanmin(Fl) + 3)
    fig.colorbar(im, ax=ax, label=r"log$_{10}$ f  (thesis cost)")
    bb = np.linspace(betas.min(), betas.max(), 50)
    ax.plot(bb, bb - 1, color=INK, lw=1, ls="--", label=r"$\epsilon - \beta = -1$")
    for label, (b, e), col, mk in points:
        ax.plot(b, e, mk, color=col, ms=8, mec="white", mew=1.5, label=label)
    ax.set_xlim(betas.min(), betas.max())
    ax.set_ylim(epss.min(), epss.max())
    ax.set_xlabel(r"$\beta$")
    ax.set_ylabel(r"$\epsilon$")
    ax.set_title("SMC cost over the gain plane")
    ax.legend(fontsize=8, loc="lower right")
    return _finish(fig, path)


def chattering(t, S, U, path=None, window=(999.0, 1000.0)):
    fig, ax = plt.subplots(2, 1, figsize=(6.4, 3.8), sharex=True)
    w = (t >= window[0]) & (t <= window[1])
    ax[0].plot(t[w], S[w], ".-", color=BLUE, ms=3, lw=0.8)
    ax[0].set_ylabel("S")
    ax[0].set_title(r"Thesis SA gains ($\epsilon-\beta=-1.0001$), started 1 mm/s off the surface")
    ax[1].plot(t[w], U[w] / 1e3, ".-", color=AQUA, ms=3, lw=0.8)
    ax[1].set_ylabel("F [kN]")
    ax[1].set_xlabel("time [s]")
    return _finish(fig, path)


def offset_recovery(t, curves, path=None):
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    for label, col, x in curves:
        ax.plot(t, x * 1e3, color=col, label=label)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("x [mm]")
    ax.set_title("Response to a 1 cm initial foundation offset (no quake)")
    ax.legend(fontsize=8)
    return _finish(fig, path)


def monte_carlo(names, values, ylabel, title, colors=None, path=None, logy=True, floor=None):
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    if floor is not None:
        ax.axhline(floor, color=MUTED, ls=":", lw=1.2)
        ax.text(len(names) - 0.5, floor, "  force floor", va="center", ha="left", fontsize=8, color=MUTED)
        ax.set_xlim(-0.5, len(names) - 0.5 + 0.9)
    rng = np.random.default_rng(0)
    for i, (n, v) in enumerate(zip(names, values)):
        col = colors[i] if colors else BLUE
        v = np.asarray(v)
        ax.plot(i + 0.12 * rng.standard_normal(v.size), v, "o", color=col, ms=4, alpha=0.7, mec="none")
        ax.plot([i - 0.3, i + 0.3], [np.mean(v)] * 2, color=INK, lw=1.6)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=8)
    if logy:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    return _finish(fig, path)


def lambda_sweep(lams, J, path=None):
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    ax.plot(lams, J, color=BLUE)
    ax.set_yscale("log")
    ax.set_xlabel(r"reaching-law pole $\lambda = \epsilon - \beta$")
    ax.set_ylabel("J")
    ax.set_title("Improved SMC: cost versus reaching-law pole")
    ax.axvspan(-1, 0, color=GRID, alpha=0.8, lw=0)
    ax.text(-0.5, np.nanmax(J), "S alternates sign\n(50 Hz command)", ha="center", va="top", fontsize=8, color=MUTED)
    return _finish(fig, path)


def lqg_bars(labels, rms, path=None):
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    ax.bar(range(len(labels)), np.asarray(rms) * 1e6, color=[BLUE] + [ORANGE] * (len(labels) - 1), width=0.6)
    ax.set_yscale("log")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel(r"RMS $\theta$ [$\mu$rad]")
    ax.set_title("Full-state LQR versus Kalman-filter output feedback")
    for i, v in enumerate(rms):
        ax.text(i, v * 1e6, f"{v * 1e6:.3g}", ha="center", va="bottom", fontsize=8, color=INK)
    return _finish(fig, path)
