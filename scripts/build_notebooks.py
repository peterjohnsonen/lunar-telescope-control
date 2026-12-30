"""Generate the four notebooks in notebooks/ (outputs are filled by executing them)."""

import pathlib

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"
OUT.mkdir(exist_ok=True)

SETUP = '''import sys, pathlib, json
ROOT = pathlib.Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib.pyplot as plt
from lunarctl import thesis_params, corrected_params
from lunarctl import model, simulate as sm, control as ctl, metrics as mt, plotting as pl
from lunarctl.ground_motion import QuakeParams, generate
np.set_printoptions(precision=4, linewidth=110)
RES = ROOT / "results"'''


def md(s):
    return new_markdown_cell(s.strip("\n"))


def code(s):
    return new_code_cell(s.strip("\n"))


def nb(cells):
    n = new_notebook(cells=cells)
    n.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return n


# ---------------------------------------------------------------- 01
nb1 = nb([
md(r'''
# 01 · Model and moonquake ground motion

Reimplementation of thesis Chapter 3 (equations 1–27): the two-degree-of-freedom regolith–telescope model, the Kanai–Tajimi ground motion, drift removal, and the open-loop response.

The model is a foundation mass $m$ on a regolith spring and damper ($k$, $c$) carrying an inverted-pendulum telescope ($M$, $I_G$, $l$) on a rotational spring and damper ($K$, $c_t$). Lagrange's equations give

$$(m+M)\ddot x + Ml(\ddot\theta\cos\theta - \dot\theta^2\sin\theta) + c\dot x + kx = ky + c\dot y + F$$
$$Ml\ddot x\cos\theta + (I_G + Ml^2)\ddot\theta + K\theta - Mgl\sin\theta + c_t\dot\theta = 0$$
'''),
code(SETUP),
md(r'''
## Parameters

`thesis_params()` reproduces the thesis. Three values are not printed there and were recovered from its matrices: $g = 1.62$ m/s², $\zeta = 8.3\times10^{-5}$ (the rounded Table 1 value), and $c_t = 2\zeta_t\sqrt{KM}/l = 9165$ N·m·s/rad. That damper gives the rocking mode a damping ratio of about $9\times10^{-4}$, not the 0.1 listed in Table 2. `corrected_params()` fixes this and uses the rod's transverse moment of inertia.
'''),
code('''
pt, pc = thesis_params(), corrected_params()
print(f"{'quantity':44s}{'thesis':>14s}{'corrected':>14s}")
for (k, a), b in zip(pt.summary().items(), pc.summary().values()):
    print(f"{k:44s}{a:14.5g}{b:14.5g}")
'''),
md(r'''
## Ground motion

$\ddot y(t) = \psi(t)\,\ddot y_0(t)$ with the envelope $\psi$ (eq. 2) and the Kanai–Tajimi PSD (eq. 3), synthesized by the spectral representation (eq. 4) with random phases. With $\zeta_g = 8.3\times10^{-5}$, the PSD is a spike only $\zeta_g\omega_g \approx 0.01$ rad/s wide at 117 rad/s, so the result depends on the frequency grid (see below). Also note the PSD stays at $S_0$ as $\omega\to 0$: that low-frequency floor is what makes the integrated motion drift. The Clough–Penzien filter (orange) is the standard fix.
'''),
code('''
q = QuakeParams()
pl.psd_and_envelope(q); plt.show()
g = generate(q, seed=1)
pl.ground_motion(g); plt.show()
print(f"peak acceleration {np.abs(g.acc_raw).max():.1f} m/s^2; unfiltered displacement at 1000 s {g.disp_raw[-1]:.0f} m; "
      f"filtered peak displacement {np.abs(g.disp).max():.3f} m")
'''),
md(r'''
### How much does the frequency grid matter?

The thesis does not state how many frequency components it used. Because the spectral peak is so narrow, the synthesized amplitude depends on how close a grid point falls to $\omega_g$:
'''),
code('''
from dataclasses import replace
ns = [200, 300, 400, 500, 600, 800, 1000, 2000, 5000]
peaks = [np.abs(generate(replace(q, n_freq=n, T=300.0), seed=1).acc_raw).max() for n in ns]
pl.amplitude_vs_grid(ns, peaks); plt.show()
'''),
md(r'''
> ✍️ This sensitivity is worth one sentence in any write-up. The project uses $N = 1000$ ($\Delta\omega = 0.314$ rad/s), which gives about twice the peak acceleration of thesis Fig. 3, but the same telescope response (below). A grid this coarse also makes the "random" record periodic, with period $2\pi/\Delta\omega = 20$ s.

## Open-loop response, linear versus nonlinear
'''),
code('''
S_lin = sm.open_loop(pt, g.d, q.dt)
S_nl = sm.open_loop(pt, g.d, q.dt, nonlinear=True)
pl.open_loop(g.t, S_lin, S_nl); plt.show()
print(f"peak theta {np.abs(S_nl[:,2]).max():.2e} rad, peak x {np.abs(S_nl[:,0]).max():.3f} m, "
      f"max |linear - nonlinear| {np.abs(S_lin[:,2]-S_nl[:,2]).max():.1e} rad")
'''),
md(r'''
The telescope rotates by about $6\times10^{-5}$ rad, as in thesis Figs. 6–7, and the linear and nonlinear models agree to about $10^{-12}$ rad, which justifies designing on the linear model.
'''),
])

# ---------------------------------------------------------------- 02
nb2 = nb([
md(r'''
# 02 · Linear analysis

Thesis sections 3.1–3.1.3: state-space realization, transfer functions, stability, controllability and observability. Every number here is deterministic, so the reimplementation should match the thesis to the printed digits. The test suite checks this (`tests/test_model.py`).
'''),
code(SETUP + "\np = thesis_params()"),
code('''
A, B, E, C = model.state_space(p)
print("A =\\n", A); print("B =", B.ravel()); print("E =\\n", E)
'''),
md(r'''
**Erratum (eq. 33).** The thesis prints $B = [0,\ -Ml/\alpha,\ 0,\ (m+M)/\alpha]^T$, which is the response to a *torque* at the pivot. Its numerical results (the $G(s)$ numerators and the controllability matrix) use the correct base-force input $B = [0,\ I_O/\alpha,\ 0,\ -Ml/\alpha]^T$, shown above, so only the printed equation is wrong.
'''),
code('''
(num, den), Gy, Gyd = model.transfer_functions(p)
print("denominator      ", den)
print("F -> x numerator ", num[0][2:], "  thesis: [6.014e-7 1.633e-8 1.246e-4]")
print("F -> theta       ", num[1][2], "       thesis: -5.346e-8")
print("y -> x numerator ", Gy[0][0][2:], "  thesis: [0.2021 0.005487 41.88]")
print("poles", model.poles(p))
for i, (wn, z) in enumerate(model.modal_table(p), 1):
    print(f"mode {i}: wn = {wn:.4f} rad/s, zeta = {z:.2e}")
'''),
md(r'''
The second mode is the coupled rocking mode at 14.4 rad/s. Its natural frequency is $\sqrt{(K - Mgl)/I_O}$ (the uncoupled estimate is 14.40 rad/s), not the $\sqrt{K/M} = 152.75$ rad/s listed in Table 2, which mixes a rotational stiffness with a mass. Its damping ratio is $9.4\times10^{-4}$, not the 0.1 of Table 2.
'''),
code('''
w = np.logspace(-2, 2, 4000)
pl.bode(model.bode(p, w), w); plt.show()
'''),
md(r'''
## Stability

The thesis states the Lyapunov equation as $A^TP + PA + Q = 0$ (eq. 46), but the matrix it prints is the solution of $AX + XA^T + Q = 0$, which is what MATLAB's `lyap(A, Q)` computes (the call for eq. 46 is `lyap(A', Q)`). Both are positive definite exactly when $A$ is Hurwitz, so the stability conclusion is unaffected:
'''),
code('''
for conv in ("matlab", "eq46"):
    P = model.lyapunov_P(p, convention=conv)
    print(conv, "\\n", P.round(4), "\\n eigenvalues:", np.linalg.eigvalsh(P).round(3))
'''),
code('''
Cm, Om = model.controllability(p), model.observability(p)
print("controllability rank", np.linalg.matrix_rank(Cm), " observability rank", np.linalg.matrix_rank(Om))
print("condition number of the controllability matrix: %.1e" % np.linalg.cond(Cm))
'''),
md(r'''
> ✍️ Rank tests on matrices with entries spanning $10^{-11}$ to $10^{-5}$ are numerically fragile. The condition number above, or the singular values of the controllability Gramian, is a more convincing measure of how controllable each mode is.
'''),
])

# ---------------------------------------------------------------- 03
nb3 = nb([
md(r'''
# 03 · Control: reproducing the thesis results

Discrete sliding-mode control (Gao reaching law smoothed with tanh) and discrete LQR, tuned by simulated annealing and a genetic algorithm. Both optimizers are written from scratch in `lunarctl/optimize.py`, following thesis section 3.1.6.

First, the thesis's own optimized gains, run on the reimplemented model and compared with thesis Tables 3 and 4:
'''),
code(SETUP + '''
q = QuakeParams(); p = thesis_params(); disc = model.discretize(p, q.dt)
g = generate(q, seed=1); t = g.t'''),
code('''
thesis = {"SMC-SA": (6.73e-8, 1.43e-13, 114.96), "SMC-GA": (1.49e-6, 2.94e-12, 114.73),
          "LQR-SA": (8.27e-8, 6.84e-13, 116.94), "LQR-GA": (1.53e-8, 2.59e-13, 116.71)}
gains = {"SMC-SA": (1.9789, 0.9788), "SMC-GA": (0.4205, 0.9962),
         "LQR-SA": (1e10, 1e10, 1.29e-6), "LQR-GA": (8.07e14, 6.97e14, 0.018)}
sims = {}
print(f"{'':8s}{'MSE x':>22s}{'MSE theta':>24s}{'max F [kN]':>20s}")
print(f"{'':8s}{'ours':>11s}{'thesis':>11s}{'ours':>12s}{'thesis':>12s}{'ours':>10s}{'thesis':>10s}")
for name, gg in gains.items():
    if name.startswith("SMC"):
        X, U, _ = sm.smc_closed_loop(disc, ctl.THESIS_SURFACE, gg[1], gg[0], g.d)
    else:
        X, U = sm.lqr_closed_loop(disc, ctl.lqr_from_diag(disc, *gg), g.d)
    sims[name] = (X, U); r = mt.report(X, U); th = thesis[name]
    print(f"{name:8s}{r['mse_x']:11.2e}{th[0]:11.2e}{r['mse_th']:12.2e}{th[1]:12.2e}{r['umax_kN']:10.1f}{th[2]:10.1f}")
'''),
md(r'''
The telescope-rotation MSE matches within about 1%, and the ranking of the four designs is the same. The foundation numbers differ more because they depend on the particular random record.

Notice that every design needs about the same peak force. That is physics, not tuning: to isolate the telescope, the controller has to hold the foundation still, so it must cancel the regolith spring force $k\,y$:
'''),
code('''
print(f"k * max|y| = {p.k*np.abs(g.disp).max()/1e3:.1f} kN")
pl.closed_loop(t, *sims["LQR-GA"], "LQR, thesis GA weights"); plt.show()
X0 = sm.open_loop_discrete(disc, g.d)
pl.phase_portrait(X0, sims["SMC-SA"][0], ctl.THESIS_SURFACE); plt.show()
'''),
md(r'''
## Re-running the optimizations

The heavy runs are in `scripts/run_optimizations.py` (about 15 minutes). This notebook loads their results. Set `RECOMPUTE = True` to rerun a reduced version here.
'''),
code('''
RECOMPUTE = False
if RECOMPUTE or not (RES / "part_a_reproduction.json").exists():
    import subprocess; subprocess.run([sys.executable, str(ROOT / "scripts/run_optimizations.py"), "--quick"], check=True)
a = json.loads((RES / "part_a_reproduction.json").read_text())
for name in ("SMC", "LQR"):
    for alg in ("SA", "GA"):
        r = a[name][alg]
        extra = f", uphill moves accepted {r['accept_rate']:.0%}" if alg == "SA" else ""
        print(f"{name} {alg}: {dict(zip(a[name]['labels'], np.round(r['x'], 4)))}  f = {r['f']:.3g}  ({r['runtime']:.0f} s{extra})")
'''),
md(r'''
Three things stand out.

1. **The SMC gains have no unique optimum.** Every solution lies on the line $\beta - \epsilon \approx 1$, including the thesis's SA result. For the tiny sliding variables here, $\tanh(S)\approx S$, so the reaching law is linear, $S[n+1] = (\epsilon - \beta)S[n]$. Only the pole $\lambda = \epsilon - \beta$ matters, and the cost pushes it to $-1$, the edge of stability.
2. **The LQR "optimum" is the edge of the search box.** Without a control-effort term in the cost, larger $Q/R$ is always better, so both optimizers run to the bounds. And because the LQR gain depends only on the ratio $Q/R$, optimizing $Q$ and $R$ together has a redundant direction.
3. **With $T_0 = 10^5$, simulated annealing is a random walk.** The cost values are about $10^{-4}$, so the Metropolis test accepts nearly every uphill move. The temperature has to be scaled to the size of the cost changes.
'''),
code('''
from matplotlib import image
for f in ("smc_landscape", "convergence_a"):
    pth = ROOT / "docs" / "figures" / f"{f}.png"
    if pth.exists():
        plt.figure(figsize=(7, 5)); plt.imshow(image.imread(pth)); plt.axis("off"); plt.show()
'''),
md(r'''
## The latent chattering in the SA design

Starting just off the sliding surface shows what $\lambda = -1.0001$ means. $S$ flips sign every sample, and the force chatters at the 50 Hz Nyquist frequency with mega-newton amplitude, which is exactly what the tanh smoothing was meant to prevent:
'''),
code('''
z = np.zeros((len(t), 2))
X, U, S = sm.smc_closed_loop(disc, ctl.THESIS_SURFACE, 0.9788, 1.9789, z, x0=[0, 1e-3, 0, 0])
pl.chattering(t, S, U); plt.show()
print(f"|S| at the end: {abs(S[-1]):.4f}   (predicted fixed point of beta*tanh(S) = (1+eps) S: 0.0123)")
'''),
md(r'''
## The steady-state error

The thesis attributes the foundation steady-state error to the tanh smoothing. The cause is the sliding surface itself: $S = \dot x + \dot\theta$ contains no position terms, so once $S = 0$, any constant offset in $x$ simply stays:
'''),
code('''
X, *_ = sm.smc_closed_loop(disc, ctl.THESIS_SURFACE, 0.9962, 0.4205, z[:6001], x0=[0.01, 0, 0, 0])
print(f"1 cm initial offset -> x after 60 s: {X[-1,0]*1e3:.3f} mm")
'''),
])

# ---------------------------------------------------------------- 04
nb4 = nb([
md(r'''
# 04 · Improvements

Changes relative to the thesis, each addressing one finding from notebooks 02–03:

| Finding | Change |
|---|---|
| Rocking damping is 0.0009, not 0.1; $I_G$ uses the wrong axis | `corrected_params()` |
| Cost mixes m, m/s, rad, rad/s (θ is ignored) and has no effort term | $J = \sum[(x/x_{ref})^2 + (\theta/\theta_{ref})^2 + (F/F_{ref})^2]\Delta t$ with 1 mm, 1 arcsec, 100 kN |
| SMC surface has no position terms | Surface $c = B_d^TP$ from an LQR Riccati solution |
| Reaching-law pole drifts to −1 | Constrain $0 \le \epsilon - \beta \le 0.9$ |
| SA temperature far above the cost scale | $T_0$ set from the typical uphill move |
| Tuned on one record, one optimizer run | 3 design records, 3 seeds per optimizer, evaluated on 30 unseen records |
| Full-state feedback, but only $x$ and $\theta$ are measured | Steady-state Kalman filter (LQG) |
'''),
code(SETUP + '''
q = QuakeParams(); pc = corrected_params(); disc = model.discretize(pc, q.dt)
b = json.loads((RES / "part_b_improved.json").read_text())
refs = (b["refs"]["x_ref"], b["refs"]["th_ref"], b["refs"]["u_ref"])'''),
md(r'''
## Sliding surface from LQR, and the reaching-law pole

$c = B_d^TP$ normalizes to a vector that weights $\theta$ most heavily and includes the positions. On the surface the motion is the LQR-optimal one, and a constant offset is removed:
'''),
code('''
c = np.array(b["surface_lqr"]); print("surface c =", c.round(5))
d1 = generate(q, seed=1).d
lams = np.linspace(-0.95, 0.95, 39); Js = []
for lam in lams:
    eps = 0.5 + max(lam, 0) / 2; beta = eps - lam
    X, U, S = sm.smc_closed_loop(disc, c, eps, beta, d1)
    Js.append(mt.normalized_cost(X, U, q.dt, *refs, rho=1.0) if np.isfinite(X).all() else np.nan)
pl.lambda_sweep(lams, np.array(Js)); plt.show()
'''),
md(r'''
The cost keeps improving toward negative $\lambda$, which is why the unconstrained optimizers in notebook 03 drifted there. But a negative pole makes the command alternate sign every sample, so the design is restricted to $0 \le \lambda \le 0.9$.

## Optimization with the unit-consistent cost
'''),
code('''
for name in ("LQR", "SMC"):
    for alg in ("SA", "GA"):
        fs = [r["f"] for r in b["runs"][name][alg]]
        acc = [r["accept_rate"] for r in b["runs"][name][alg] if r["accept_rate"] is not None]
        extra = f", SA acceptance {np.mean(acc):.0%}" if acc else ""
        print(f"{name} {alg}: J over 3 seeds = {np.mean(fs):.3f} +/- {np.std(fs):.3f}{extra}")
print("SMC optimum: eps = %.3f, beta = %.3f, lambda = %.3f" % (b["smc_opt"]["eps"], b["smc_opt"]["beta"], b["smc_opt"]["eps"] - b["smc_opt"]["beta"]))
'''),
md(r'''
With the temperature scaled sensibly, all runs of SA and GA agree to four significant figures, so the SA-versus-GA differences in the thesis came from single runs and mismatched settings rather than from the algorithms.

Two things stand out:

* **The SMC optimum is degenerate.** Every run ends at $\lambda = \epsilon - \beta = 0$ but with a different $\epsilon = \beta$, all at the same cost. With $\varphi = 1$ and $|S| \sim 10^{-4}$, $\tanh(S) \approx S$, so the controller is really the linear feedback $u = -(c^TB_d)^{-1}c^T(A_d - \lambda I)s$ and only $\lambda$ matters. (SA's 0% uphill acceptance comes from the same cause: the cost is flat along $\epsilon = \beta$ and infeasible on one side.)
* **The LQR position weight sits on its upper bound ($10^6$)**, but $J$ is flat beyond it: raising it to $10^{10}$ only moves $J$ from 52.126 to 52.113.

**A lower bound on $J$.** Isolation means the actuator must cancel the soil-spring force, $F \approx -ky$. A controller doing exactly that pays only the force term, $J_{floor} = \sum (k y / F_{ref})^2 \Delta t \approx 52.5$ on the test records. The optimized LQR's state terms are about $10^{-4}$ of its $J$, so the useful comparison is $J - J_{floor}$:
'''),
code('''
from lunarctl.ground_motion import QuakeParams, generate
from lunarctl import corrected_params
q, pc = QuakeParams(), corrected_params()
d = generate(q, seed=b["test_seeds"][0])
floor = np.sum((pc.k * d.disp / b["refs"]["u_ref"]) ** 2) * q.dt
J_lqr = b["evaluation"]["LQR, optimized weights"][0]["J"]
print(f"record {b['test_seeds'][0]}: J_floor = {floor:.3f}, optimized LQR J = {J_lqr:.3f}  (excess {J_lqr - floor:.3f})")
'''),
md(r'''
## Generalization: 30 unseen ground-motion records
'''),
code('''
names = list(b["evaluation"].keys())
print(f"{'design':38s}{'J':>16s}{'RMS theta [rad]':>20s}{'peak F [kN]':>14s}")
for k in names:
    rows = b["evaluation"][k]
    Jv = np.array([r["J"] for r in rows]); th = np.sqrt([r["mse_th"] for r in rows])
    print(f"{k:38s}{Jv.mean():9.1f} ± {Jv.std():5.1f}{th.mean():13.2e} ± {th.std():.0e}{np.mean([r['umax_kN'] for r in rows]):10.1f}")
from matplotlib import image
for f in ("mc_rms_theta", "mc_J"):
    pth = ROOT / "docs" / "figures" / f"{f}.png"
    if pth.exists():
        plt.figure(figsize=(8, 4)); plt.imshow(image.imread(pth)); plt.axis("off"); plt.show()
'''),
md(r'''
## Output feedback (LQG)

The thesis measures only $x$ and $\theta$ but feeds back all four states. A steady-state Kalman filter estimates the velocities. The ground motion is unmeasured, so the filter treats it as process noise:
'''),
code('''
lab = ["full state"] + list(b["lqg"].keys())
best = b["evaluation"]["LQR, optimized weights"][:10]
rms = [np.mean([np.sqrt(r["mse_th"]) for r in best])] + [np.mean([np.sqrt(r["mse_th"]) for r in b["lqg"][k]["rows"]]) for k in b["lqg"]]
for k in b["lqg"]:
    print(f"{k}: sensor noise x {b['lqg'][k]['sigma_x']:.0e} m, theta {b['lqg'][k]['sigma_th']:.0e} rad")
pl.lqg_bars(lab, rms); plt.show()
'''),
md(r'''
Output feedback, not the control law, is now the bottleneck: the full-state design is within 0.1% of the floor, but even with good sensors the RMS rotation grows several-fold, and the aggressive gain amplifies estimation noise (the peak force rises from about 130 kN to 250–1400 kN). Retuning the LQR weights with the estimator in the loop is the natural fix.

> ✍️ **Next steps:** augment the model with a shaping filter for the ground motion so the estimator can predict it, check robustness to parameter error (the regolith stiffness is the least certain number), and calibrate $S_0$ to recorded moonquake amplitudes, which are far smaller than this model's.
'''),
])

for name, book in (("01_model_and_ground_motion", nb1), ("02_linear_analysis", nb2),
                   ("03_control_reproduction", nb3), ("04_improvements", nb4)):
    nbformat.write(book, OUT / f"{name}.ipynb")
    print("wrote", name)
