"""Run every optimization in the study and save the results to results/*.json.

Part A, reproduction: the thesis cost (eq. 60), thesis parameters and the thesis
optimizer settings (SA: 10,000 iterations, T0 = 1e5; GA: 50 x 200).

Part B, improved: unit-consistent cost with a control-effort term, corrected
parameters, three design records, SA with a scaled temperature, GA, three
optimizer seeds each, then evaluation on 30 unseen ground-motion records.

Usage:  python scripts/run_optimizations.py [--quick]
(--quick cuts the evaluation budgets by 10x for a smoke test.)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lunarctl import corrected_params, thesis_params  # noqa: E402
from lunarctl import control as ctl  # noqa: E402
from lunarctl import metrics as mt  # noqa: E402
from lunarctl import model  # noqa: E402
from lunarctl import simulate as sm  # noqa: E402
from lunarctl.ground_motion import QuakeParams, generate  # noqa: E402
from lunarctl.optimize import genetic_algorithm, simulated_annealing  # noqa: E402

RESULTS = ROOT / "results"
X_REF, TH_REF, U_REF = 1e-3, 4.85e-6, 1e5     # 1 mm, 1 arcsec, 100 kN
BIG = 1e30


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def thin(h, n=200):
    """Keep ~n points of a convergence history (for plotting)."""
    h = np.asarray(h)
    idx = np.unique(np.linspace(0, len(h) - 1, n).astype(int))
    return {"i": idx.tolist(), "f": h[idx].tolist()}


# ---------------------------------------------------------------------------
# Part A
# ---------------------------------------------------------------------------
def part_a(scale):
    q = QuakeParams()
    p = thesis_params()
    disc = model.discretize(p, q.dt)
    d = generate(q, seed=1).d

    def f_smc(z):
        beta, eps = z
        X, U, S = sm.smc_closed_loop(disc, ctl.THESIS_SURFACE, eps, beta, d)
        return mt.thesis_cost(X, q.dt) if np.isfinite(X).all() else BIG

    def f_lqr(z):
        try:
            K = ctl.lqr_from_diag(disc, 10 ** z[0], 10 ** z[1], 10 ** z[2])
        except Exception:
            return BIG
        X, U = sm.lqr_closed_loop(disc, K, d)
        return mt.thesis_cost(X, q.dt) if np.isfinite(X).all() else BIG

    problems = {
        "SMC": (f_smc, [1e-3, 1e-3], [2.0, 0.999], ["beta", "eps"]),
        "LQR": (f_lqr, [0.0, 0.0, -8.0], [16.0, 16.0, 2.0], ["log10 q_x", "log10 q_theta", "log10 r"]),
    }
    out = {}
    for name, (f, lo, hi, labels) in problems.items():
        sa = simulated_annealing(f, lo, hi, iters=int(10_000 * scale), T0=1e5,
                                 rng=np.random.default_rng(0))
        ga = genetic_algorithm(f, lo, hi, pop=50, gens=int(200 * scale),
                               rng=np.random.default_rng(0))
        out[name] = {
            "labels": labels, "lo": lo, "hi": hi,
            "SA": {"x": sa.x, "f": sa.f, "runtime": sa.runtime, "accept_rate": sa.accept_rate,
                   "n_evals": sa.n_evals, "history": thin(sa.history)},
            "GA": {"x": ga.x, "f": ga.f, "runtime": ga.runtime, "n_evals": ga.n_evals,
                   "history": thin(ga.history)},
        }
        print(f"[A] {name}: SA x={sa.x} f={sa.f:.3g} ({sa.runtime:.0f}s, uphill accepted "
              f"{sa.accept_rate:.0%}); GA x={ga.x} f={ga.f:.3g} ({ga.runtime:.0f}s)")
    return out


# ---------------------------------------------------------------------------
# Part B
# ---------------------------------------------------------------------------
def part_b(scale):
    q = QuakeParams()
    p = corrected_params()
    disc = model.discretize(p, q.dt)
    design = [generate(q, seed=s).d for s in (1, 2, 3)]
    Qnat = np.diag([1 / X_REF**2, 0.0, 1 / TH_REF**2, 0.0])
    Rnat = 1 / U_REF**2
    c_lqr = ctl.sliding_surface_lqr(disc, Qnat, Rnat)

    def J(X, U):
        return mt.normalized_cost(X, U, q.dt, X_REF, TH_REF, U_REF, rho=1.0)

    def lqr_K(z):
        qd = np.array([10 ** z[0] / X_REF**2, 10 ** z[1] / X_REF**2,
                       10 ** z[2] / TH_REF**2, 10 ** z[3] / TH_REF**2])
        return ctl.dlqr(disc, np.diag(qd), [[Rnat]])[0]

    def f_lqr(z):
        try:
            K = lqr_K(z)
        except Exception:
            return BIG
        tot = 0.0
        for d in design:
            X, U = sm.lqr_closed_loop(disc, K, d)
            if not np.isfinite(X).all():
                return BIG
            tot += J(X, U)
        return tot / len(design)

    def f_smc(z):
        eps, beta = z
        lam = eps - beta                    # pole of the linearized reaching law
        if not (0.0 <= lam <= 0.9):         # monotonic reaching with a stability margin
            return BIG
        tot = 0.0
        for d in design:
            X, U, S = sm.smc_closed_loop(disc, c_lqr, eps, beta, d)
            if not np.isfinite(X).all():
                return BIG
            tot += J(X, U)
        return tot / len(design)

    problems = {
        "LQR": (f_lqr, [-3, -6, -3, -6], [6, 2, 6, 2],
                ["log10 qx", "log10 qxd", "log10 qth", "log10 qthd"]),
        "SMC": (f_smc, [0.0, 0.0], [0.99, 2.0], ["eps", "beta"]),
    }
    budget = int(3000 * scale)
    runs = {}
    for name, (f, lo, hi, labels) in problems.items():
        runs[name] = {"labels": labels, "lo": lo, "hi": hi, "SA": [], "GA": []}
        for seed in range(3):
            sa = simulated_annealing(f, lo, hi, iters=budget, adapt_T=True, step=0.05,
                                     rng=np.random.default_rng(100 + seed))
            ga = genetic_algorithm(f, lo, hi, pop=30, gens=max(budget // 30, 2),
                                   rng=np.random.default_rng(100 + seed))
            for key, r in (("SA", sa), ("GA", ga)):
                runs[name][key].append({"x": r.x, "f": r.f, "runtime": r.runtime,
                                        "accept_rate": r.accept_rate, "history": thin(r.history)})
            print(f"[B] {name} seed {seed}: SA f={sa.f:.4g} x={np.round(sa.x, 3)} "
                  f"(accepted {sa.accept_rate:.0%}) | GA f={ga.f:.4g} x={np.round(ga.x, 3)}")

    # ---- final designs ----
    def best(name):
        cands = runs[name]["SA"] + runs[name]["GA"]
        return min(cands, key=lambda r: r["f"])["x"]

    K_nat = ctl.dlqr(disc, Qnat, [[Rnat]])[0]
    K_opt = lqr_K(best("LQR"))
    eps_opt, beta_opt = best("SMC")
    designs = {
        "LQR, thesis GA weights": ("lqr", ctl.lqr_from_diag(disc, 8.07e14, 6.97e14, 0.018)),
        "SMC, thesis surface + SA gains": ("smc", (ctl.THESIS_SURFACE, 0.9788, 1.9789)),
        "LQR, natural weights": ("lqr", K_nat),
        "LQR, optimized weights": ("lqr", K_opt),
        "SMC, LQR surface + optimized gains": ("smc", (c_lqr, eps_opt, beta_opt)),
    }

    # ---- evaluation on 30 unseen records ----
    test_seeds = list(range(100, 130))
    evals = {k: [] for k in designs}
    open_loop = []
    for s in test_seeds:
        d = generate(q, seed=s).d
        X0 = sm.open_loop_discrete(disc, d)
        open_loop.append(mt.report(X0, np.zeros(len(X0))))
        for k, (kind, g) in designs.items():
            if kind == "lqr":
                X, U = sm.lqr_closed_loop(disc, g, d)
            else:
                X, U, _ = sm.smc_closed_loop(disc, g[0], g[1], g[2], d)
            r = mt.report(X, U)
            r["J"] = J(X, U) if np.isfinite(X).all() else float("nan")
            evals[k].append(r)

    # ---- output feedback (LQG) for the optimized LQR ----
    W = ctl.disturbance_covariance(disc, design[0])
    lqg = {}
    rng = np.random.default_rng(7)
    for label, sx, sth in (("low noise", 1e-6, 1e-8), ("medium noise", 1e-5, 1e-7),
                           ("high noise", 1e-4, 1e-6)):
        L = ctl.kalman_gain(disc, W, np.diag([sx**2, sth**2]))
        rows = []
        for s in test_seeds[:10]:
            d = generate(q, seed=s).d
            v = rng.standard_normal((len(d), 2)) * [sx, sth]
            X, Xh, U = sm.lqg_closed_loop(disc, K_opt, L, d, v)
            r = mt.report(X, U)
            r["J"] = J(X, U)
            rows.append(r)
        lqg[label] = {"sigma_x": sx, "sigma_th": sth, "rows": rows}

    return {
        "refs": {"x_ref": X_REF, "th_ref": TH_REF, "u_ref": U_REF},
        "runs": runs,
        "surface_lqr": c_lqr,
        "K": {"natural": K_nat, "optimized": K_opt},
        "smc_opt": {"eps": eps_opt, "beta": beta_opt},
        "test_seeds": test_seeds,
        "evaluation": evals,
        "open_loop": open_loop,
        "lqg": lqg,
        "_note": "all five designs are evaluated on the corrected plant",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    scale = 0.1 if args.quick else 1.0
    RESULTS.mkdir(exist_ok=True)
    t0 = time.time()
    a = part_a(scale)
    (RESULTS / "part_a_reproduction.json").write_text(json.dumps(jsonable(a), indent=1))
    b = part_b(scale)
    (RESULTS / "part_b_improved.json").write_text(json.dumps(jsonable(b), indent=1))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
