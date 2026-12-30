"""Generate every figure and table used in the report (docs/figures, results/tables.json).

Run after scripts/run_optimizations.py:   python scripts/make_figures.py
"""

from __future__ import annotations

import json
import pathlib
import sys
from dataclasses import replace

import matplotlib
matplotlib.use("Agg")
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lunarctl import corrected_params, thesis_params  # noqa: E402
from lunarctl import control as ctl  # noqa: E402
from lunarctl import metrics as mt  # noqa: E402
from lunarctl import model  # noqa: E402
from lunarctl import plotting as pl  # noqa: E402
from lunarctl import simulate as sm  # noqa: E402
from lunarctl.ground_motion import QuakeParams, generate  # noqa: E402

FIG = ROOT / "docs" / "figures"
RES = ROOT / "results"

THESIS_TABLES = {   # thesis Tables 3 and 4
    "SMC-SA": {"mse_x": 6.73e-8, "mse_th": 1.43e-13, "umax_kN": 114.96, "ss_x": 5.73e-4, "ss_th": 2.11e-8},
    "SMC-GA": {"mse_x": 1.49e-6, "mse_th": 2.94e-12, "umax_kN": 114.73, "ss_x": 2.7e-3, "ss_th": 1.18e-7},
    "LQR-SA": {"mse_x": 8.27e-8, "mse_th": 6.84e-13, "umax_kN": 116.94, "ss_x": 3.03e-6, "ss_th": 4.06e-8},
    "LQR-GA": {"mse_x": 1.53e-8, "mse_th": 2.59e-13, "umax_kN": 116.71, "ss_x": 1.31e-6, "ss_th": 9.98e-9},
}
THESIS_GAINS = {
    "SMC-SA": ("smc", (1.9789, 0.9788)),
    "SMC-GA": ("smc", (0.4205, 0.9962)),
    "LQR-SA": ("lqr", (1e10, 1e10, 1.29e-6)),
    "LQR-GA": ("lqr", (8.07e14, 6.97e14, 0.018)),
}


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    tables = {}
    q = QuakeParams()
    p = thesis_params()
    disc = model.discretize(p, q.dt)
    g = generate(q, seed=1)
    t = g.t

    # ---------------- model / ground motion ----------------
    pl.psd_and_envelope(q, FIG / "psd_envelope.pdf")
    pl.ground_motion(g, FIG / "ground_motion.pdf")
    ns = [200, 300, 400, 500, 600, 800, 1000, 2000, 5000]
    peaks = [float(np.abs(generate(replace(q, n_freq=n, T=300.0), seed=1).acc_raw).max()) for n in ns]
    pl.amplitude_vs_grid(ns, peaks, FIG / "amplitude_vs_grid.pdf")
    tables["amplitude_vs_grid"] = dict(zip(map(str, ns), peaks))

    S_lin = sm.open_loop(p, g.d, q.dt)
    S_nl = sm.open_loop(p, g.d, q.dt, nonlinear=True)
    pl.open_loop(t, S_lin, S_nl, FIG / "open_loop.pdf")
    tables["open_loop"] = {"peak_th": float(np.abs(S_nl[:, 2]).max()), "peak_x": float(np.abs(S_nl[:, 0]).max()),
                           "max_lin_nl_diff_th": float(np.abs(S_lin[:, 2] - S_nl[:, 2]).max()),
                           "peak_y": float(np.abs(g.disp).max()), "peak_acc": float(np.abs(g.acc_raw).max())}

    w = np.logspace(-2, 2, 4000)
    pl.bode(model.bode(p, w), w, FIG / "bode.pdf")

    # ---------------- reproduction with the thesis gains ----------------
    repro = {}
    sims = {}
    for name, (kind, gains) in THESIS_GAINS.items():
        if kind == "smc":
            beta, eps = gains
            X, U, S = sm.smc_closed_loop(disc, ctl.THESIS_SURFACE, eps, beta, g.d)
        else:
            K = ctl.lqr_from_diag(disc, *gains)
            X, U = sm.lqr_closed_loop(disc, K, g.d)
        repro[name] = mt.report(X, U)
        sims[name] = (X, U)
    tables["reproduction"] = {"ours": repro, "thesis": THESIS_TABLES}
    pl.closed_loop(t, *sims["SMC-SA"], "SMC, thesis SA gains", FIG / "cl_smc_sa.pdf")
    pl.closed_loop(t, *sims["LQR-GA"], "LQR, thesis GA weights", FIG / "cl_lqr_ga.pdf")
    X0 = sm.open_loop_discrete(disc, g.d)
    pl.phase_portrait(X0, sims["SMC-SA"][0], ctl.THESIS_SURFACE, FIG / "phase_portrait.pdf")

    # peak force explained by k * max|y|
    tables["peak_force"] = {"k_max_y_kN": float(p.k * np.abs(g.disp).max() / 1e3),
                            "umax_kN": {k: v["umax_kN"] for k, v in repro.items()}}

    # ---------------- SMC landscape and chattering ----------------
    betas = np.linspace(0.02, 2.0, 46)
    epss = np.linspace(0.02, 0.998, 40)
    F = np.empty((betas.size, epss.size))
    for i, b in enumerate(betas):
        for j, e in enumerate(epss):
            X, U, S = sm.smc_closed_loop(disc, ctl.THESIS_SURFACE, e, b, g.d)
            F[i, j] = mt.thesis_cost(X, q.dt) if np.isfinite(X).all() else np.nan
    pts = [("thesis SA", (1.9789, 0.9788), pl.ORANGE, "o"), ("thesis GA", (0.4205, 0.9962), pl.AQUA, "s")]
    a = json.loads((RES / "part_a_reproduction.json").read_text()) if (RES / "part_a_reproduction.json").exists() else None
    if a:
        pts.append(("this work, SA", tuple(a["SMC"]["SA"]["x"]), pl.YELLOW, "^"))
        pts.append(("this work, GA", tuple(a["SMC"]["GA"]["x"]), pl.MAGENTA, "v"))
    pl.smc_landscape(betas, epss, F, pts, FIG / "smc_landscape.pdf")

    n = 100_001
    z = np.zeros((n, 2))
    X, U, S = sm.smc_closed_loop(disc, ctl.THESIS_SURFACE, 0.9788, 1.9789, z, x0=[0.0, 1e-3, 0.0, 0.0])
    pl.chattering(t, S, U, FIG / "chattering.pdf")
    tables["chattering"] = {"S_end": float(abs(S[-1])), "umax_end_kN": float(np.abs(U[-500:]).max() / 1e3),
                            "flip_fraction_end": float(np.mean(np.sign(S[-500:][1:]) != np.sign(S[-500:][:-1])))}

    # ---------------- offset recovery: thesis surface vs LQR surface ----------------
    pc = corrected_params()
    disc_c = model.discretize(pc, q.dt)
    refs = (1e-3, 4.85e-6, 1e5)
    c_lqr = ctl.sliding_surface_lqr(disc_c, np.diag([1 / refs[0]**2, 0, 1 / refs[1]**2, 0]), 1 / refs[2]**2)
    tt = t[:6001]
    Xa, _, _ = sm.smc_closed_loop(disc_c, ctl.THESIS_SURFACE, 0.9962, 0.4205, z[:6001], x0=[0.01, 0, 0, 0])
    Xb, _, _ = sm.smc_closed_loop(disc_c, c_lqr, 0.5, 0.3, z[:6001], x0=[0.01, 0, 0, 0])
    pl.offset_recovery(tt, [("thesis surface  S = ẋ + θ̇", pl.ORANGE, Xa[:, 0]),
                            ("LQR-designed surface", pl.BLUE, Xb[:, 0])], FIG / "offset_recovery.pdf")

    # ---------------- improved results ----------------
    b = json.loads((RES / "part_b_improved.json").read_text()) if (RES / "part_b_improved.json").exists() else None
    if a:
        cur = []
        for name, col in (("SMC", pl.ORANGE), ("LQR", pl.BLUE)):
            for alg, ls in (("SA", "-"), ("GA", "--")):
                h = a[name][alg]["history"]
                step = 1 if alg == "SA" else 50
                cur.append((f"{name} {alg}", col, np.asarray(h["i"]) * step + 1, h["f"], ls))
        pl.convergence(cur, "Thesis cost and settings: convergence", FIG / "convergence_a.pdf")
        tables["part_a"] = {k: {alg: {kk: a[k][alg][kk] for kk in ("x", "f", "runtime") }
                                | ({"accept_rate": a[k][alg]["accept_rate"]} if alg == "SA" else {})
                                for alg in ("SA", "GA")} for k in ("SMC", "LQR")}
    if b:
        names = list(b["evaluation"].keys())
        short = ["LQR\nthesis GA", "SMC\nthesis SA", "LQR\nnatural Q", "LQR\noptimized Q", "SMC\nLQR surface"]
        cols = [pl.MUTED, pl.MUTED, pl.BLUE, pl.BLUE, pl.ORANGE]
        rms_th = [[np.sqrt(r["mse_th"]) for r in b["evaluation"][k]] for k in names]
        Jv = [[r["J"] for r in b["evaluation"][k]] for k in names]
        pl.monte_carlo(short, rms_th, r"RMS $\theta$ [rad]", "30 unseen ground-motion records: telescope rotation",
                       cols, FIG / "mc_rms_theta.pdf")
        # Lower bound on J: the force term when the actuator exactly cancels the
        # soil-spring force k*y (state terms are ~1e-4 of J for the best design).
        qq = QuakeParams()
        u_ref = b["refs"]["u_ref"]
        floors = [float(np.sum((pc.k * generate(qq, seed=s).disp / u_ref) ** 2) * qq.dt) for s in b["test_seeds"]]
        tables["J_floor"] = [float(np.mean(floors)), float(np.std(floors))]
        pl.monte_carlo(short, Jv, "J", "30 unseen ground-motion records: unit-consistent cost J",
                       cols, FIG / "mc_J.pdf", floor=float(np.mean(floors)))
        summ = {}
        for k in names:
            rows = b["evaluation"][k]
            summ[k] = {m: [float(np.mean([r[m] for r in rows])), float(np.std([r[m] for r in rows]))]
                       for m in ("J", "mse_th", "mse_x", "umax_kN", "peak_th", "peak_x")}
        tables["part_b_summary"] = summ
        ol = b["open_loop"]
        tables["open_loop_mc"] = {m: [float(np.mean([r[m] for r in ol])), float(np.std([r[m] for r in ol]))]
                                  for m in ("mse_th", "peak_th", "peak_x")}
        # optimizer spread
        tables["part_b_runs"] = {name: {alg: [{"f": r["f"], "x": r["x"], "runtime": r["runtime"],
                                               "accept_rate": r.get("accept_rate")} for r in b["runs"][name][alg]]
                                        for alg in ("SA", "GA")} for name in ("LQR", "SMC")}
        cur = []
        for name, col in (("LQR", pl.BLUE), ("SMC", pl.ORANGE)):
            for alg, ls in (("SA", "-"), ("GA", "--")):
                for r in b["runs"][name][alg]:
                    h = r["history"]
                    step = 1 if alg == "SA" else 30
                    cur.append((f"{name} {alg}" if r is b["runs"][name][alg][0] else None, col,
                                np.asarray(h["i"]) * step + 1, h["f"], ls))
        pl.convergence(cur, "Improved cost: convergence (3 seeds each)", FIG / "convergence_b.pdf", ylabel="best J so far")
        # LQG
        lab = ["full state"] + list(b["lqg"].keys())
        best_rows = b["evaluation"]["LQR, optimized weights"][:10]
        rms = [np.mean([np.sqrt(r["mse_th"]) for r in best_rows])]
        rms += [np.mean([np.sqrt(r["mse_th"]) for r in b["lqg"][k]["rows"]]) for k in b["lqg"]]
        pl.lqg_bars(lab, rms, FIG / "lqg.pdf")
        tables["lqg"] = {"labels": lab, "rms_th": [float(v) for v in rms],
                         "umax_kN": [float(np.mean([r["umax_kN"] for r in best_rows]))]
                         + [float(np.mean([r["umax_kN"] for r in b["lqg"][k]["rows"]])) for k in b["lqg"]]}

        # lambda sweep for the improved SMC (design record 1)
        lams = np.linspace(-0.95, 0.95, 39)
        Js = []
        d1 = generate(q, seed=1).d
        for lam in lams:
            eps = 0.5 + max(lam, 0) / 2
            beta = eps - lam
            X, U, S = sm.smc_closed_loop(disc_c, c_lqr, eps, beta, d1)
            Js.append(mt.normalized_cost(X, U, q.dt, *refs, rho=1.0) if np.isfinite(X).all() else np.nan)
        pl.lambda_sweep(lams, np.asarray(Js), FIG / "lambda_sweep.pdf")
        tables["lambda_sweep"] = {"lam": lams.tolist(), "J": [float(v) for v in Js]}

    # ---------------- linear analysis numbers ----------------
    G, Gy, Gyd = model.transfer_functions(p)
    tables["linear"] = {
        "den": G[1].tolist(), "num_x": G[0][0].tolist(), "num_th": G[0][1].tolist(),
        "poles": [[float(z.real), float(z.imag)] for z in model.poles(p)],
        "modes": model.modal_table(p), "modes_corrected": model.modal_table(pc),
        "P_matlab": model.lyapunov_P(p, convention="matlab").tolist(),
        "P_eq46": model.lyapunov_P(p).tolist(),
        "params_thesis": p.summary(), "params_corrected": pc.summary(),
    }
    (RES / "tables.json").write_text(json.dumps(tables, indent=1, default=float))
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
