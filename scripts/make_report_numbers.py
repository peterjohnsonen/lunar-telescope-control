"""Write docs/report/numbers.tex and the table fragments from results/*.json,
so every number in the report comes straight from the code."""

from __future__ import annotations

import json
import math
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"
REP = ROOT / "docs" / "report"


def sci(v, digits=2):
    if v == 0 or not math.isfinite(v):
        return f"{v}"
    e = int(math.floor(math.log10(abs(v))))
    m = v / 10**e
    if -2 <= e <= 3:
        return f"{v:.{max(digits - 1 - e, 0)}f}" if e >= 0 else f"{v:.{digits - 1 - e}f}"
    return rf"{m:.{digits - 1}f}\times10^{{{e}}}"


def main():
    t = json.loads((RES / "tables.json").read_text())
    b = json.loads((RES / "part_b_improved.json").read_text())

    macros = {
        "peakAcc": f"{t['open_loop']['peak_acc']:.0f}",
        "OLpeakTh": f"${sci(t['open_loop']['peak_th'])}$",
        "OLdiff": f"${sci(t['open_loop']['max_lin_nl_diff_th'], 1)}$",
        "kYmax": f"{t['peak_force']['k_max_y_kN']:.1f}",
        "chatS": f"{t['chattering']['S_end']:.4f}",
        "chatU": f"{t['chattering']['umax_end_kN']:.0f}",
        "aAccSmc": f"{100 * t['part_a']['SMC']['SA']['accept_rate']:.0f}",
        "aAccLqr": f"{100 * t['part_a']['LQR']['SA']['accept_rate']:.0f}",
        "SMCeps": f"{b['smc_opt']['eps']:.3f}",
        "SMCbeta": f"{b['smc_opt']['beta']:.3f}",
        "SMClam": f"{b['smc_opt']['eps'] - b['smc_opt']['beta']:.3f}",
        "MCn": f"{len(b['test_seeds'])}",
        "LQGfull": f"{t['lqg']['rms_th'][0] * 1e6:.3f}",
        "LQGlow": f"{t['lqg']['rms_th'][1] * 1e6:.3f}",
        "LQGmed": f"{t['lqg']['rms_th'][2] * 1e6:.3f}",
        "LQGhigh": f"{t['lqg']['rms_th'][3] * 1e6:.3f}",
        "LQGuFull": f"{t['lqg']['umax_kN'][0]:.0f}",
        "LQGuLow": f"{t['lqg']['umax_kN'][1]:.0f}",
        "LQGuMed": f"{t['lqg']['umax_kN'][2]:.0f}",
        "LQGuHigh": f"{t['lqg']['umax_kN'][3]:.0f}",
        "Jfloor": f"{t['J_floor'][0]:.2f}",
        "JoptLQR": f"{t['part_b_summary']['LQR, optimized weights']['J'][0]:.2f}",
        "JoptSMC": f"{t['part_b_summary']['SMC, LQR surface + optimized gains']['J'][0]:.2f}",
        "RMSopt": f"${sci(math.sqrt(t['part_b_summary']['LQR, optimized weights']['mse_th'][0]))}$",
        "RMSoptMas": f"{math.sqrt(t['part_b_summary']['LQR, optimized weights']['mse_th'][0]) / 4.8481e-9:.2f}",
        "RMSol": f"${sci(math.sqrt(t['open_loop_mc']['mse_th'][0]))}$",
        "RMSreduction": f"{round(math.sqrt(t['open_loop_mc']['mse_th'][0] / t['part_b_summary']['LQR, optimized weights']['mse_th'][0]), -2):.0f}",
        "aSMCf": f"${sci(t['part_a']['SMC']['SA']['f'])}$",
        "aLQRf": f"${sci(t['part_a']['LQR']['SA']['f'])}$",
        "aSMClamSA": f"{t['part_a']['SMC']['SA']['x'][1] - t['part_a']['SMC']['SA']['x'][0]:.4f}",
        "aSMClamGA": f"{t['part_a']['SMC']['GA']['x'][1] - t['part_a']['SMC']['GA']['x'][0]:.4f}",
    }
    (REP / "numbers.tex").write_text("".join(rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in macros.items()))

    # ---- reproduction table ----
    ours, th = t["reproduction"]["ours"], t["reproduction"]["thesis"]
    rows = []
    for name in ("SMC-SA", "SMC-GA", "LQR-SA", "LQR-GA"):
        o, h = ours[name], th[name]
        rows.append(rf"{name} & ${sci(h['mse_x'])}$ & ${sci(o['mse_x'])}$ & ${sci(h['mse_th'])}$ & "
                    rf"${sci(o['mse_th'])}$ & {h['umax_kN']:.1f} & {o['umax_kN']:.1f}\\")
    (REP / "table_repro.tex").write_text(r"""\begin{table}[!htb]
\centering\small
\caption{Thesis gains on the reimplemented model versus thesis Tables~3--4 (one ground-motion record).}
\label{tab:repro}
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{2}{c}{MSE $x$ [m$^2$]} & \multicolumn{2}{c}{MSE $\theta$ [rad$^2$]} & \multicolumn{2}{c}{max $|F|$ [kN]}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Design & thesis & this work & thesis & this work & thesis & this work\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

    # ---- optimizer runs ----
    rows = []
    for name in ("LQR", "SMC"):
        for alg in ("SA", "GA"):
            runs = b["runs"][name][alg]
            fs = np.array([r["f"] for r in runs])
            rt = np.mean([r["runtime"] for r in runs])
            acc = [r["accept_rate"] for r in runs if r.get("accept_rate") is not None]
            acc_s = f"{100 * np.mean(acc):.0f}\\%" if acc else "--"
            rows.append(rf"{name} & {alg} & {fs.mean():.3f} & {fs.std():.1e} & {fs.min():.3f} & {rt:.0f} & {acc_s}\\")
    (REP / "table_runs.tex").write_text(r"""\begin{table}[!htb]
\centering\small
\caption{Improved cost $J$ (mean over three design records): three optimizer seeds each.}
\label{tab:runs}
\begin{tabular}{llccccc}
\toprule
Controller & Optimizer & mean $J$ & std & best & time [s] & SA uphill acceptance\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

    # ---- Monte Carlo table ----
    s = t["part_b_summary"]
    rows = []
    jf = t["J_floor"][0]
    for k, v in s.items():
        rows.append(rf"{k} & {v['J'][0]:.1f} $\pm$ {v['J'][1]:.1f} & {v['J'][0] - jf:.2f} & ${sci(math.sqrt(v['mse_th'][0]))}$ & "
                    rf"${sci(v['peak_th'][0])}$ & ${sci(v['peak_x'][0])}$ & {v['umax_kN'][0]:.1f}\\")
    ol = t["open_loop_mc"]
    rows.insert(0, rf"Open loop & -- & -- & ${sci(math.sqrt(ol['mse_th'][0]))}$ & ${sci(ol['peak_th'][0])}$ & "
                   rf"${sci(ol['peak_x'][0])}$ & 0\\ \midrule")
    (REP / "table_mc.tex").write_text(r"""\begin{table}[!htb]
\centering\small
\caption{Means over 30 unseen ground-motion records on the corrected plant ($J$: mean $\pm$ std; $J - J_{\mathrm{floor}}$: cost above the force floor of Eq.~\eqref{eq:floor}).}
\label{tab:mc}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
Design & $J$ & $J - J_{\mathrm{floor}}$ & RMS $\theta$ [rad] & peak $\theta$ [rad] & peak $x$ [m] & peak $|F|$ [kN]\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")
    print("wrote", ", ".join(p.name for p in REP.glob("*.tex")))


if __name__ == "__main__":
    main()
