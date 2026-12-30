# Optimal Control of a Lunar Telescope Under Moonquakes

<!-- After pushing to GitHub, replace USER/REPO so the badge works. -->
![tests](https://github.com/USER/REPO/actions/workflows/tests.yml/badge.svg)

Open-source Python reimplementation, review, and extension of my M.S. thesis, *Optimal Control of Lunar Structures to Seismic Disturbances* (Rutgers University, 2025; advisor Prof. Haym Benaroya). The original work was done in MATLAB. This version reproduces every deterministic result in the thesis exactly and its controller results closely. It also documents errata and methodological issues found during the reimplementation, and adds improvements that fix them.

![Closed-loop response](docs/figures/cl_lqr_ga.png)

## The problem

A telescope on the lunar surface sits on a regolith foundation. Moonquakes ring for a long time because the Moon's interior absorbs very little seismic energy. The model:

- **Structure.** A two-degree-of-freedom system: a regolith foundation mass on a spring and damper, carrying an inverted-pendulum telescope on a rotational spring and damper. The nonlinear equations come from Lagrangian mechanics.
- **Excitation.** A Kanai–Tajimi ground acceleration with a build-up, strong-motion and slowly decaying envelope, synthesized by the spectral representation method and high-pass filtered to remove integration drift.
- **Control.** A linear actuator force on the foundation, using either discrete sliding-mode control (Gao reaching law) or discrete LQR, with gains tuned by simulated annealing and a genetic algorithm, both written from scratch.

## Results at a glance

| | Thesis (MATLAB) | This repo (Python) |
|---|---|---|
| Transfer functions, poles, Lyapunov matrix, controllability | as printed | identical to the printed digits ([tests](tests/test_model.py)) |
| Telescope-rotation MSE, four controllers | Tables 3–4 | within ~1% of the thesis, same ranking |
| Peak actuator force | 115–117 kN | 119–122 kN, and shown to equal *k*·max\|*y*\| |

The review found:

- **Errata.** The printed *B* matrix is the response to a torque rather than the base force. The listed rocking frequency and damping are inconsistent with the model's own matrices. The printed Lyapunov matrix solves *AX + XAᵀ + Q = 0* (MATLAB's `lyap` convention), not the equation in the text. There are a few other typos and cross-reference errors.
- **The SMC "optimum" is a ridge, not a point.** For the small sliding variables here, tanh(S) ≈ S, so only the reaching-law pole λ = ε − β matters. The cost drives it to −1, the stability edge. The thesis's SA design (λ = −1.0001) chatters at 50 Hz with ~4.5 MN force once it starts off the surface.
- **The sliding surface S = ẋ + θ̇ has no position terms.** That is the real cause of the steady-state error, not the tanh smoothing.
- **The LQR "optimum" is the edge of the search box.** The cost has no control-effort term, and only Q/R matters, so the optimizers run to the bounds. With T₀ = 10⁵, simulated annealing accepts about 90% of uphill moves, so it behaves as a random walk.

On 30 unseen ground-motion records (corrected plant):

| Design | Cost *J* | *J* above force floor | RMS telescope rotation |
|---|---|---|---|
| Open loop | – | – | 1.2×10⁻⁵ rad |
| LQR, thesis GA weights | 69.7 | 17.2 | 2.7×10⁻⁷ rad |
| SMC, thesis surface and SA gains | 124.3 | 71.8 | 2.9×10⁻⁸ rad |
| **LQR, optimized weights** | **52.6** | **0.06** | **4.1×10⁻⁹ rad (0.84 mas)** |
| SMC, LQR surface and optimized gains | 61.7 | 9.2 | 5.3×10⁻⁸ rad |

The force floor (*J* ≈ 52.5) is the cost of an actuator that exactly cancels the soil-spring force *k·y*. The optimized LQR comes within 0.1% of it, a ~3000× reduction in RMS rotation versus open loop. With only *x* and θ measured, sensor noise becomes the limiting factor (see the LQG section of the report).

![Monte Carlo cost](docs/figures/mc_J.png)

The improvements: corrected parameters, a unit-consistent cost with an effort term, an LQR-designed sliding surface, constrained reaching gains, a scaled annealing temperature, multi-seed tuning evaluated on 30 unseen ground-motion records, and Kalman-filter output feedback. Full details are in the [report](docs/report/report.pdf).

## Repository layout

```
lunarctl/
  params.py          thesis parameters (with recovered values) and corrected parameters
  model.py           equations of motion, state space, ZOH discretization, linear analysis
  ground_motion.py   envelope, Kanai-Tajimi PSD, spectral synthesis, high-pass filtering
  simulate.py        numba-compiled open-loop, LQR, SMC and LQG simulators (~2-5 ms per run)
  control.py         discrete LQR, LQR-designed sliding surface, Kalman filter
  optimize.py        simulated annealing and genetic algorithm (from scratch)
  metrics.py         thesis metrics and costs
  plotting.py        every figure in the notebooks and report
notebooks/           01 model & ground motion, 02 linear analysis, 03 reproduction, 04 improvements
scripts/             run_optimizations.py, make_figures.py, make_report_numbers.py, build_notebooks.py
tests/               pytest suite (pins the thesis numbers)
results/             saved optimization results (JSON)
docs/report/         LaTeX report (compile with pdflatex) and figures
```

## Getting started

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                             # ~5 s
jupyter lab                        # open notebooks/
```

To regenerate everything from scratch:

```bash
python scripts/run_optimizations.py      # ~15 min; writes results/*.json
python scripts/make_figures.py           # writes docs/figures and results/tables.json
python scripts/make_report_numbers.py    # writes docs/report/numbers.tex
python scripts/build_notebooks.py        # rewrites notebooks/ (then run them in Jupyter)
cd docs/report && pdflatex report && pdflatex report
```

The notebooks load the saved results by default; set `RECOMPUTE = True` at the top of a notebook to rerun its optimizations.

## Notes on the reimplementation

- **Values not printed in the thesis** were recovered from its matrices: lunar gravity g = 1.62 m/s², the rounded damping ratio ζ = 8.3×10⁻⁵, and the telescope damper c_t = 9165 N·m·s/rad (see `params.py`).
- **The number of frequency components** in the ground-motion synthesis is not stated in the thesis. Because the Kanai–Tajimi peak is only about 0.01 rad/s wide, the synthesized amplitude depends strongly on it. This repo uses N = 1000.
- **Random records differ** from the thesis's, so foundation results match in order of magnitude rather than digit for digit.
- **This is a 2026 reimplementation.** The original MATLAB code was lost with my university computer access; everything here was rewritten from the thesis text and equations.

## License

MIT, see [LICENSE](LICENSE).
