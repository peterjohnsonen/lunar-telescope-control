"""Metaheuristic optimizers written from scratch (thesis section 3.1.6).

Both minimize an objective f(x) over a box [lo, hi]. Every call returns an
``OptResult`` that also stores the convergence history.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class OptResult:
    x: np.ndarray
    f: float
    n_evals: int
    runtime: float
    history: list = field(default_factory=list)     # best-so-far f after each iteration/generation
    accept_rate: float | None = None                # SA only: fraction of uphill moves accepted


def simulated_annealing(f, lo, hi, x0=None, iters=10_000, T0=1e5, alpha=1.0,
                        step=0.1, rng=None, adapt_T=False):
    """Simulated annealing with the Metropolis criterion (eq. 57) and the cooling
    schedule T_n = T0 / (1 + alpha n).

    step:    standard deviation of the Gaussian perturbation, as a fraction of the box.
    adapt_T: if True, T0 is rescaled to the typical size of an uphill move at the
             start (a common fix when f is many orders of magnitude below T0).
    """
    rng = np.random.default_rng() if rng is None else rng
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    span = hi - lo
    x = rng.uniform(lo, hi) if x0 is None else np.asarray(x0, float)
    fx = f(x)
    tries = 0
    while x0 is None and fx >= 1e29 and tries < 200:   # start from a feasible point
        x = rng.uniform(lo, hi)
        fx = f(x)
        tries += 1
    best_x, best_f = x.copy(), fx
    n_up = n_up_acc = 0
    t0 = time.perf_counter()
    if adapt_T:
        probes = []
        for _ in range(50):
            fp = f(np.clip(x + step * span * rng.standard_normal(x.size), lo, hi))
            if np.isfinite(fp) and fp < 1e29 and np.isfinite(fx) and fx < 1e29:
                probes.append(abs(fp - fx))
        T0 = float(np.median(probes)) if probes else 1.0
        T0 = T0 if T0 > 0 else 1.0
    hist = []
    for n in range(iters):
        T = T0 / (1.0 + alpha * n)
        cand = np.clip(x + step * span * rng.standard_normal(x.size), lo, hi)
        fc = f(cand)
        df = fc - fx
        if df <= 0:
            x, fx = cand, fc
        else:
            n_up += 1
            if rng.random() < np.exp(-df / T):
                x, fx = cand, fc
                n_up_acc += 1
        if fx < best_f:
            best_x, best_f = x.copy(), fx
        hist.append(best_f)
    return OptResult(best_x, best_f, iters + 1, time.perf_counter() - t0, hist,
                     n_up_acc / max(n_up, 1))


def genetic_algorithm(f, lo, hi, pop=50, gens=200, sigma=0.1, p_mut=0.2,
                      n_elite=2, upsilon=1e-12, rng=None):
    """Real-coded genetic algorithm (thesis eqs. 58-61):

    * fitness f~ = 1 / (f + upsilon);
    * fitness-proportional (stochastic universal) selection;
    * arithmetic crossover x' = kappa x_A + (1 - kappa) x_B, kappa ~ U(0, 1);
    * Gaussian mutation with standard deviation ``sigma`` (fraction of the box);
    * ``n_elite`` best individuals copied unchanged (as in MATLAB's ga).
    """
    rng = np.random.default_rng() if rng is None else rng
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    span = hi - lo
    P = rng.uniform(lo, hi, size=(pop, lo.size))
    F = np.array([f(x) for x in P])
    for _ in range(20):                                 # replace infeasible initial members
        bad = F >= 1e29
        if not bad.any():
            break
        P[bad] = rng.uniform(lo, hi, size=(int(bad.sum()), lo.size))
        F[bad] = [f(x) for x in P[bad]]
    t0 = time.perf_counter()
    hist = []
    n_evals = pop
    for _ in range(gens):
        order = np.argsort(F)
        elite = P[order[:n_elite]]
        fit = 1.0 / (F + upsilon)
        prob = fit / fit.sum()
        # stochastic universal sampling: one spin, evenly spaced pointers
        cum = np.cumsum(prob)
        pointers = (rng.random() + np.arange(2 * (pop - n_elite))) / (2 * (pop - n_elite))
        parents = P[np.searchsorted(cum, pointers).clip(0, pop - 1)]
        rng.shuffle(parents)
        kappa = rng.random((pop - n_elite, 1))
        kids = kappa * parents[0::2] + (1 - kappa) * parents[1::2]
        mut = rng.random(kids.shape) < p_mut
        kids = kids + mut * sigma * span * rng.standard_normal(kids.shape)
        kids = np.clip(kids, lo, hi)
        Fk = np.array([f(x) for x in kids])
        n_evals += kids.shape[0]
        P = np.vstack([elite, kids])
        F = np.concatenate([F[order[:n_elite]], Fk])
        hist.append(F.min())
    i = int(np.argmin(F))
    return OptResult(P[i].copy(), float(F[i]), n_evals, time.perf_counter() - t0, hist)
