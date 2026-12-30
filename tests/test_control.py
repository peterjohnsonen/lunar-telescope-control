import numpy as np
import pytest
from dataclasses import replace

from lunarctl import corrected_params, thesis_params
from lunarctl import control as ctl, metrics as mt, model, simulate as sm
from lunarctl.ground_motion import QuakeParams, generate
from lunarctl.optimize import genetic_algorithm, simulated_annealing


@pytest.fixture(scope="module")
def setup():
    q = replace(QuakeParams(), T=300.0)
    p = thesis_params()
    return q, p, model.discretize(p, q.dt), generate(q, seed=1).d


def test_lqr_stabilizes(setup):
    q, p, disc, d = setup
    K = ctl.lqr_from_diag(disc, 8.07e14, 6.97e14, 0.018)
    assert np.all(np.abs(ctl.closed_loop_poles(disc, K)) < 1)
    X0 = sm.open_loop_discrete(disc, d)
    X, U = sm.lqr_closed_loop(disc, K, d)
    assert mt.report(X, U)["mse_th"] < 1e-2 * mt.report(X0, U)["mse_th"]


def test_lqr_gain_depends_only_on_Q_over_R(setup):
    _, _, disc, _ = setup
    K1 = ctl.lqr_from_diag(disc, 1e10, 1e10, 1.0)
    K2 = ctl.lqr_from_diag(disc, 1e12, 1e12, 100.0)
    np.testing.assert_allclose(K1, K2, rtol=1e-6)


def test_thesis_sa_gains_sit_on_reaching_law_stability_edge(setup):
    _, _, disc, _ = setup
    z = np.zeros((60001, 2))
    X, U, S = sm.smc_closed_loop(disc, ctl.THESIS_SURFACE, 0.9788, 1.9789, z, x0=[0, 1e-3, 0, 0])
    tail = S[-200:]
    assert np.all(np.sign(tail[1:]) != np.sign(tail[:-1]))      # period-2 chattering
    assert np.abs(U[-200:]).max() > 1e6


def test_thesis_surface_cannot_remove_position_offset(setup):
    _, _, disc, _ = setup
    z = np.zeros((20001, 2))
    X, *_ = sm.smc_closed_loop(disc, ctl.THESIS_SURFACE, 0.9962, 0.4205, z, x0=[0.01, 0, 0, 0])
    assert X[-1, 0] == pytest.approx(0.01, rel=1e-3)


def test_lqr_designed_surface_removes_offset():
    p = corrected_params()
    disc = model.discretize(p, 0.01)
    c = ctl.sliding_surface_lqr(disc, np.diag([1e6, 0, 1 / 4.85e-6**2, 0]), 1e-10)
    z = np.zeros((20001, 2))
    X, *_ = sm.smc_closed_loop(disc, c, 0.5, 0.3, z, x0=[0.01, 0, 0, 0])
    assert abs(X[-1, 0]) < 1e-8


def test_peak_force_is_set_by_ground_displacement(setup):
    q, p, disc, d = setup
    K = ctl.lqr_from_diag(disc, 8.07e14, 6.97e14, 0.018)
    X, U = sm.lqr_closed_loop(disc, K, d)
    assert np.abs(U).max() == pytest.approx(p.k * np.abs(d[:, 0]).max(), rel=0.05)


def test_kalman_output_feedback_close_to_full_state(setup):
    q, p, disc, d = setup
    K = ctl.lqr_from_diag(disc, 8.07e14, 6.97e14, 0.018)
    L = ctl.kalman_gain(disc, ctl.disturbance_covariance(disc, d), np.diag([1e-12, 1e-16]))
    v = np.random.default_rng(0).standard_normal(d.shape) * [1e-6, 1e-8]
    X, Xh, U = sm.lqg_closed_loop(disc, K, L, d, v)
    Xf, _ = sm.lqr_closed_loop(disc, K, d)
    assert np.sqrt(np.mean(X[:, 2]**2)) < 1.5 * np.sqrt(np.mean(Xf[:, 2]**2))


@pytest.mark.parametrize("opt", ["sa", "ga"])
def test_optimizers_find_quadratic_minimum(opt):
    f = lambda z: float(np.sum((z - np.array([0.3, -0.7]))**2))
    rng = np.random.default_rng(0)
    if opt == "sa":
        r = simulated_annealing(f, [-1, -1], [1, 1], iters=4000, adapt_T=True, step=0.05, rng=rng)
    else:
        r = genetic_algorithm(f, [-1, -1], [1, 1], pop=30, gens=80, rng=rng)
    np.testing.assert_allclose(r.x, [0.3, -0.7], atol=0.05)
