"""The reimplementation must reproduce the deterministic numbers printed in the thesis."""

import numpy as np
import pytest

from lunarctl import corrected_params, thesis_params
from lunarctl import model


@pytest.fixture(scope="module")
def p():
    return thesis_params()


def test_table1_constants(p):
    assert p.k == pytest.approx(3.36e5)
    assert p.zeta == pytest.approx(8.3e-5)
    assert p.wn_foundation == pytest.approx(0.4495, abs=1e-3)


def test_characteristic_polynomial(p):
    _, den = model.transfer_functions(p)[0]
    np.testing.assert_allclose(den, [1, 0.02727, 207.8, 0.02095, 41.88], rtol=2e-3)


def test_control_transfer_function(p):
    num, _ = model.transfer_functions(p)[0]
    np.testing.assert_allclose(num[0][2:], [6.014e-7, 1.633e-8, 1.246e-4], rtol=2e-3)
    assert num[1][2] == pytest.approx(-5.346e-8, rel=2e-3)


def test_disturbance_transfer_function(p):
    _, Gy, Gyd = model.transfer_functions(p)
    np.testing.assert_allclose(Gy[0][0][2:], [0.2021, 0.005487, 41.88], rtol=2e-3)
    np.testing.assert_allclose(Gyd[0][0][2:], [7.461e-5, 2.026e-6, 0.01546], rtol=2e-3)
    assert Gy[0][1][2] == pytest.approx(-0.01796, rel=2e-3)


def test_poles(p):
    lam = np.sort_complex(model.poles(p))
    expected = np.sort_complex(np.array([-3.725e-5 + 0.449j, -3.725e-5 - 0.449j,
                                         -0.0136 + 14.408j, -0.0136 - 14.408j]))
    np.testing.assert_allclose(lam.imag, expected.imag, rtol=2e-3)
    np.testing.assert_allclose(lam.real, expected.real, rtol=5e-3)


def test_lyapunov_matrix_matches_matlab_lyap(p):
    P = model.lyapunov_P(p, convention="matlab")
    np.testing.assert_allclose(np.diag(P), [39995.76, 8070.02, 18.47, 3834.52], rtol=1e-4)
    assert np.all(np.linalg.eigvalsh(P) > 0)
    assert np.all(np.linalg.eigvalsh(model.lyapunov_P(p)) > 0)   # eq. 46 form also > 0


def test_controllability_and_observability(p):
    Cm, Om = model.controllability(p), model.observability(p)
    assert np.linalg.matrix_rank(Cm) == 4 and np.linalg.matrix_rank(Om) == 4
    np.testing.assert_allclose(Cm[:, 0], [0, 6.01e-7, 0, -5.34e-8], rtol=3e-3, atol=1e-12)
    np.testing.assert_allclose(Om[4], [-0.20, -7.46e-5, 3.73, 0.00049], rtol=2e-2)


def test_linear_and_nonlinear_agree_for_small_angles(p):
    s = np.array([1e-3, 1e-3, 1e-5, 1e-5])
    a_lin = model.accelerations_linear(p, s, 0.0, 0.0, 10.0)
    a_nl = model.accelerations_nonlinear(p, s, 0.0, 0.0, 10.0)
    np.testing.assert_allclose(a_lin, a_nl, rtol=1e-6)


def test_state_space_matches_accelerations(p):
    A, B, E, _ = model.state_space(p)
    s = np.array([0.1, -0.2, 3e-5, -1e-4])
    y, yd, F = 0.05, 0.01, 1e4
    xdd, thdd = model.accelerations_linear(p, s, y, yd, F)
    sdot = A @ s + B.ravel() * F + E @ [y, yd]
    np.testing.assert_allclose([sdot[1], sdot[3]], [xdd, thdd], rtol=1e-10)


def test_discretization_is_consistent(p):
    disc = model.discretize(p, 0.01)
    A, *_ = model.state_space(p)
    from scipy.linalg import expm
    np.testing.assert_allclose(disc.Ad, expm(A * 0.01), rtol=1e-12)


def test_corrected_rocking_damping():
    modes = model.modal_table(corrected_params())
    assert modes[1][1] == pytest.approx(0.1, abs=2e-3)


def test_bode_dc_and_resonance():
    """y -> x has unit DC gain, and the foundation resonance peaks near 1/(2 zeta)."""
    p = thesis_params()
    w = np.array([1e-4, 0.4490])
    resp = model.bode(p, w)
    mag, _ = resp[("y", "x")]
    assert abs(mag[0]) < 0.01
    assert mag[1] > 60.0
