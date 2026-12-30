import numpy as np
import pytest
from dataclasses import replace

from lunarctl.ground_motion import QuakeParams, envelope, generate, highpass, kanai_tajimi


def test_envelope_shape():
    t = np.array([-1, 0, 50, 100, 115, 130, 330])
    np.testing.assert_allclose(envelope(t), [0, 0, 0.25, 1, 1, 1, np.exp(-1)])


def test_kanai_tajimi_peak_and_dc():
    q = QuakeParams()
    assert kanai_tajimi(0.0, q.zeta_g, q.omega_g, q.S0) == pytest.approx(q.S0)
    w = np.linspace(100, 130, 300001)
    S = kanai_tajimi(w, q.zeta_g, q.omega_g, q.S0)
    assert w[np.argmax(S)] == pytest.approx(q.omega_g, abs=1e-3)


def test_highpass_blocks_dc():
    y = highpass(np.ones(20000), 0.08, 0.01)
    assert abs(y[-1]) < 1e-6


def test_reproducible_and_drift_free():
    q = replace(QuakeParams(), T=200.0)
    a, b = generate(q, seed=3), generate(q, seed=3)
    np.testing.assert_array_equal(a.acc, b.acc)
    assert abs(a.disp_raw[-1]) > 10 * np.abs(a.disp).max()     # raw drifts, filtered does not
