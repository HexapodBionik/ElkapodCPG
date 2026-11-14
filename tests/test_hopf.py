import numpy as np
import pytest

from elkapod_cpg import HopfOscillator
from elkapod_cpg.integrators import rk4_step


def test_scalar_params_broadcast() -> None:
    osc = HopfOscillator(2.0, 3.0, 0.5, num_oscillators=6)
    assert osc.mu.shape == osc.omega.shape == osc.psi.shape == (6,)
    np.testing.assert_allclose(osc.psi, 0.5)


def test_derivatives_per_leg() -> None:
    mu = np.arange(1.0, 7.0)
    omega = np.linspace(1.0, 6.0, 6)
    psi = np.linspace(-0.3, 0.3, 6)
    osc = HopfOscillator(mu, omega, psi)
    state = np.column_stack((np.ones(6), np.zeros(6), np.zeros(6)))
    d = osc.derivatives(state)
    np.testing.assert_allclose(d[:, 0], mu - 1.0)
    np.testing.assert_allclose(d[:, 1], omega)
    np.testing.assert_allclose(d[:, 2], psi)


def test_r_converges_to_sqrt_mu() -> None:
    mu = np.array([1.0, 2.0, 3.0, 4.0, 0.5, 1.5])
    osc = HopfOscillator(mu, 2 * np.pi)
    state = np.column_stack((np.full(6, 0.1), np.zeros(6), np.zeros(6)))
    for _ in range(2000):
        state = rk4_step(osc.derivatives, state, 0.01)
    np.testing.assert_allclose(state[:, 0], np.sqrt(mu), atol=1e-6)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mu": -1.0, "omega": 1.0},
        {"mu": [1.0] * 5, "omega": 1.0},
        {"mu": 1.0, "omega": 1.0},
    ],
)
def test_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        HopfOscillator(**kwargs)  # type: ignore[arg-type]
