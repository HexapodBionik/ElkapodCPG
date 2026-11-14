import numpy as np
import pytest

from elkapod_cpg import CPGNetwork, HopfOscillator, gait_to_theta

TRIPOD = np.array([0.0, 0.5, 0.5, 0.0, 0.0, 0.5])


def random_state(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.column_stack((rng.uniform(0.5, 1.5, 6), rng.uniform(0, 2 * np.pi, 6), np.zeros(6)))


def relative_phase(state: np.ndarray) -> np.ndarray:
    return np.mod(state[:, 1] - state[0, 1], 2 * np.pi)


def run(net: CPGNetwork, steps: int, dt: float = 0.01) -> np.ndarray:
    for _ in range(steps):
        net.step(dt)
    return net.state


def test_coupled_network_locks_to_gait() -> None:
    net = CPGNetwork(HopfOscillator(1.0, 2 * np.pi), 1.0, gait_to_theta(TRIPOD), random_state())
    state = run(net, 2000)
    err = np.angle(np.exp(1j * (relative_phase(state) - 2 * np.pi * TRIPOD)))
    np.testing.assert_allclose(err, 0.0, atol=1e-4)


def test_disabled_coupling_keeps_phase_differences() -> None:
    state0 = random_state()
    net = CPGNetwork(
        HopfOscillator(1.0, 2 * np.pi), 1.0, gait_to_theta(TRIPOD), state0, coupling_enabled=False
    )
    state = run(net, 1000)
    err = np.angle(np.exp(1j * (relative_phase(state) - relative_phase(state0))))
    np.testing.assert_allclose(err, 0.0, atol=1e-9)


def test_angles_wrapped() -> None:
    net = CPGNetwork(
        HopfOscillator(1.0, 2 * np.pi, psi=3.0), 1.0, gait_to_theta(TRIPOD), random_state()
    )
    state = run(net, 500)
    assert np.all((state[:, 1] >= 0) & (state[:, 1] < 2 * np.pi))
    assert np.all((state[:, 2] >= -np.pi) & (state[:, 2] < np.pi))


def test_shape_validation() -> None:
    osc = HopfOscillator(1.0, 1.0)
    with pytest.raises(ValueError):
        CPGNetwork(osc, 1.0, gait_to_theta(TRIPOD), np.zeros((6, 2)))
    with pytest.raises(ValueError):
        CPGNetwork(osc, 1.0, np.zeros((4, 4)), random_state())
