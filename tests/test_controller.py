import numpy as np
import pytest

from elkapod_cpg import CPGController, CPGParameterBounds, KinematicsSynthesizer, RLCPGController

TRIPOD = np.array([0.0, 0.5, 0.5, 0.0, 0.0, 0.5])


def synth() -> KinematicsSynthesizer:
    return KinematicsSynthesizer(d_step=0.1, h=0.14, gc=0.05, gp=0.01)


def make_manual(**kw: object) -> CPGController:
    return CPGController(1.0, 2 * np.pi, 1.0, TRIPOD, synth(), **kw)  # type: ignore[arg-type]


def make_rl(**kw: object) -> RLCPGController:
    return RLCPGController(1.0, 2 * np.pi, 1.0, TRIPOD, synth(), **kw)  # type: ignore[arg-type]


def test_default_state() -> None:
    ctrl = make_manual(heading=0.3)
    s = ctrl.oscillator_state
    assert s.shape == (6, 3)
    np.testing.assert_allclose(s[:, 0], 1.0)
    np.testing.assert_allclose(s[:, 1], 2 * np.pi * TRIPOD)
    np.testing.assert_allclose(ctrl.heading, 0.3)


def test_set_parameters_and_leg() -> None:
    ctrl = make_manual()
    ctrl.set_parameters(omega=np.arange(6.0))
    np.testing.assert_allclose(ctrl.omega, np.arange(6.0))
    np.testing.assert_allclose(ctrl.mu, 1.0)
    ctrl.set_leg(2, mu=3.0, psi=0.1)
    assert ctrl.mu[2] == 3.0 and ctrl.psi[2] == 0.1
    assert ctrl.mu[0] == 1.0 and ctrl.psi[0] == 0.0
    with pytest.raises(ValueError):
        ctrl.set_parameters(mu=-1.0, omega=0.0)
    np.testing.assert_allclose(ctrl.omega, np.arange(6.0))  # unchanged after failed set


def test_heading_integrates_psi() -> None:
    ctrl = make_manual()
    ctrl.set_parameters(psi=0.5)
    for _ in range(100):
        ctrl.step(0.01)
    np.testing.assert_allclose(ctrl.heading, 0.5, atol=1e-9)


def test_coupling_toggle_and_reset() -> None:
    ctrl = make_manual()
    ctrl.disable_coupling()
    assert not ctrl.coupling_enabled
    ctrl.enable_coupling()
    assert ctrl.coupling_enabled and ctrl.k == 1.0
    ctrl.set_parameters(mu=2.0)
    ctrl.step(0.01)
    ctrl.reset()
    np.testing.assert_allclose(ctrl.mu, 1.0)
    np.testing.assert_allclose(ctrl.oscillator_state[:, 1], 2 * np.pi * TRIPOD)


def test_rl_action_space() -> None:
    bounds = CPGParameterBounds(mu=(1.0, 2.0), omega=(0.0, 10.0), psi=(-1.0, 1.0))
    ctrl = make_rl(bounds=bounds)
    assert ctrl.action_dim == 18
    assert ctrl.action_low.shape == ctrl.action_high.shape == (18,)

    ctrl.apply_action(-np.ones(18))
    np.testing.assert_allclose(ctrl.mu, 1.0)
    np.testing.assert_allclose(ctrl.omega, 0.0)
    np.testing.assert_allclose(ctrl.psi, -1.0)

    ctrl.apply_action(5 * np.ones(18))  # clipped to +1 -> high
    np.testing.assert_allclose(ctrl.mu, 2.0)
    np.testing.assert_allclose(ctrl.omega, 10.0)
    np.testing.assert_allclose(ctrl.psi, 1.0)

    raw = np.concatenate((np.full(6, 1.5), np.arange(6.0), np.full(6, 0.2)))
    ctrl.apply_action(raw, normalized=False)
    np.testing.assert_allclose(ctrl.omega, np.arange(6.0))

    with pytest.raises(ValueError):
        ctrl.apply_action(np.zeros(12))


def test_rl_step_and_observation() -> None:
    ctrl = make_rl()
    feet = ctrl.step(0.01, np.zeros(18))
    assert feet.shape == (6, 3)
    assert ctrl.observation().shape == (ctrl.observation_dim,) == (30,)
    assert ctrl.oscillator_derivatives().shape == (6, 2)
