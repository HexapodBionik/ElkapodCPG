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


def test_synthesizer_height_residual_shifts_z_only() -> None:
    s = synth()
    for theta in (0.5 * np.pi, 1.5 * np.pi):  # swing and stance
        base = s.computeFootPosition(1.5, theta, 0.3)
        shifted = s.computeFootPosition(1.5, theta, 0.3, 0.02)
        np.testing.assert_allclose(shifted - base, [0.0, 0.0, 0.02], atol=1e-15)


def test_manual_height_residual() -> None:
    ctrl = make_manual()
    base = ctrl.foot_positions()
    d = np.linspace(-0.03, 0.03, 6)
    ctrl.set_height_residual(d)
    np.testing.assert_allclose(ctrl.foot_positions(), base)  # takes effect on the next step
    ctrl.step(0.0)
    np.testing.assert_allclose(ctrl.height_residual, d)
    np.testing.assert_allclose(ctrl.foot_positions()[:, 2] - base[:, 2], d, atol=1e-15)
    with pytest.raises(ValueError):
        ctrl.set_height_residual(np.zeros(5))
    ctrl.reset()
    np.testing.assert_allclose(ctrl.height_residual, 0.0)
    np.testing.assert_allclose(ctrl.height_residual_target, 0.0)


def test_rl_height_residual_action_space() -> None:
    bounds = CPGParameterBounds(height_residual=(-0.02, 0.04))
    ctrl = make_rl(bounds=bounds, use_height_residual=True)
    assert ctrl.action_dim == 24
    assert ctrl.action_low.shape == ctrl.action_high.shape == (24,)
    np.testing.assert_allclose(ctrl.action_low[18:], -0.02)
    np.testing.assert_allclose(ctrl.action_high[18:], 0.04)

    action = np.zeros(24)
    action[18:] = [-5.0, -1.0, 0.0, 0.5, 1.0, 5.0]
    expected = [-0.02, -0.02, 0.01, 0.025, 0.04, 0.04]
    np.testing.assert_allclose(ctrl.action_to_height_residual(action), expected)
    mu, omega, psi = ctrl.action_to_parameters(action)
    assert mu.shape == omega.shape == psi.shape == (6,)

    z0 = ctrl.foot_positions()[:, 2]
    feet = ctrl.step(0.0, action)  # dt = 0 keeps the oscillators in place
    np.testing.assert_allclose(feet[:, 2] - z0, expected, atol=1e-15)

    with pytest.raises(ValueError):
        ctrl.apply_action(np.zeros(18))
    with pytest.raises(ValueError):
        make_rl().action_to_height_residual(np.zeros(18))
    with pytest.raises(ValueError):
        CPGParameterBounds(height_residual=(0.01, -0.01))


def test_height_residual_filter() -> None:
    tau, dt = 0.05, 0.005
    ctrl = make_rl(use_height_residual=True, height_residual_tau=tau)
    action = np.zeros(24)
    action[18:] = 1.0
    ctrl.step(dt, action)
    np.testing.assert_allclose(ctrl.height_residual, 0.03 * (1 - np.exp(-dt / tau)))
    for _ in range(9):
        ctrl.step(dt)
    np.testing.assert_allclose(ctrl.height_residual, 0.03 * (1 - np.exp(-1.0)))  # t = tau
    for _ in range(400):
        ctrl.step(dt)
    np.testing.assert_allclose(ctrl.height_residual, 0.03, atol=1e-9)
    with pytest.raises(ValueError):
        make_rl(height_residual_tau=-1.0)
