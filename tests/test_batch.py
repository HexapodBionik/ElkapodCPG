import numpy as np
import pytest

from elkapod_cpg import KinematicsSynthesizer, RLCPGController

TRIPOD = np.array([0.0, 0.5, 0.5, 0.0, 0.0, 0.5])
B = 4


def synth() -> KinematicsSynthesizer:
    return KinematicsSynthesizer(d_step=0.1, h=0.14, gc=0.05, gp=0.01)


def make(batch_size: int | None) -> RLCPGController:
    return RLCPGController(1.0, 2 * np.pi, 1.0, TRIPOD, synth(), batch_size=batch_size)


def random_states(rng: np.random.Generator) -> np.ndarray:
    return np.stack(
        (
            rng.uniform(0.5, 1.5, (B, 6)),
            rng.uniform(0, 2 * np.pi, (B, 6)),
            rng.uniform(-1, 1, (B, 6)),
        ),
        axis=-1,
    )


def test_vectorised_synthesizer_matches_scalar() -> None:
    rng = np.random.default_rng(0)
    r, theta, phi = rng.uniform(0.5, 2, 50), rng.uniform(0, 2 * np.pi, 50), rng.uniform(-3, 3, 50)
    expected = np.array(
        [synth().computeFootPosition(*args) for args in zip(r, theta, phi, strict=True)]
    )
    np.testing.assert_allclose(synth().compute_foot_positions(r, theta, phi), expected)


def test_batched_matches_independent_controllers() -> None:
    rng = np.random.default_rng(1)
    states = random_states(rng)
    batched = make(B)
    batched.reset(states)
    singles = [make(None) for _ in range(B)]
    for single, state in zip(singles, states, strict=True):
        single.reset(state)

    for _ in range(50):
        actions = rng.uniform(-1, 1, (B, 18))
        feet = batched.step(0.01, actions)
        for i, single in enumerate(singles):
            np.testing.assert_allclose(feet[i], single.step(0.01, actions[i]), atol=1e-12)

    assert batched.observation().shape == (B, 30)
    for i, single in enumerate(singles):
        np.testing.assert_allclose(batched.observation()[i], single.observation(), atol=1e-12)
        np.testing.assert_allclose(batched.mu[i], single.mu)


def test_shared_action_broadcasts() -> None:
    ctrl = make(B)
    ctrl.apply_action(np.ones(18))
    assert ctrl.mu.shape == (B, 6)
    np.testing.assert_allclose(ctrl.mu, ctrl.bounds.mu[1])
    with pytest.raises(ValueError):
        ctrl.apply_action(np.ones((B + 1, 18)))


def test_partial_reset() -> None:
    ctrl = make(B)
    ctrl.apply_action(np.ones((B, 18)))
    for _ in range(20):
        ctrl.step(0.01)
    before = ctrl.oscillator_state
    ctrl.reset(env_ids=[1, 3])
    after = ctrl.oscillator_state
    np.testing.assert_allclose(after[[0, 2]], before[[0, 2]])
    np.testing.assert_allclose(after[[1, 3], :, 0], 1.0)
    np.testing.assert_allclose(after[[1, 3], :, 1], np.tile(2 * np.pi * TRIPOD, (2, 1)))
    np.testing.assert_allclose(ctrl.mu[[1, 3]], 1.0)
    np.testing.assert_allclose(ctrl.mu[[0, 2]], ctrl.bounds.mu[1])


def test_partial_reset_requires_batch() -> None:
    with pytest.raises(ValueError):
        make(None).reset(env_ids=[0])


def make_residual(batch_size: int | None) -> RLCPGController:
    return RLCPGController(
        1.0,
        2 * np.pi,
        1.0,
        TRIPOD,
        synth(),
        batch_size=batch_size,
        use_height_residual=True,
        height_residual_tau=0.05,
    )


def test_vectorised_synthesizer_matches_scalar_with_residual() -> None:
    rng = np.random.default_rng(2)
    r, theta, phi = rng.uniform(0.5, 2, 50), rng.uniform(0, 2 * np.pi, 50), rng.uniform(-3, 3, 50)
    d = rng.uniform(-0.03, 0.03, 50)
    expected = np.array(
        [synth().computeFootPosition(*args) for args in zip(r, theta, phi, d, strict=True)]
    )
    np.testing.assert_allclose(synth().compute_foot_positions(r, theta, phi, d), expected)


def test_batched_height_residual_matches_independent_controllers() -> None:
    rng = np.random.default_rng(3)
    states = random_states(rng)
    batched = make_residual(B)
    batched.reset(states)
    singles = [make_residual(None) for _ in range(B)]
    for single, state in zip(singles, states, strict=True):
        single.reset(state)

    for _ in range(50):
        actions = rng.uniform(-1, 1, (B, 24))
        feet = batched.step(0.01, actions)
        for i, single in enumerate(singles):
            np.testing.assert_allclose(feet[i], single.step(0.01, actions[i]), atol=1e-12)
    assert batched.height_residual.shape == (B, 6)
    assert np.abs(batched.height_residual).max() > 1e-4
    assert batched.observation().shape == (B, 30)


def test_partial_reset_clears_height_residual() -> None:
    ctrl = make_residual(B)
    ctrl.apply_action(np.ones((B, 24)))
    for _ in range(20):
        ctrl.step(0.01)
    before = ctrl.height_residual
    assert np.all(before > 0.0)
    ctrl.reset(env_ids=[1, 3])
    np.testing.assert_allclose(ctrl.height_residual[[0, 2]], before[[0, 2]])
    np.testing.assert_allclose(ctrl.height_residual[[1, 3]], 0.0)
    np.testing.assert_allclose(ctrl.height_residual_target[[1, 3]], 0.0)
    np.testing.assert_allclose(ctrl.height_residual_target[[0, 2]], 0.03)
