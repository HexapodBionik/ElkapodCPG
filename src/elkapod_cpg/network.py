"""Coupled oscillator network stepped at a fixed rate (one call per control tick)."""

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from elkapod_cpg.integrators import Derivative, State, rk4_step
from elkapod_cpg.oscillators import HopfOscillator


class CPGNetwork:
    """Network of polar Hopf oscillators (one per leg) with all-to-all phase coupling.

    State has shape (N, 3), or (B, N, 3) for a batched oscillator, with rows [r_i, theta_i, phi_i].
    Coupling acts on the phase only:

    dtheta_i/dt = omega_i + c * sum_{j != i} k * r_j * sin(theta_j - theta_i + B_ij)

    B_ij is the desired phase difference theta_i - theta_j (see `gait_to_theta`), shared by the
    whole batch, and c = 1 if `coupling_enabled` else 0. Disabling the coupling keeps `k`, so
    re-enabling it restores the previous strength.
    """

    def __init__(
        self,
        oscillator: HopfOscillator,
        k: float,
        phase_bias: ArrayLike,
        state0: ArrayLike,
        coupling_enabled: bool = True,
        integrator: Callable[[Derivative, State, float], State] = rk4_step,
    ):
        self.oscillator = oscillator
        self.k = k
        self.coupling_enabled = coupling_enabled
        self.integrator = integrator
        self.phase_bias = phase_bias
        self.state = state0

    @property
    def num_oscillators(self) -> int:
        return self.oscillator.num_oscillators

    @property
    def state_shape(self) -> tuple[int, ...]:
        return (*self.oscillator.params_shape, 3)

    @property
    def phase_bias(self) -> NDArray[np.float64]:
        return self._phase_bias

    @phase_bias.setter
    def phase_bias(self, value: ArrayLike) -> None:
        bias = np.array(value, dtype=np.float64)
        n = self.num_oscillators
        if bias.shape != (n, n):
            raise ValueError(f"phase_bias must have shape ({n}, {n}), got {bias.shape}")
        self._phase_bias = bias

    @property
    def state(self) -> State:
        return self._state

    @state.setter
    def state(self, value: ArrayLike) -> None:
        state = np.array(value, dtype=np.float64)
        if state.shape != self.state_shape:
            raise ValueError(f"state must have shape {self.state_shape}, got {state.shape}")
        self._state = state

    def coupling(self, state: State) -> NDArray[np.float64]:
        """Phase coupling term of dtheta/dt, shape state.shape[:-1]. Zero if disabled."""
        if not self.coupling_enabled or self.k == 0.0:
            return np.zeros(state.shape[:-1])
        r, theta = state[..., 0], state[..., 1]
        diff = theta[..., None, :] - theta[..., :, None] + self._phase_bias
        weights = r[..., None, :] * (1.0 - np.eye(r.shape[-1]))
        result: NDArray[np.float64] = self.k * (weights * np.sin(diff)).sum(axis=-1)
        return result

    def derivatives(self, state: State) -> State:
        """Full right-hand side: oscillator dynamics + coupling, same shape as state."""
        deriv = self.oscillator.derivatives(state)
        deriv[..., 1] += self.coupling(state)
        return deriv

    def step(self, dt: float) -> State:
        """Advance the state by one control period dt and return it.

        theta is wrapped to [0, 2*pi) and phi to [-pi, pi)."""
        state = self.integrator(self.derivatives, self._state, dt)
        state[..., 1] = np.mod(state[..., 1], 2 * np.pi)
        state[..., 2] = np.mod(state[..., 2] + np.pi, 2 * np.pi) - np.pi
        self._state = state
        return self._state
