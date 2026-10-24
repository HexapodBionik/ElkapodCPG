"""Coupled oscillator network stepped at a fixed rate (one call per control tick)."""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from elkapod_cpg.integrators import Derivative, State, rk4_step
from elkapod_cpg.oscillators import HopfOscillator


class CPGNetwork:
    """Hopf oscillators network with all-to-all phase coupling for hexapod robot.

    For single, uncoupled Hopf oscillator described as f(z) where z is z=(x,y)
    the coupling is introduced:

    dz_i / dt = f(z_i) + sum_j (k_ij * (R(theta_ij) * z_j - z_i))

    """

    def __init__(
        self,
        oscillator: HopfOscillator,
        k: float,
        theta: NDArray[np.float64],
        state0: State,
        integrator: Callable[[Derivative, State, float], State] = rk4_step,
    ):
        self.oscillator = oscillator
        self.k = k
        self.theta = theta
        self.state = np.array(state0, dtype=np.float64)
        self.integrator = integrator

    def derivatives(self, state: State) -> State:
        """Full right-hand side: oscillator dynamics + coupling, shape (N, 2)."""
        x, y = state[..., 0], state[..., 1]
        n = x.shape[-1]
        off_diag = 1.0 - np.eye(n)
        cos, sin = np.cos(self.theta) * off_diag, np.sin(self.theta) * off_diag
        coupling_x = cos @ x - sin @ y - (n - 1) * x
        coupling_y = sin @ x + cos @ y - (n - 1) * y
        return self.oscillator.derivatives(state) + self.k * np.stack(
            (coupling_x, coupling_y), axis=-1
        )

    def step(self, dt: float) -> State:
        """Advance the state by one control period dt and return it."""
        self.state = self.integrator(self.derivatives, self.state, dt)
        return self.state
