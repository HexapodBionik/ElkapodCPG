import numpy as np
from numpy.typing import NDArray

from elkapod_cpg.integrators import State
from elkapod_cpg.kinematics import KinematicsSynthesizer
from elkapod_cpg.network import CPGNetwork
from elkapod_cpg.oscillators import HopfOscillator


def gait_to_theta(gait_phase: NDArray[np.float64]) -> NDArray[np.float64]:
    """Phase bias matrix theta_ij = 2*pi*(phi_i - phi_j) from per-leg phases in cycles [0, 1)."""
    phase = np.asarray(gait_phase, dtype=np.float64)
    if phase.ndim != 1:
        raise ValueError(f"gait_phase must be a 1D vector, got shape {phase.shape}")
    return 2 * np.pi * (phase[:, None] - phase[None, :])


class CPGController:
    """CPG network + foot trajectory synthesis: one call to `step` per control tick.

    mu, omega, k - Hopf oscillator and coupling parameters
    gait_phase - desired phase of each leg in cycles [0, 1), its length sets the number of legs
    synthesizer - maps oscillator (r, theta) to foot tip (x, y, z)
    heading - walking direction phi in the body frame [rad], 0 = straight ahead
    state0 - initial oscillator states (N, 2); by default on the limit cycle at the gait phases
    """

    def __init__(
        self,
        mu: float,
        omega: float,
        k: float,
        gait_phase: NDArray[np.float64],
        synthesizer: KinematicsSynthesizer,
        heading: float = 0.0,
        state0: State | None = None,
    ):
        self._hopf_oscillator = HopfOscillator(mu, omega)
        self._gait_phase = np.array(gait_phase, dtype=np.float64)
        self._synthesizer = synthesizer
        self.heading = heading

        if state0 is None:
            psi = 2 * np.pi * self._gait_phase
            state0 = np.sqrt(mu) * np.column_stack((np.cos(psi), np.sin(psi)))

        self._cpg_network = CPGNetwork(
            self._hopf_oscillator, k, gait_to_theta(self._gait_phase), state0
        )
        if self._cpg_network.state.shape != (self.num_legs, 2):
            raise ValueError(
                f"state0 must have shape ({self.num_legs}, 2), got {self._cpg_network.state.shape}"
            )

    @property
    def num_legs(self) -> int:
        return len(self._gait_phase)

    @property
    def gait_phase(self) -> NDArray[np.float64]:
        return self._gait_phase.copy()

    @property
    def oscillator_state(self) -> State:
        return self._cpg_network.state.copy()

    def set_gait(self, gait_phase: NDArray[np.float64]) -> None:
        """Change the gait online. Only the coupling targets change, the oscillator state is
        continuous, so the legs converge smoothly to the new phase pattern."""
        gait_phase = np.array(gait_phase, dtype=np.float64)
        if gait_phase.shape != (self.num_legs,):
            raise ValueError(
                f"gait_phase must have shape ({self.num_legs},), got {gait_phase.shape}"
            )
        self._gait_phase = gait_phase
        self._cpg_network.theta = gait_to_theta(gait_phase)

    def foot_positions(self) -> NDArray[np.float64]:
        """Foot tip positions (N, 3) as rows of [x, y, z] for the current oscillator state."""
        state = self._cpg_network.state
        r = np.hypot(state[:, 0], state[:, 1])
        theta = np.arctan2(state[:, 1], state[:, 0])
        return np.array(
            [
                self._synthesizer.computeFootPosition(r_i, theta_i, self.heading)
                for r_i, theta_i in zip(r, theta, strict=True)
            ]
        )

    def step(self, dt: float) -> NDArray[np.float64]:
        """Advance the CPG by one control period dt and return foot positions (N, 3)."""
        self._cpg_network.step(dt)
        return self.foot_positions()
