import numpy as np
from numpy.typing import ArrayLike, NDArray

from elkapod_cpg.config import CPGParameterBounds
from elkapod_cpg.integrators import State
from elkapod_cpg.kinematics import KinematicsSynthesizer
from elkapod_cpg.network import CPGNetwork
from elkapod_cpg.oscillators import HopfOscillator


def gait_to_theta(gait_phase: ArrayLike) -> NDArray[np.float64]:
    """Phase bias matrix B_ij = 2*pi*(phi_i - phi_j) from per-leg phases in cycles [0, 1)."""
    phase = np.asarray(gait_phase, dtype=np.float64)
    if phase.ndim != 1:
        raise ValueError(f"gait_phase must be a 1D vector, got shape {phase.shape}")
    return 2 * np.pi * (phase[:, None] - phase[None, :])


class BaseCPGController:
    """CPG network + foot trajectory synthesis shared by the manual and RL controllers.

    mu, omega, psi - initial Hopf parameters (scalar or one value per leg)
    k - coupling strength
    gait_phase - desired phase of each leg in cycles [0, 1), its length sets the number of legs
    synthesizer - maps oscillator (r, theta, phi) to foot tip (x, y, z)
    heading - initial walking direction phi in the body frame [rad] (scalar or per leg)
    coupling_enabled - whether the oscillators are coupled
    state0 - initial oscillator states (N, 3) of rows [r, theta, phi]; by default on the
             limit cycle at the gait phases with phi = heading
    batch_size - optional number B of independent CPGs advanced together (e.g. parallel
                 simulated robots). All per-leg arrays and outputs then gain a leading
                 batch axis: parameters (B, N), state (B, N, 3), foot positions (B, N, 3).
    """

    def __init__(
        self,
        mu: ArrayLike,
        omega: ArrayLike,
        k: float,
        gait_phase: ArrayLike,
        synthesizer: KinematicsSynthesizer,
        psi: ArrayLike = 0.0,
        heading: ArrayLike = 0.0,
        coupling_enabled: bool = True,
        state0: State | None = None,
        batch_size: int | None = None,
    ):
        self._gait_phase = np.array(gait_phase, dtype=np.float64)
        if self._gait_phase.ndim != 1:
            raise ValueError(f"gait_phase must be a 1D vector, got shape {self._gait_phase.shape}")
        self._synthesizer = synthesizer
        self._oscillator = HopfOscillator(
            mu, omega, psi, num_oscillators=self.num_legs, batch_size=batch_size
        )
        self._initial_params = (self._oscillator.mu, self._oscillator.omega, self._oscillator.psi)

        shape = self._oscillator.params_shape
        self._default_state0 = np.stack(
            (
                np.sqrt(self._oscillator.mu),
                np.broadcast_to(2 * np.pi * self._gait_phase, shape),
                np.broadcast_to(np.asarray(heading, dtype=np.float64), shape),
            ),
            axis=-1,
        )
        self._network = CPGNetwork(
            self._oscillator,
            k,
            gait_to_theta(self._gait_phase),
            self._default_state0 if state0 is None else state0,
            coupling_enabled=coupling_enabled,
        )

    # --- state and parameters -------------------------------------------------------------

    @property
    def num_legs(self) -> int:
        return len(self._gait_phase)

    @property
    def batch_size(self) -> int | None:
        return self._oscillator.batch_size

    @property
    def gait_phase(self) -> NDArray[np.float64]:
        return self._gait_phase.copy()

    @property
    def oscillator_state(self) -> State:
        """Copy of the oscillator state (N, 3) or (B, N, 3) with rows [r, theta, phi]."""
        return self._network.state.copy()

    @property
    def mu(self) -> NDArray[np.float64]:
        return self._oscillator.mu

    @property
    def omega(self) -> NDArray[np.float64]:
        return self._oscillator.omega

    @property
    def psi(self) -> NDArray[np.float64]:
        return self._oscillator.psi

    @property
    def heading(self) -> NDArray[np.float64]:
        """Current walking direction phi of each leg [rad]."""
        return self._network.state[..., 2].copy()

    @property
    def k(self) -> float:
        return self._network.k

    def _set_parameters(
        self,
        mu: ArrayLike | None = None,
        omega: ArrayLike | None = None,
        psi: ArrayLike | None = None,
    ) -> None:
        # Validate all before writing anything, so a bad value leaves the parameters intact.
        probe = HopfOscillator(
            self._oscillator.mu if mu is None else mu,
            self._oscillator.omega if omega is None else omega,
            self._oscillator.psi if psi is None else psi,
            num_oscillators=self.num_legs,
            batch_size=self.batch_size,
        )
        self._oscillator.mu = probe.mu
        self._oscillator.omega = probe.omega
        self._oscillator.psi = probe.psi

    # --- coupling ---------------------------------------------------------------------------

    @property
    def coupling_enabled(self) -> bool:
        return self._network.coupling_enabled

    @coupling_enabled.setter
    def coupling_enabled(self, enabled: bool) -> None:
        self._network.coupling_enabled = bool(enabled)

    def enable_coupling(self) -> None:
        self.coupling_enabled = True

    def disable_coupling(self) -> None:
        self.coupling_enabled = False

    # --- gait and reset ---------------------------------------------------------------------

    def set_gait(self, gait_phase: ArrayLike) -> None:
        """Change the gait online. Only the coupling targets change, the oscillator state is
        continuous, so the legs converge smoothly to the new phase pattern."""
        gait_phase = np.array(gait_phase, dtype=np.float64)
        if gait_phase.shape != (self.num_legs,):
            raise ValueError(
                f"gait_phase must have shape ({self.num_legs},), got {gait_phase.shape}"
            )
        self._gait_phase = gait_phase
        self._network.phase_bias = gait_to_theta(gait_phase)

    def reset(self, state0: State | None = None, env_ids: ArrayLike | None = None) -> None:
        """Restore the initial parameters and the given (or default) oscillator state.

        env_ids - batch indices to reset (batched controllers only); all if None. state0 then
                  holds the new states of these indices only, shape (len(env_ids), N, 3).
        """
        if env_ids is None:
            self._set_parameters(*self._initial_params)
            self._network.state = self._default_state0 if state0 is None else state0
            return
        if self.batch_size is None:
            raise ValueError("env_ids can only be used with a batched controller")
        idx = np.asarray(env_ids, dtype=np.intp)
        params = []
        for current, initial in zip(
            (self.mu, self.omega, self.psi), self._initial_params, strict=True
        ):
            current[idx] = initial[idx]
            params.append(current)
        state = self._network.state.copy()
        state[idx] = self._default_state0[idx] if state0 is None else state0
        self._set_parameters(*params)
        self._network.state = state

    # --- output -----------------------------------------------------------------------------

    def foot_positions(self) -> NDArray[np.float64]:
        """Foot tip positions (N, 3) or (B, N, 3) as [x, y, z] for the current oscillator state."""
        state = self._network.state
        return self._synthesizer.compute_foot_positions(state[..., 0], state[..., 1], state[..., 2])

    def step(self, dt: float) -> NDArray[np.float64]:
        """Advance the CPG by one period dt and return foot positions (N, 3) or (B, N, 3)."""
        self._network.step(dt)
        return self.foot_positions()


class CPGController(BaseCPGController):
    """CPG controller for manual use: set mu, omega, psi of any leg at any time."""

    def set_parameters(
        self,
        mu: ArrayLike | None = None,
        omega: ArrayLike | None = None,
        psi: ArrayLike | None = None,
    ) -> None:
        """Set any subset of the parameters, each a scalar (all legs) or an (N,) array.
        Takes effect on the next `step`; the oscillator state stays continuous."""
        self._set_parameters(mu, omega, psi)

    def set_leg(
        self,
        leg: int,
        mu: float | None = None,
        omega: float | None = None,
        psi: float | None = None,
    ) -> None:
        """Set the parameters of a single leg (index 0..N-1), in every batch element."""
        if not 0 <= leg < self.num_legs:
            raise IndexError(f"leg must be in [0, {self.num_legs}), got {leg}")
        params: list[NDArray[np.float64] | None] = []
        for current, value in ((self.mu, mu), (self.omega, omega), (self.psi, psi)):
            if value is None:
                params.append(None)
            else:
                current[..., leg] = value
                params.append(current)
        self._set_parameters(*params)


class RLCPGController(BaseCPGController):
    """CPG controller driven by a policy (e.g. PPO) with the action vector
    [mu x N, omega x N, psi x N] (18 values for a hexapod).

    bounds - parameter ranges; normalized actions in [-1, 1] are mapped linearly onto them.
    Other arguments as in `BaseCPGController`.
    """

    def __init__(
        self,
        mu: ArrayLike,
        omega: ArrayLike,
        k: float,
        gait_phase: ArrayLike,
        synthesizer: KinematicsSynthesizer,
        psi: ArrayLike = 0.0,
        heading: ArrayLike = 0.0,
        coupling_enabled: bool = True,
        state0: State | None = None,
        batch_size: int | None = None,
        bounds: CPGParameterBounds | None = None,
    ):
        super().__init__(
            mu,
            omega,
            k,
            gait_phase,
            synthesizer,
            psi,
            heading,
            coupling_enabled,
            state0,
            batch_size,
        )
        self.bounds = bounds if bounds is not None else CPGParameterBounds()

    @property
    def action_dim(self) -> int:
        return 3 * self.num_legs

    @property
    def action_low(self) -> NDArray[np.float64]:
        """Lower bounds of the raw (unnormalized) action, shape (3N,)."""
        return self.bounds.low(self.num_legs)

    @property
    def action_high(self) -> NDArray[np.float64]:
        """Upper bounds of the raw (unnormalized) action, shape (3N,)."""
        return self.bounds.high(self.num_legs)

    def action_to_parameters(
        self, action: ArrayLike, normalized: bool = True
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Map an action (3N,) or (B, 3N) to clipped (mu, omega, psi), each (N,) or (B, N).

        For a batched controller a (3N,) action is applied to every batch element."""
        values = np.asarray(action, dtype=np.float64)
        batch = () if self.batch_size is None else (self.batch_size,)
        if values.shape not in ((self.action_dim,), (*batch, self.action_dim)):
            raise ValueError(
                f"action must have shape {(*batch, self.action_dim)}, got {values.shape}"
            )
        low, high = self.action_low, self.action_high
        if normalized:
            values = low + 0.5 * (np.clip(values, -1.0, 1.0) + 1.0) * (high - low)
        params = np.clip(values, low, high).reshape(*values.shape[:-1], 3, self.num_legs)
        return params[..., 0, :], params[..., 1, :], params[..., 2, :]

    def apply_action(self, action: ArrayLike, normalized: bool = True) -> None:
        """Set mu, omega, psi of every leg from a policy action of shape (3N,) or (B, 3N).

        normalized=True: action in [-1, 1] is mapped linearly onto the bounds (clipped).
        normalized=False: action holds raw parameter values, clipped to the bounds."""
        self._set_parameters(*self.action_to_parameters(action, normalized))

    def step(self, dt: float, action: ArrayLike | None = None) -> NDArray[np.float64]:
        """Apply `action` (normalized) if given, advance by dt and return foot positions."""
        if action is not None:
            self.apply_action(action)
        return super().step(dt)

    @property
    def observation_dim(self) -> int:
        return 5 * self.num_legs

    def observation(self) -> NDArray[np.float64]:
        """CPG observation (5N,) or (B, 5N): [r, cos theta, sin theta, cos phi, sin phi],
        each block of length N."""
        state = self._network.state
        r, theta, phi = state[..., 0], state[..., 1], state[..., 2]
        return np.concatenate((r, np.cos(theta), np.sin(theta), np.cos(phi), np.sin(phi)), axis=-1)

    def oscillator_derivatives(self) -> NDArray[np.float64]:
        """Current [dr/dt, dtheta/dt] of each leg (with coupling), shape (N, 2) or (B, N, 2)."""
        return self._network.derivatives(self._network.state)[..., :2]
