from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

Params: TypeAlias = NDArray[np.float64]


class HopfOscillator:
    """Vectorised Hopf oscillators in polar form, one per leg, with a heading state.

    State of oscillator i is the row [r_i, theta_i, phi_i]; the uncoupled dynamics are:

    dr_i/dt     = (mu_i - r_i^2) * r_i
    dtheta_i/dt = omega_i
    dphi_i/dt   = psi_i

    r converges to the stable limit cycle radius sqrt(mu_i), theta rotates with angular
    frequency omega_i [rad/s] and phi (walking direction [rad]) changes at rate psi_i [rad/s].
    mu, omega and psi may be changed at any time; the state stays continuous.

    mu, omega, psi - per-oscillator parameters; scalars and (N,) vectors are broadcast to the
                     parameter shape (N,), or (B, N) when batch_size is given
    num_oscillators - number of oscillators N (one per leg)
    batch_size - optional number B of independent copies (e.g. parallel simulated robots)
    """

    def __init__(
        self,
        mu: ArrayLike,
        omega: ArrayLike,
        psi: ArrayLike = 0.0,
        num_oscillators: int = 6,
        batch_size: int | None = None,
    ):
        if num_oscillators < 1:
            raise ValueError(f"num_oscillators must be positive, got {num_oscillators}")
        if batch_size is not None and batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self._n = num_oscillators
        self._batch_size = batch_size
        self.mu = mu
        self.omega = omega
        self.psi = psi

    @property
    def num_oscillators(self) -> int:
        return self._n

    @property
    def batch_size(self) -> int | None:
        return self._batch_size

    @property
    def batch_shape(self) -> tuple[int, ...]:
        return () if self._batch_size is None else (self._batch_size,)

    @property
    def params_shape(self) -> tuple[int, ...]:
        return (*self.batch_shape, self._n)

    def _as_params(self, name: str, value: ArrayLike) -> Params:
        arr = np.asarray(value, dtype=np.float64)
        try:
            arr = np.broadcast_to(arr, self.params_shape)
        except ValueError:
            raise ValueError(
                f"{name} must be broadcastable to {self.params_shape}, got {arr.shape}"
            ) from None
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must be finite, got {arr}")
        return arr.copy()

    @property
    def mu(self) -> Params:
        return self._mu.copy()

    @mu.setter
    def mu(self, value: ArrayLike) -> None:
        mu = self._as_params("mu", value)
        if np.any(mu < 0.0):
            raise ValueError(f"mu must be non-negative, got {mu}")
        self._mu = mu

    @property
    def omega(self) -> Params:
        return self._omega.copy()

    @omega.setter
    def omega(self, value: ArrayLike) -> None:
        self._omega = self._as_params("omega", value)

    @property
    def psi(self) -> Params:
        return self._psi.copy()

    @psi.setter
    def psi(self, value: ArrayLike) -> None:
        self._psi = self._as_params("psi", value)

    def derivatives(self, state: NDArray[np.float64]) -> NDArray[np.float64]:
        """Uncoupled right-hand side [dr, dtheta, dphi] for a state of shape (*params_shape, 3)."""
        r = state[..., 0]
        drdt = (self._mu - r**2) * r
        dthetadt = np.broadcast_to(self._omega, r.shape)
        dphidt = np.broadcast_to(self._psi, r.shape)
        return np.stack((drdt, dthetadt, dphidt), axis=-1)
