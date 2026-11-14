from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class CPGParameterBounds:
    """Ranges (low, high) of the CPG parameters modulated by a policy.

    mu - squared limit cycle amplitude (r -> sqrt(mu))
    omega - oscillator angular frequency [rad/s]
    psi - heading rate dphi/dt [rad/s]
    """

    mu: tuple[float, float] = (1.0, 4.0)
    omega: tuple[float, float] = (0.0, 2 * np.pi * 4.5)
    psi: tuple[float, float] = (-np.pi / 2, np.pi / 2)

    def __post_init__(self) -> None:
        for name in ("mu", "omega", "psi"):
            low, high = getattr(self, name)
            if not low <= high:
                raise ValueError(f"{name} bounds must satisfy low <= high, got ({low}, {high})")
        if self.mu[0] < 0.0:
            raise ValueError(f"mu lower bound must be non-negative, got {self.mu[0]}")

    def low(self, num_legs: int) -> NDArray[np.float64]:
        """Lower bounds in action order [mu x N, omega x N, psi x N]."""
        return np.repeat([self.mu[0], self.omega[0], self.psi[0]], num_legs).astype(np.float64)

    def high(self, num_legs: int) -> NDArray[np.float64]:
        """Upper bounds in action order [mu x N, omega x N, psi x N]."""
        return np.repeat([self.mu[1], self.omega[1], self.psi[1]], num_legs).astype(np.float64)
