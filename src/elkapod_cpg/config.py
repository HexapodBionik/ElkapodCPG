from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class CPGParameterBounds:
    """Ranges (low, high) of the CPG parameters modulated by a policy.

    mu - squared limit cycle amplitude (r -> sqrt(mu))
    omega - oscillator angular frequency [rad/s]
    psi - heading rate dphi/dt [rad/s]
    height_residual - per-leg foot height offset d [m]; used only by controllers created with
                      use_height_residual=True (fourth action block)
    """

    mu: tuple[float, float] = (1.0, 4.0)
    omega: tuple[float, float] = (0.0, 2 * np.pi * 4.5)
    psi: tuple[float, float] = (-np.pi / 2, np.pi / 2)
    height_residual: tuple[float, float] = (-0.03, 0.03)

    def __post_init__(self) -> None:
        for name in ("mu", "omega", "psi", "height_residual"):
            low, high = getattr(self, name)
            if not low <= high:
                raise ValueError(f"{name} bounds must satisfy low <= high, got ({low}, {high})")
        if self.mu[0] < 0.0:
            raise ValueError(f"mu lower bound must be non-negative, got {self.mu[0]}")

    def _bounds(self, index: int, num_legs: int, height_residual: bool) -> NDArray[np.float64]:
        ranges = [self.mu, self.omega, self.psi]
        if height_residual:
            ranges.append(self.height_residual)
        return np.repeat([r[index] for r in ranges], num_legs).astype(np.float64)

    def low(self, num_legs: int, height_residual: bool = False) -> NDArray[np.float64]:
        """Lower bounds in action order [mu x N, omega x N, psi x N (, d x N)]."""
        return self._bounds(0, num_legs, height_residual)

    def high(self, num_legs: int, height_residual: bool = False) -> NDArray[np.float64]:
        """Upper bounds in action order [mu x N, omega x N, psi x N (, d x N)]."""
        return self._bounds(1, num_legs, height_residual)
