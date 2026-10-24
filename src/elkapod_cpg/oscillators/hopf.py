import numpy as np
from numpy.typing import NDArray

type Value = float | NDArray[np.float64]


class HopfOscillator:
    """
    HopfOscillator differential equations defined as:

    dx/dt = mu * x - omega * y - (x^2 + y^2)*x
    dy/dt = omega * x + mu * y - (x^2 + y^2)*y

    Stable limit cycle of radius sqrt(mu), angular frequency omega [rad/s].
    x and y may be floats or numpy arrays (one element per oscillator).
    """

    def __init__(self, mu: float, omega: float):
        if mu <= 0.0:
            raise ValueError(f"mu must be positive, got {mu}")
        self._mu = mu
        self._omega = omega

    @property
    def mu(self) -> float:
        return self._mu

    @property
    def omega(self) -> float:
        return self._omega

    def function(self, x: Value, y: Value) -> tuple[Value, Value]:
        r2 = x**2 + y**2
        dxdt = self._mu * x - self._omega * y - r2 * x
        dydt = self._omega * x + self._mu * y - r2 * y
        return dxdt, dydt

    def derivatives(self, state: NDArray[np.float64]) -> NDArray[np.float64]:
        """Vector form of `function` for a state array of shape (..., N, 2)."""
        dxdt, dydt = self.function(state[..., 0], state[..., 1])
        return np.stack((dxdt, dydt), axis=-1)
