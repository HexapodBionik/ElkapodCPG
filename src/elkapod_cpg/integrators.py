from collections.abc import Callable
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

State: TypeAlias = NDArray[np.float64]
Derivative: TypeAlias = Callable[[State], State]


def euler_step(f: Derivative, state: State, dt: float) -> State:
    return state + dt * f(state)


def rk4_step(f: Derivative, state: State, dt: float) -> State:
    k1 = f(state)
    k2 = f(state + 0.5 * dt * k1)
    k3 = f(state + 0.5 * dt * k2)
    k4 = f(state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
