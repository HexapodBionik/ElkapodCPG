import numpy as np
from numpy.typing import ArrayLike, NDArray


class KinematicsSynthesizer:
    """
    d_step - maximum step length [in meters]
    h - robot height [in meters]
    gc - maximum swing ground clearance [in meters]
    gp - maxmimum step ground penetration [in meters]
    """

    def __init__(self, d_step: float, h: float, gc: float, gp: float):
        self._d_step = d_step
        self._h = h
        self._gc = gc
        self._gp = gp

    def computeFootPosition(self, r: float, theta: float, phi: float) -> NDArray[np.float64]:
        x = -self._d_step * (r - 1) * np.cos(theta) * np.cos(phi)
        y = -self._d_step * (r - 1) * np.cos(theta) * np.sin(phi)

        if np.sin(theta) > 0.0:
            z = -self._h + self._gc * np.sin(theta)
        else:
            z = -self._h + self._gp * np.sin(theta)

        return np.array([x, y, z])

    def compute_foot_positions(
        self, r: ArrayLike, theta: ArrayLike, phi: ArrayLike
    ) -> NDArray[np.float64]:
        """Vectorised `computeFootPosition`: inputs of equal shape S, output of shape (*S, 3)."""
        r, theta, phi = (np.asarray(v, dtype=np.float64) for v in (r, theta, phi))
        step = -self._d_step * (r - 1) * np.cos(theta)
        sin_theta = np.sin(theta)
        z = -self._h + np.where(sin_theta > 0.0, self._gc, self._gp) * sin_theta
        return np.stack((step * np.cos(phi), step * np.sin(phi), z), axis=-1)
