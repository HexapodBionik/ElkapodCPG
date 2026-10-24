import numpy as np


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

    def computeFootPosition(self, r: float, theta: float, phi: float):
        x = -self._d_step * (r - 1) * np.cos(theta) * np.cos(phi)
        y = -self._d_step * (r - 1) * np.cos(theta) * np.sin(phi)

        if np.sin(theta) > 0.0:
            z = - self._h + self._gc * np.sin(theta)
        else:
            z = - self._h + self._gp * np.sin(theta)

        return np.array([x, y, z])
