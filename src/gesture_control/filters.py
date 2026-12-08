"""Signal filters for landmark smoothing."""
from __future__ import annotations

import math
from typing import Optional

import numpy as np


class OneEuroFilter:
    """One Euro filter: adaptive low pass filter for noisy, interactive signals.

    Low cutoff (heavy smoothing) while the signal is still, rising cutoff (less lag)
    as it moves faster. Works on scalars or numpy arrays (filtered elementwise).
    Reference: Casiez, Roussel, Vogel. CHI 2012.
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.reset()

    def reset(self) -> None:
        self._x: Optional[np.ndarray] = None
        self._dx: Optional[np.ndarray] = None
        self._t: Optional[float] = None

    @staticmethod
    def _alpha(cutoff, dt: float):
        tau = 1.0 / (2.0 * math.pi * np.asarray(cutoff, dtype=float))
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self._t is None or self._x is None or self._dx is None:
            self._x, self._dx, self._t = x.copy(), np.zeros_like(x), t
            return x.copy()
        dt = t - self._t
        if dt <= 0:
            return self._x.copy()
        dx = (x - self._x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x
        self._x, self._dx, self._t = x_hat, dx_hat, t
        return x_hat.copy()


class EMA:
    """Exponential moving average for vectors."""

    def __init__(self, alpha: float):
        self.alpha = float(alpha)
        self.value: Optional[np.ndarray] = None

    def __call__(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        self.value = x.copy() if self.value is None else self.alpha * x + (1 - self.alpha) * self.value
        return self.value.copy()

    def reset(self) -> None:
        self.value = None
