"""Extra 2-D bodies for viscous validation: flat plate and compression ramp.

Same interface as DiamondAirfoil: upper(x), lower(x), breakpoints,
wall_polyline(), validate(). Lengths are non-dimensional by the body length.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FlatPlate:
    """Zero-thickness plate from x=0 to x=1 (both sides are no-slip walls)."""

    @property
    def breakpoints(self):
        return [0.0, 1.0]

    @property
    def thickness(self):
        return 0.0

    def validate(self):
        pass

    def upper(self, x):
        return np.zeros_like(np.asarray(x, dtype=float))

    def lower(self, x):
        return np.zeros_like(np.asarray(x, dtype=float))

    def wall_polyline(self):
        return [(np.array([0.0, 1.0]), np.array([0.0, 0.0]))]

    def outline(self):
        return np.array([0.0, 1.0]), np.array([0.0, 0.0])


@dataclass(frozen=True)
class CompressionRamp:
    """Flat plate from x=0 to the corner at x_corner, then a ramp at angle_deg up to x=1.

    The underside is a flat no-slip plate (y=0) so the same two-block grid works.
    """
    x_corner: float = 0.7
    angle_deg: float = 24.0

    @property
    def height(self):
        return (1 - self.x_corner) * math.tan(math.radians(self.angle_deg))

    @property
    def breakpoints(self):
        return [0.0, self.x_corner, 1.0]

    @property
    def thickness(self):
        return self.height

    def validate(self):
        pass

    def upper(self, x):
        x = np.asarray(x, dtype=float)
        t = math.tan(math.radians(self.angle_deg))
        return np.where((x > self.x_corner) & (x <= 1.0), (x - self.x_corner) * t, 0.0)

    def lower(self, x):
        return np.zeros_like(np.asarray(x, dtype=float))

    def wall_polyline(self):
        return [(np.array([0.0, self.x_corner, 1.0]), np.array([0.0, 0.0, self.height])),
                (np.array([0.0, 1.0]), np.array([0.0, 0.0]))]

    def outline(self):
        return (np.array([0.0, self.x_corner, 1.0, 1.0, 0.0]),
                np.array([0.0, 0.0, self.height, 0.0, 0.0]))
