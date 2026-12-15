"""Diamond (double-wedge) airfoil geometry.

The airfoil sits with its chord on the x axis from x=0 (leading edge) to x=c
(trailing edge). Angle of attack is applied to the freestream, not the body.

A general diamond has four straight panels. The upper ridge is at
(x_u, t_u) and the lower ridge at (x_l, -t_l), all non-dimensional by chord.
A symmetric diamond of thickness ratio t/c has t_u = t_l = t/2, x_u = x_l = 0.5.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np


@dataclass(frozen=True)
class DiamondAirfoil:
    t_u: float = 0.0525          # upper ridge height / chord
    t_l: float = 0.0525          # lower ridge height / chord (positive number)
    x_u: float = 0.5             # upper ridge chordwise position / chord
    x_l: float = 0.5             # lower ridge chordwise position / chord

    @classmethod
    def symmetric(cls, t_over_c: float, x_ridge: float = 0.5) -> "DiamondAirfoil":
        return cls(t_over_c / 2, t_over_c / 2, x_ridge, x_ridge)

    @classmethod
    def from_half_angle(cls, half_angle_deg: float) -> "DiamondAirfoil":
        """Symmetric diamond with ridge at mid-chord and given wedge half-angle."""
        t2 = 0.5 * math.tan(math.radians(half_angle_deg))
        return cls(t2, t2, 0.5, 0.5)

    # ------------------------------------------------------------------
    @property
    def thickness(self) -> float:
        """Maximum thickness / chord (sum of ridge heights)."""
        return self.t_u + self.t_l

    @property
    def area(self) -> float:
        """Cross-section area / chord^2 (useful as a structural constraint)."""
        return 0.5 * (self.t_u + self.t_l)

    def validate(self) -> None:
        for name in ("x_u", "x_l"):
            v = getattr(self, name)
            if not 0.05 <= v <= 0.95:
                raise ValueError(f"{name}={v} must be within [0.05, 0.95]")
        if self.t_u < 0 or self.t_l < 0:
            raise ValueError("ridge heights must be non-negative")

    def upper(self, x):
        x = np.asarray(x, dtype=float)
        return np.where(x <= self.x_u, self.t_u * x / self.x_u,
                        self.t_u * (1 - x) / (1 - self.x_u)) * ((x >= 0) & (x <= 1))

    def lower(self, x):
        x = np.asarray(x, dtype=float)
        return -np.where(x <= self.x_l, self.t_l * x / self.x_l,
                         self.t_l * (1 - x) / (1 - self.x_l)) * ((x >= 0) & (x <= 1))

    @property
    def breakpoints(self):
        """Chordwise positions where the surface has a kink (grid nodes go here)."""
        return sorted({0.0, self.x_u, self.x_l, 1.0})

    def wall_polyline(self):
        """List of wall polylines [(x array, y array), ...] for wall distance."""
        return [(np.array([0.0, self.x_u, 1.0]), np.array([0.0, self.t_u, 0.0])),
                (np.array([0.0, self.x_l, 1.0]), np.array([0.0, -self.t_l, 0.0]))]

    def panels(self):
        """Four panels as (name, (x0,y0), (x1,y1), side) going LE -> TE."""
        return [
            ("upper_front", (0.0, 0.0), (self.x_u, self.t_u), "upper"),
            ("upper_rear", (self.x_u, self.t_u), (1.0, 0.0), "upper"),
            ("lower_front", (0.0, 0.0), (self.x_l, -self.t_l), "lower"),
            ("lower_rear", (self.x_l, -self.t_l), (1.0, 0.0), "lower"),
        ]

    def outline(self):
        """Closed polygon (x, y) for plotting."""
        x = [0.0, self.x_u, 1.0, self.x_l, 0.0]
        y = [0.0, self.t_u, 0.0, -self.t_l, 0.0]
        return np.array(x), np.array(y)

    def to_dict(self):
        return asdict(self)
