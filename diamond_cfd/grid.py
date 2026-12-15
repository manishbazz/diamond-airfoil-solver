"""Two-block structured H-grid around a diamond airfoil.

Both blocks share the same vertical grid lines x_i. The lower block runs from
the bottom far field (y=-H) up to the chord line / lower surface; the upper
block runs from the chord line / upper surface up to y=+H. Upstream and
downstream of the airfoil the two blocks meet on y=0 and exchange data
through ghost cells; on the airfoil, that boundary is a slip wall.
Grid nodes are placed exactly at the leading edge, both ridges and the
trailing edge, so every wall face is a straight piece of one panel.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import DiamondAirfoil


def _stretched(n: int, length: float, h0: float) -> np.ndarray:
    """n+1 points on [0, length], first spacing ~h0, geometric growth."""
    if h0 * n >= length:
        return np.linspace(0.0, length, n + 1)
    lo, hi = 1.0 + 1e-9, 2.0
    for _ in range(200):
        r = 0.5 * (lo + hi)
        s = h0 * (r ** n - 1) / (r - 1)
        if s > length:
            hi = r
        else:
            lo = r
    r = 0.5 * (lo + hi)
    d = h0 * r ** np.arange(n)
    pts = np.concatenate([[0.0], np.cumsum(d)])
    return pts * (length / pts[-1])


def _two_sided(n: int, length: float, h0: float) -> np.ndarray:
    """n+1 points on [0, length], clustered (spacing ~h0) at both ends."""
    half = n // 2
    a = _stretched(half, length / 2, h0)
    b = length - _stretched(n - half, length / 2, h0)[::-1]
    return np.concatenate([a, b[1:]])


@dataclass
class GridSpec:
    n_chord: int = 160       # cells along the chord (split between the panels)
    n_up: int = 30           # cells upstream of the leading edge
    n_down: int = 50         # cells downstream of the trailing edge
    n_normal: int = 90       # cells normal to the surface in each block
    x_up: float = 0.5        # upstream extent / chord
    x_down: float = 1.0      # downstream extent / chord
    height: float = 1.5      # far-field half-height / chord
    h_wall: float = 0.003    # first cell height at the wall / chord

    @classmethod
    def level(cls, name: str) -> "GridSpec":
        """Preset resolutions: coarse (RL), medium (default), fine (validation)."""
        presets = {
            "coarse": cls(n_chord=80, n_up=16, n_down=24, n_normal=48, h_wall=0.006),
            "medium": cls(),
            "fine": cls(n_chord=320, n_up=50, n_down=90, n_normal=180, h_wall=0.0015),
        }
        return presets[name]


@dataclass
class Block:
    X: np.ndarray            # (ni+1, nj+1) node coordinates
    Y: np.ndarray
    Sxi: np.ndarray          # (ni+1, nj)   i-face normal * length, +i direction
    Syi: np.ndarray
    Sxj: np.ndarray          # (ni, nj+1)   j-face normal * length, +j direction
    Syj: np.ndarray
    area: np.ndarray         # (ni, nj)
    xc: np.ndarray           # (ni, nj) cell centres
    yc: np.ndarray

    @classmethod
    def from_nodes(cls, X, Y):
        Sxi = Y[:, 1:] - Y[:, :-1]
        Syi = -(X[:, 1:] - X[:, :-1])
        Sxj = -(Y[1:, :] - Y[:-1, :])
        Syj = X[1:, :] - X[:-1, :]
        # quad area by the cross product of the diagonals
        d1x = X[1:, 1:] - X[:-1, :-1]
        d1y = Y[1:, 1:] - Y[:-1, :-1]
        d2x = X[:-1, 1:] - X[1:, :-1]
        d2y = Y[:-1, 1:] - Y[1:, :-1]
        area = 0.5 * (d1x * d2y - d1y * d2x)
        if np.any(area <= 0):
            raise ValueError("grid has non-positive cell areas")
        xc = 0.25 * (X[1:, 1:] + X[:-1, :-1] + X[:-1, 1:] + X[1:, :-1])
        yc = 0.25 * (Y[1:, 1:] + Y[:-1, :-1] + Y[:-1, 1:] + Y[1:, :-1])
        return cls(X, Y, Sxi, Syi, Sxj, Syj, area, xc, yc)

    @property
    def shape(self):
        return self.area.shape


@dataclass
class Grid:
    upper: Block
    lower: Block
    wall: np.ndarray         # (ni,) bool: column i is on the airfoil
    x_nodes: np.ndarray
    airfoil: DiamondAirfoil
    spec: GridSpec

    @property
    def n_cells(self) -> int:
        return self.upper.area.size + self.lower.area.size


def make_grid(airfoil: DiamondAirfoil, spec: GridSpec | None = None) -> Grid:
    spec = spec or GridSpec()
    airfoil.validate()
    hc = 1.0 / spec.n_chord
    # chordwise nodes: breakpoints at LE, both ridges, TE
    breaks = sorted({0.0, airfoil.x_u, airfoil.x_l, 1.0})
    xs = [np.array([0.0])]
    for a, b in zip(breaks[:-1], breaks[1:]):
        n = max(4, int(round((b - a) * spec.n_chord)))
        xs.append(a + _two_sided(n, b - a, 0.5 * hc)[1:])
    x_air = np.concatenate(xs)
    x_upstream = -_stretched(spec.n_up, spec.x_up, 0.5 * hc)[::-1]
    x_downstream = 1.0 + _stretched(spec.n_down, spec.x_down, 0.5 * hc)
    x = np.concatenate([x_upstream[:-1], x_air, x_downstream[1:]])

    s = _stretched(spec.n_normal, 1.0, spec.h_wall / spec.height)  # 0..1 from wall
    yu_s = airfoil.upper(x)
    yl_s = airfoil.lower(x)
    H = spec.height
    Xu = np.repeat(x[:, None], s.size, axis=1)
    Yu = yu_s[:, None] + (H - yu_s[:, None]) * s[None, :]
    t = 1.0 - s[::-1]                                               # 0..1, clustered at top
    Xl = Xu.copy()
    Yl = -H + (yl_s[:, None] + H) * t[None, :]

    xc = 0.5 * (x[1:] + x[:-1])
    wall = (xc > 0.0) & (xc < 1.0)
    return Grid(Block.from_nodes(Xu, Yu), Block.from_nodes(Xl, Yl), wall, x, airfoil, spec)
