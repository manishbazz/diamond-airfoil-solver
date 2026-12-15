"""2-D finite-volume Euler solver (cell-centred, structured, two blocks).

* HLLC approximate Riemann solver (Toro), Davis wave-speed estimates
* MUSCL reconstruction of primitive variables with the van Leer limiter
* 3-stage SSP Runge-Kutta with local time stepping to reach steady state
* Slip-wall via mirror ghost cells; supersonic inflow; extrapolated outflow

Non-dimensionalisation: rho_inf = 1, p_inf = 1/gamma (so a_inf = 1),
|V_inf| = M_inf, chord = 1.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
from numba import njit, prange

from .geometry import DiamondAirfoil
from .grid import Grid, GridSpec, make_grid


# ----------------------------------------------------------------------------
# numerical kernels
# ----------------------------------------------------------------------------
@njit(inline="always", cache=True)
def _vanleer(a, b):
    if a * b <= 0.0:
        return 0.0
    return 2.0 * a * b / (a + b)


@njit(inline="always", cache=True)
def _hllc(rL, uL, vL, pL, rR, uR, vR, pR, nx, ny, g):
    """HLLC flux through a face with unit normal (nx, ny). Returns flux and p*."""
    cL = math.sqrt(g * pL / rL)
    cR = math.sqrt(g * pR / rR)
    unL = uL * nx + vL * ny
    unR = uR * nx + vR * ny
    EL = pL / (g - 1.0) + 0.5 * rL * (uL * uL + vL * vL)
    ER = pR / (g - 1.0) + 0.5 * rR * (uR * uR + vR * vR)
    SL = min(unL - cL, unR - cR)
    SR = max(unL + cL, unR + cR)
    den = rL * (SL - unL) - rR * (SR - unR)
    Ss = (pR - pL + rL * unL * (SL - unL) - rR * unR * (SR - unR)) / den
    ps = pL + rL * (SL - unL) * (Ss - unL)
    if SL >= 0.0:
        return (rL * unL, rL * uL * unL + pL * nx, rL * vL * unL + pL * ny,
                (EL + pL) * unL, ps)
    if SR <= 0.0:
        return (rR * unR, rR * uR * unR + pR * nx, rR * vR * unR + pR * ny,
                (ER + pR) * unR, ps)
    if Ss >= 0.0:
        f = rL * (SL - unL) / (SL - Ss)
        F0 = rL * unL
        F1 = rL * uL * unL + pL * nx
        F2 = rL * vL * unL + pL * ny
        F3 = (EL + pL) * unL
        U0, U1, U2, U3 = rL, rL * uL, rL * vL, EL
        S0 = f
        S1 = f * (uL + (Ss - unL) * nx)
        S2 = f * (vL + (Ss - unL) * ny)
        S3 = f * (EL / rL + (Ss - unL) * (Ss + pL / (rL * (SL - unL))))
        return (F0 + SL * (S0 - U0), F1 + SL * (S1 - U1), F2 + SL * (S2 - U2),
                F3 + SL * (S3 - U3), ps)
    f = rR * (SR - unR) / (SR - Ss)
    F0 = rR * unR
    F1 = rR * uR * unR + pR * nx
    F2 = rR * vR * unR + pR * ny
    F3 = (ER + pR) * unR
    U0, U1, U2, U3 = rR, rR * uR, rR * vR, ER
    S0 = f
    S1 = f * (uR + (Ss - unR) * nx)
    S2 = f * (vR + (Ss - unR) * ny)
    S3 = f * (ER / rR + (Ss - unR) * (Ss + pR / (rR * (SR - unR))))
    return (F0 + SR * (S0 - U0), F1 + SR * (S1 - U1), F2 + SR * (S2 - U2),
            F3 + SR * (S3 - U3), ps)


@njit(inline="always", cache=True)
def _face(W, a0, a1, b0, b1, c0, c1, d0, d1, Sx, Sy, second, g):
    """Flux through face between cells b and c (stencil a, b | c, d)."""
    L = math.sqrt(Sx * Sx + Sy * Sy)
    nx = Sx / L
    ny = Sy / L
    qL = np.empty(4)
    qR = np.empty(4)
    for k in range(4):
        wb = W[b0, b1, k]
        wc = W[c0, c1, k]
        if second:
            qL[k] = wb + 0.5 * _vanleer(wb - W[a0, a1, k], wc - wb)
            qR[k] = wc - 0.5 * _vanleer(wc - wb, W[d0, d1, k] - wc)
        else:
            qL[k] = wb
            qR[k] = wc
    if qL[0] <= 0.0 or qL[3] <= 0.0 or qR[0] <= 0.0 or qR[3] <= 0.0:
        for k in range(4):
            qL[k] = W[b0, b1, k]
            qR[k] = W[c0, c1, k]
    f0, f1, f2, f3, ps = _hllc(qL[0], qL[1], qL[2], qL[3],
                               qR[0], qR[1], qR[2], qR[3], nx, ny, g)
    return f0 * L, f1 * L, f2 * L, f3 * L, ps


@njit(parallel=True, cache=True)
def _residual(W, Sxi, Syi, Sxj, Syj, second, g):
    ni = Sxj.shape[0]
    nj = Sxi.shape[1]
    Fi = np.empty((ni + 1, nj, 4))
    Fj = np.empty((ni, nj + 1, 4))
    Pj = np.empty((ni, nj + 1))
    for i in prange(ni + 1):
        for j in range(nj):
            jg = j + 2
            f0, f1, f2, f3, ps = _face(W, i, jg, i + 1, jg, i + 2, jg, i + 3, jg,
                                       Sxi[i, j], Syi[i, j], second, g)
            Fi[i, j, 0] = f0
            Fi[i, j, 1] = f1
            Fi[i, j, 2] = f2
            Fi[i, j, 3] = f3
    for i in prange(ni):
        ig = i + 2
        for j in range(nj + 1):
            f0, f1, f2, f3, ps = _face(W, ig, j, ig, j + 1, ig, j + 2, ig, j + 3,
                                       Sxj[i, j], Syj[i, j], second, g)
            Fj[i, j, 0] = f0
            Fj[i, j, 1] = f1
            Fj[i, j, 2] = f2
            Fj[i, j, 3] = f3
            Pj[i, j] = ps
    R = np.empty((ni, nj, 4))
    lam = np.empty((ni, nj))
    for i in prange(ni):
        for j in range(nj):
            for k in range(4):
                R[i, j, k] = Fi[i + 1, j, k] - Fi[i, j, k] + Fj[i, j + 1, k] - Fj[i, j, k]
            r = W[i + 2, j + 2, 0]
            u = W[i + 2, j + 2, 1]
            v = W[i + 2, j + 2, 2]
            c = math.sqrt(g * W[i + 2, j + 2, 3] / r)
            sx = 0.5 * (Sxi[i, j] + Sxi[i + 1, j])
            sy = 0.5 * (Syi[i, j] + Syi[i + 1, j])
            tx = 0.5 * (Sxj[i, j] + Sxj[i, j + 1])
            ty = 0.5 * (Syj[i, j] + Syj[i, j + 1])
            lam[i, j] = (abs(u * sx + v * sy) + c * math.sqrt(sx * sx + sy * sy)
                         + abs(u * tx + v * ty) + c * math.sqrt(tx * tx + ty * ty))
    return R, lam, Pj


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def cons_to_prim(U, g):
    W = np.empty_like(U)
    W[..., 0] = U[..., 0]
    W[..., 1] = U[..., 1] / U[..., 0]
    W[..., 2] = U[..., 2] / U[..., 0]
    W[..., 3] = (g - 1) * (U[..., 3] - 0.5 * (U[..., 1] ** 2 + U[..., 2] ** 2) / U[..., 0])
    return W


def prim_to_cons(W, g):
    U = np.empty_like(W)
    U[..., 0] = W[..., 0]
    U[..., 1] = W[..., 0] * W[..., 1]
    U[..., 2] = W[..., 0] * W[..., 2]
    U[..., 3] = W[..., 3] / (g - 1) + 0.5 * W[..., 0] * (W[..., 1] ** 2 + W[..., 2] ** 2)
    return U


def _mirror(W, n):
    out = W.copy()
    un = W[..., 1] * n[:, 0] + W[..., 2] * n[:, 1]
    out[..., 1] = W[..., 1] - 2 * un * n[:, 0]
    out[..., 2] = W[..., 2] - 2 * un * n[:, 1]
    return out


@dataclass
class FlowConditions:
    mach: float = 3.0
    alpha_deg: float = 0.0
    gamma: float = 1.4

    @property
    def w_inf(self):
        a = math.radians(self.alpha_deg)
        return np.array([1.0, self.mach * math.cos(a), self.mach * math.sin(a), 1.0 / self.gamma])

    @property
    def q_inf(self):
        return 0.5 * self.mach ** 2  # 0.5 * rho * V^2 with rho=1


@dataclass
class EulerResult:
    cl: float
    cd: float
    cm_le: float
    converged: bool
    iterations: int
    residual_drop: float
    wall_time: float
    grid: Grid = field(repr=False)
    flow: FlowConditions = field(repr=False)
    W_upper: np.ndarray = field(repr=False)
    W_lower: np.ndarray = field(repr=False)
    p_wall_upper: np.ndarray = field(repr=False)
    p_wall_lower: np.ndarray = field(repr=False)
    history: list = field(default_factory=list, repr=False)

    @property
    def l_over_d(self):
        return self.cl / self.cd if self.cd > 0 else float("inf")

    def surface(self):
        """Wall data: dict side -> (x, y, p/p_inf, Cp, face index mask)."""
        g = self.grid
        out = {}
        q = self.flow.q_inf
        pinf = 1 / self.flow.gamma
        for side, blk, jf, pw in (("upper", g.upper, 0, self.p_wall_upper),
                                  ("lower", g.lower, -1, self.p_wall_lower)):
            X, Y = blk.X[:, jf], blk.Y[:, jf]
            xm = 0.5 * (X[1:] + X[:-1])[g.wall]
            ym = 0.5 * (Y[1:] + Y[:-1])[g.wall]
            out[side] = (xm, ym, pw / pinf, (pw - pinf) / q)
        return out


class EulerSolver:
    """Steady 2-D Euler solution around a diamond airfoil."""

    def __init__(self, airfoil: DiamondAirfoil, flow: FlowConditions,
                 grid: GridSpec | str | None = None):
        if isinstance(grid, str):
            grid = GridSpec.level(grid)
        self.airfoil = airfoil
        self.flow = flow
        self.grid = make_grid(airfoil, grid)
        g = self.grid
        wu = g.upper
        wl = g.lower
        Lu = np.hypot(wu.Sxj[:, 0], wu.Syj[:, 0])
        self._nu = np.stack([wu.Sxj[:, 0] / Lu, wu.Syj[:, 0] / Lu], axis=1)[g.wall]
        Ll = np.hypot(wl.Sxj[:, -1], wl.Syj[:, -1])
        self._nl = np.stack([wl.Sxj[:, -1] / Ll, wl.Syj[:, -1] / Ll], axis=1)[g.wall]

    # -- ghost cells --------------------------------------------------------
    def _ghosts(self, Wu, Wl):
        g = self.grid
        winf = self.flow.w_inf
        wall = g.wall
        off = ~wall
        for W in (Wu, Wl):
            W[:2, :, :] = winf                      # supersonic inflow
            W[-2:, :, :] = W[-3:-2, :, :]           # extrapolated outflow
        Wu[:, -2:, :] = Wu[:, -3:-2, :]             # top far field
        Wl[:, :2, :] = Wl[:, 2:3, :]                # bottom far field
        I = slice(2, -2)
        # off-body interface: upper ghosts <- lower top cells and vice versa
        uin = Wu[I]
        lin = Wl[I]
        uin[off, 1] = lin[off, -3]
        uin[off, 0] = lin[off, -4]
        lin[off, -2] = Wu[I][off, 2]
        lin[off, -1] = Wu[I][off, 3]
        # slip wall: mirror ghosts
        uin[wall, 1] = _mirror(uin[wall, 2], self._nu)
        uin[wall, 0] = _mirror(uin[wall, 3], self._nu)
        lin[wall, -2] = _mirror(lin[wall, -3], self._nl)
        lin[wall, -1] = _mirror(lin[wall, -4], self._nl)
        Wu[I] = uin
        Wl[I] = lin

    def _rhs(self, Uu, Ul, second):
        gam = self.flow.gamma
        Wu = np.empty((Uu.shape[0] + 4, Uu.shape[1] + 4, 4))
        Wl = np.empty((Ul.shape[0] + 4, Ul.shape[1] + 4, 4))
        Wu[2:-2, 2:-2] = cons_to_prim(Uu, gam)
        Wl[2:-2, 2:-2] = cons_to_prim(Ul, gam)
        self._ghosts(Wu, Wl)
        bu, bl = self.grid.upper, self.grid.lower
        Ru, lu, Pu = _residual(Wu, bu.Sxi, bu.Syi, bu.Sxj, bu.Syj, second, gam)
        Rl, ll, Pl = _residual(Wl, bl.Sxi, bl.Syi, bl.Sxj, bl.Syj, second, gam)
        return Ru, Rl, lu, ll, Pu, Pl

    # -- main loop ------------------------------------------------------------
    def solve(self, max_iter: int = 4000, tol: float = 1e-6, cfl: float = 0.9,
              first_order_iters: int = 150, init: tuple | None = None,
              force_tol: float = 2e-4, force_window: int = 200, verbose: bool = False) -> EulerResult:
        t0 = time.time()
        gam = self.flow.gamma
        bu, bl = self.grid.upper, self.grid.lower
        if init is not None:
            Uu, Ul = (prim_to_cons(w, gam) for w in init)
            first_order_iters = 0
        else:
            Uu = np.broadcast_to(prim_to_cons(self.flow.w_inf, gam), bu.shape + (4,)).copy()
            Ul = np.broadcast_to(prim_to_cons(self.flow.w_inf, gam), bl.shape + (4,)).copy()
        Au = bu.area[..., None]
        Al = bl.area[..., None]
        res0 = None
        hist = []
        converged = False
        it = 0
        for it in range(1, max_iter + 1):
            second = it > first_order_iters
            Ru, Rl, lu, ll, Pu, Pl = self._rhs(Uu, Ul, second)
            dtu = (cfl / lu)[..., None]
            dtl = (cfl / ll)[..., None]
            res = math.sqrt((np.sum((Ru[..., 0] / Au[..., 0]) ** 2) +
                             np.sum((Rl[..., 0] / Al[..., 0]) ** 2)) / self.grid.n_cells)
            if it == first_order_iters + 1 or res0 is None:
                res0 = max(res, 1e-300) if res0 is None else max(res0, res)
            # SSP-RK3, local time step
            U0u, U0l = Uu, Ul
            U1u = U0u - dtu * Ru
            U1l = U0l - dtl * Rl
            Ru, Rl, *_ = self._rhs(U1u, U1l, second)
            U2u = 0.75 * U0u + 0.25 * (U1u - dtu * Ru)
            U2l = 0.75 * U0l + 0.25 * (U1l - dtl * Rl)
            Ru, Rl, *_ = self._rhs(U2u, U2l, second)
            Uu = U0u / 3 + 2 / 3 * (U2u - dtu * Ru)
            Ul = U0l / 3 + 2 / 3 * (U2l - dtl * Rl)
            if not np.all(np.isfinite(Uu)) or not np.all(np.isfinite(Ul)):
                raise FloatingPointError(f"solution diverged at iteration {it}")
            if it % 10 == 0 or it == max_iter:
                cl, cd, cm = self._forces(Pu, Pl)
                drop = res / res0
                hist.append((it, drop, cl, cd))
                if verbose and it % 100 == 0:
                    print(f"it {it:5d}  res {drop:9.2e}  cl {cl:.6f}  cd {cd:.6f}")
                # forces converged: their spread over the last `force_window`
                # second-order iterations is below force_tol (relative to |Cd|)
                n_win = force_window // 10 + 1
                win = [h for h in hist[-n_win:] if h[0] > first_order_iters]
                if len(win) == n_win:
                    scale = max(abs(cd), 1e-4)
                    spread = max(max(h[2] for h in win) - min(h[2] for h in win),
                                 max(h[3] for h in win) - min(h[3] for h in win))
                    if spread < force_tol * scale:
                        converged = True
                        break
                if second and drop < tol:
                    converged = True
                    break
        _, _, _, _, Pu, Pl = self._rhs(Uu, Ul, True)
        cl, cd, cm = self._forces(Pu, Pl)
        g = self.grid
        return EulerResult(cl, cd, cm, converged, it, hist[-1][1] if hist else 1.0,
                           time.time() - t0, g, self.flow,
                           cons_to_prim(Uu, gam), cons_to_prim(Ul, gam),
                           Pu[g.wall, 0].copy(), Pl[g.wall, -1].copy(), hist)

    def _forces(self, Pu, Pl):
        g = self.grid
        pinf = 1.0 / self.flow.gamma
        bu, bl = g.upper, g.lower
        w = g.wall
        # upper: +j normal points into fluid; lower top face: +j points into body
        du = Pu[w, 0] - pinf
        dl = Pl[w, -1] - pinf
        fxu = -du * bu.Sxj[w, 0]
        fyu = -du * bu.Syj[w, 0]
        fxl = dl * bl.Sxj[w, -1]
        fyl = dl * bl.Syj[w, -1]
        xu = 0.5 * (bu.X[1:, 0] + bu.X[:-1, 0])[w]
        yu = 0.5 * (bu.Y[1:, 0] + bu.Y[:-1, 0])[w]
        xl = 0.5 * (bl.X[1:, -1] + bl.X[:-1, -1])[w]
        yl = 0.5 * (bl.Y[1:, -1] + bl.Y[:-1, -1])[w]
        fx = fxu.sum() + fxl.sum()
        fy = fyu.sum() + fyl.sum()
        mz = np.sum(-xu * fyu + yu * fxu) + np.sum(-xl * fyl + yl * fxl)
        a = math.radians(self.flow.alpha_deg)
        q = self.flow.q_inf
        cl = (fy * math.cos(a) - fx * math.sin(a)) / q
        cd = (fx * math.cos(a) + fy * math.sin(a)) / q
        return cl, cd, mz / q


def solve_euler(airfoil: DiamondAirfoil, mach: float, alpha_deg: float,
                grid: GridSpec | str | None = "medium", **kw) -> EulerResult:
    return EulerSolver(airfoil, FlowConditions(mach, alpha_deg), grid).solve(**kw)
