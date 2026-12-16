"""2-D compressible RANS solver (Navier-Stokes + Menter k-omega SST-2003).

Captures boundary layers, shock/boundary-layer interaction and separation.

Discretisation (cell-centred finite volume on the two-block structured grid):
* inviscid: HLLC with k and omega as passive scalars, MUSCL / van Leer
* viscous: Green-Gauss cell gradients, face gradients with the directional
  (edge-normal) correction, Sutherland viscosity, Pr = 0.72, Pr_t = 0.9
* turbulence: Menter SST-2003 (strain-rate based eddy viscosity, production
  limiter 10 beta*), omega wall value 60 nu / (beta1 d1^2), fully turbulent
* walls: no-slip, adiabatic
* time: implicit matrix-free LU-SGS (Jameson-Yoon / Luo et al.) with local
  time steps, CFL ramp, implicit turbulence destruction terms

Scaling as in euler.py: chord 1, rho_inf 1, a_inf 1, p_inf 1/gamma, T = a^2.
Laminar viscosity mu = sutherland(T) / Re_a with Re_a = Re_chord / M.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
from numba import njit, prange

from .grid import Grid, GridSpec, make_grid

PR = 0.72
MUT_RATIO_MAX = 1.0e5     # turbulent viscosity ratio limit (as Fluent)
PRT = 0.9
# SST constants
BSTAR = 0.09
A1 = 0.31
SK1, SW1, B1, G1 = 0.85, 0.5, 0.075, 5.0 / 9.0
SK2, SW2, B2, G2 = 1.0, 0.856, 0.0828, 0.44


# ----------------------------------------------------------------------------
# kernels
# ----------------------------------------------------------------------------
@njit(inline="always", cache=True)
def _vl(a, b):
    if a * b <= 0.0:
        return 0.0
    return 2.0 * a * b / (a + b)


@njit(inline="always", cache=True)
def _suth(T, S):
    # mu / mu_inf with T in units of T_inf, S = 110.4 K / T_inf
    return T * math.sqrt(T) * (1.0 + S) / (T + S)


@njit(cache=True)
def _hllc6(qL, qR, nx, ny, g, out):
    """HLLC flux (unit normal) for [rho,u,v,p,k,w]; k, w passive. Returns p*."""
    rL, uL, vL, pL = qL[0], qL[1], qL[2], qL[3]
    rR, uR, vR, pR = qR[0], qR[1], qR[2], qR[3]
    cL = math.sqrt(g * pL / rL)
    cR = math.sqrt(g * pR / rR)
    unL = uL * nx + vL * ny
    unR = uR * nx + vR * ny
    EL = pL / (g - 1.0) + 0.5 * rL * (uL * uL + vL * vL)
    ER = pR / (g - 1.0) + 0.5 * rR * (uR * uR + vR * vR)
    SL = min(unL - cL, unR - cR)
    SR = max(unL + cL, unR + cR)
    Ss = (pR - pL + rL * unL * (SL - unL) - rR * unR * (SR - unR)) / \
        (rL * (SL - unL) - rR * (SR - unR))
    ps = pL + rL * (SL - unL) * (Ss - unL)
    if SL >= 0.0 or (Ss >= 0.0 and SR > 0.0):
        r, u, v, p, E, un, S = rL, uL, vL, pL, EL, unL, SL
    else:
        r, u, v, p, E, un, S = rR, uR, vR, pR, ER, unR, SR
    F0 = r * un
    F1 = r * u * un + p * nx
    F2 = r * v * un + p * ny
    F3 = (E + p) * un
    if (SL >= 0.0) or (SR <= 0.0):
        out[0], out[1], out[2], out[3] = F0, F1, F2, F3
    else:
        f = r * (S - un) / (S - Ss)
        out[0] = F0 + S * (f - r)
        out[1] = F1 + S * (f * (u + (Ss - un) * nx) - r * u)
        out[2] = F2 + S * (f * (v + (Ss - un) * ny) - r * v)
        out[3] = F3 + S * (f * (E / r + (Ss - un) * (Ss + p / (r * (S - un)))) - E)
    m = out[0]
    if m >= 0.0:
        out[4] = m * qL[4]
        out[5] = m * qL[5]
    else:
        out[4] = m * qR[4]
        out[5] = m * qR[5]
    return ps


@njit(parallel=True, cache=True)
def _gradients(W, Sxi, Syi, Sxj, Syj, area, g):
    """Green-Gauss gradients of [u, v, T, k, w] in interior cells -> (ni, nj, 5, 2)."""
    ni, nj = area.shape
    G = np.zeros((ni, nj, 5, 2))
    for i in prange(ni):
        ig = i + 2
        for j in range(nj):
            jg = j + 2
            for f in range(4):
                if f == 0:
                    a, b, sx, sy = ig + 1, jg, Sxi[i + 1, j], Syi[i + 1, j]
                elif f == 1:
                    a, b, sx, sy = ig - 1, jg, -Sxi[i, j], -Syi[i, j]
                elif f == 2:
                    a, b, sx, sy = ig, jg + 1, Sxj[i, j + 1], Syj[i, j + 1]
                else:
                    a, b, sx, sy = ig, jg - 1, -Sxj[i, j], -Syj[i, j]
                for q in range(5):
                    if q == 0:
                        v0, v1 = W[ig, jg, 1], W[a, b, 1]
                    elif q == 1:
                        v0, v1 = W[ig, jg, 2], W[a, b, 2]
                    elif q == 2:
                        v0 = g * W[ig, jg, 3] / W[ig, jg, 0]
                        v1 = g * W[a, b, 3] / W[a, b, 0]
                    elif q == 3:
                        v0, v1 = W[ig, jg, 4], W[a, b, 4]
                    else:
                        v0, v1 = W[ig, jg, 5], W[a, b, 5]
                    vf = 0.5 * (v0 + v1)
                    G[i, j, q, 0] += vf * sx
                    G[i, j, q, 1] += vf * sy
            for q in range(5):
                G[i, j, q, 0] /= area[i, j]
                G[i, j, q, 1] /= area[i, j]
    return G


@njit(parallel=True, cache=True)
def _turb_aux(W, G, d, g, Ssuth, Re_a, laminar):
    """SST eddy viscosity, blending F1, sources (per volume) and implicit diagonals."""
    ni, nj = d.shape
    mut = np.zeros((ni, nj))
    F1 = np.ones((ni, nj))
    src = np.zeros((ni, nj, 2))
    dia = np.zeros((ni, nj, 2))
    if laminar:
        return mut, F1, src, dia
    for i in prange(ni):
        for j in range(nj):
            r = W[i + 2, j + 2, 0]
            p = W[i + 2, j + 2, 3]
            k = max(W[i + 2, j + 2, 4], 1e-20)
            w = max(W[i + 2, j + 2, 5], 1e-20)
            T = g * p / r
            mul = _suth(T, Ssuth) / Re_a
            nu = mul / r
            ux, uy = G[i, j, 0, 0], G[i, j, 0, 1]
            vx, vy = G[i, j, 1, 0], G[i, j, 1, 1]
            kx, ky = G[i, j, 3, 0], G[i, j, 3, 1]
            wx, wy = G[i, j, 4, 0], G[i, j, 4, 1]
            div = ux + vy
            S2 = 2.0 * (ux * ux + vy * vy) + (uy + vx) ** 2
            Smag = math.sqrt(S2)
            dd = d[i, j]
            gkw = kx * wx + ky * wy
            CD = max(2.0 * r * SW2 / w * gkw, 1e-20)
            sk = math.sqrt(k)
            t1 = sk / (BSTAR * w * dd)
            t2 = 500.0 * nu / (dd * dd * w)
            arg1 = min(max(t1, t2), 4.0 * r * SW2 * k / (CD * dd * dd))
            f1 = math.tanh(arg1 ** 4)
            arg2 = max(2.0 * t1, t2)
            f2 = math.tanh(arg2 * arg2)
            mt = min(r * A1 * k / max(A1 * w, Smag * f2), MUT_RATIO_MAX * mul)
            P = mt * (S2 - 2.0 / 3.0 * div * div) - 2.0 / 3.0 * r * k * div
            P = max(P, 0.0)
            Pt = min(P, 10.0 * BSTAR * r * k * w)
            gb = f1 * G1 + (1.0 - f1) * G2
            bb = f1 * B1 + (1.0 - f1) * B2
            Pw = gb * r * min(S2, Pt / max(mt, 1e-30))
            src[i, j, 0] = Pt - BSTAR * r * w * k
            src[i, j, 1] = Pw - bb * r * w * w + 2.0 * (1.0 - f1) * r * SW2 / w * gkw
            dia[i, j, 0] = BSTAR * w
            dia[i, j, 1] = 2.0 * bb * w
            mut[i, j] = mt
            F1[i, j] = f1
    return mut, F1, src, dia


@njit(cache=True)
def _face_flux(W, Gg, XC, YC, MUT, F1g, a0, a1, b0, b1, c0, c1, d0, d1,
               Sx, Sy, second, g, Ssuth, Re_a, out, qL, qR):
    """Inviscid - viscous flux through the face between cells b and c.

    Returns (p*, lam_c, lam_v, tau_x, tau_y); flux in out[0:6].
    """
    L = math.sqrt(Sx * Sx + Sy * Sy)
    nx = Sx / L
    ny = Sy / L
    for k in range(6):
        wb = W[b0, b1, k]
        wc = W[c0, c1, k]
        if second:
            qL[k] = wb + 0.5 * _vl(wb - W[a0, a1, k], wc - wb)
            qR[k] = wc - 0.5 * _vl(wc - wb, W[d0, d1, k] - wc)
        else:
            qL[k] = wb
            qR[k] = wc
    if qL[0] <= 0.0 or qL[3] <= 0.0 or qR[0] <= 0.0 or qR[3] <= 0.0:
        for k in range(6):
            qL[k] = W[b0, b1, k]
            qR[k] = W[c0, c1, k]
    ps = _hllc6(qL, qR, nx, ny, g, out)
    for k in range(6):
        out[k] *= L
    # ---- viscous part ----
    rb, rc = W[b0, b1, 0], W[c0, c1, 0]
    Tb = g * W[b0, b1, 3] / rb
    Tc = g * W[c0, c1, 3] / rc
    rf = 0.5 * (rb + rc)
    uf = 0.5 * (W[b0, b1, 1] + W[c0, c1, 1])
    vf = 0.5 * (W[b0, b1, 2] + W[c0, c1, 2])
    Tf = 0.5 * (Tb + Tc)
    mul = _suth(Tf, Ssuth) / Re_a
    mt = 0.5 * (MUT[b0, b1] + MUT[c0, c1])
    if mt < 0.0:
        mt = 0.0
    f1 = 0.5 * (F1g[b0, b1] + F1g[c0, c1])
    dx = XC[c0, c1] - XC[b0, b1]
    dy = YC[c0, c1] - YC[b0, b1]
    dist = math.sqrt(dx * dx + dy * dy)
    ex = dx / dist
    ey = dy / dist
    gr = np.empty((5, 2))
    for q in range(5):
        gx = 0.5 * (Gg[b0 - 1, b1 - 1, q, 0] + Gg[c0 - 1, c1 - 1, q, 0])
        gy = 0.5 * (Gg[b0 - 1, b1 - 1, q, 1] + Gg[c0 - 1, c1 - 1, q, 1])
        if q == 0:
            vb, vc = W[b0, b1, 1], W[c0, c1, 1]
        elif q == 1:
            vb, vc = W[b0, b1, 2], W[c0, c1, 2]
        elif q == 2:
            vb, vc = Tb, Tc
        elif q == 3:
            vb, vc = W[b0, b1, 4], W[c0, c1, 4]
        else:
            vb, vc = W[b0, b1, 5], W[c0, c1, 5]
        corr = (vc - vb) / dist - (gx * ex + gy * ey)
        gr[q, 0] = gx + corr * ex
        gr[q, 1] = gy + corr * ey
    mue = mul + mt
    ux, uy = gr[0, 0], gr[0, 1]
    vx, vy = gr[1, 0], gr[1, 1]
    div = ux + vy
    txx = mue * (2.0 * ux - 2.0 / 3.0 * div)
    tyy = mue * (2.0 * vy - 2.0 / 3.0 * div)
    txy = mue * (uy + vx)
    kap = (mul / PR + mt / PRT) / (g - 1.0)
    fx = txx * Sx + txy * Sy
    fy = txy * Sx + tyy * Sy
    fe = uf * fx + vf * fy + kap * (gr[2, 0] * Sx + gr[2, 1] * Sy)
    sk = f1 * SK1 + (1.0 - f1) * SK2
    sw = f1 * SW1 + (1.0 - f1) * SW2
    fk = (mul + sk * mt) * (gr[3, 0] * Sx + gr[3, 1] * Sy)
    fw = (mul + sw * mt) * (gr[4, 0] * Sx + gr[4, 1] * Sy)
    out[1] -= fx
    out[2] -= fy
    out[3] -= fe
    out[4] -= fk
    out[5] -= fw
    cf = math.sqrt(g * 0.5 * (W[b0, b1, 3] + W[c0, c1, 3]) / rf)
    lam_c = (abs(uf * nx + vf * ny) + cf) * L
    lam_v = max(4.0 / 3.0, g / PR) * mue / rf * L / dist
    return ps, lam_c, lam_v, fx, fy


@njit(parallel=True, cache=True)
def _residual(W, Gg, XC, YC, MUT, F1g, Sxi, Syi, Sxj, Syj, src, area,
              second, g, Ssuth, Re_a):
    ni = Sxj.shape[0]
    nj = Sxi.shape[1]
    Fi = np.empty((ni + 1, nj, 6))
    Fj = np.empty((ni, nj + 1, 6))
    lci = np.empty((ni + 1, nj))
    lvi = np.empty((ni + 1, nj))
    lcj = np.empty((ni, nj + 1))
    lvj = np.empty((ni, nj + 1))
    Pj = np.empty((ni, nj + 1))
    Tj = np.empty((ni, nj + 1, 2))
    for i in prange(ni + 1):
        out = np.empty(6)
        qL = np.empty(6)
        qR = np.empty(6)
        for j in range(nj):
            jg = j + 2
            ps, lc, lv, tx, ty = _face_flux(W, Gg, XC, YC, MUT, F1g, i, jg, i + 1, jg,
                                            i + 2, jg, i + 3, jg, Sxi[i, j], Syi[i, j],
                                            second, g, Ssuth, Re_a, out, qL, qR)
            for k in range(6):
                Fi[i, j, k] = out[k]
            lci[i, j] = lc
            lvi[i, j] = lv
    for i in prange(ni):
        out = np.empty(6)
        qL = np.empty(6)
        qR = np.empty(6)
        ig = i + 2
        for j in range(nj + 1):
            ps, lc, lv, tx, ty = _face_flux(W, Gg, XC, YC, MUT, F1g, ig, j, ig, j + 1,
                                            ig, j + 2, ig, j + 3, Sxj[i, j], Syj[i, j],
                                            second, g, Ssuth, Re_a, out, qL, qR)
            for k in range(6):
                Fj[i, j, k] = out[k]
            lcj[i, j] = lc
            lvj[i, j] = lv
            Pj[i, j] = ps
            Tj[i, j, 0] = tx
            Tj[i, j, 1] = ty
    R = np.empty((ni, nj, 6))
    for i in prange(ni):
        for j in range(nj):
            for k in range(6):
                R[i, j, k] = Fi[i + 1, j, k] - Fi[i, j, k] + Fj[i, j + 1, k] - Fj[i, j, k]
            R[i, j, 4] -= src[i, j, 0] * area[i, j]
            R[i, j, 5] -= src[i, j, 1] * area[i, j]
    return R, lci, lvi, lcj, lvj, Pj, Tj


@njit(inline="always", cache=True)
def _flux_n(U0, U1, U2, U3, U4, U5, sx, sy, g, out):
    r = U0
    u = U1 / r
    v = U2 / r
    p = (g - 1.0) * (U3 - 0.5 * r * (u * u + v * v))
    un = u * sx + v * sy
    out[0] = r * un
    out[1] = U1 * un + p * sx
    out[2] = U2 * un + p * sy
    out[3] = (U3 + p) * un
    out[4] = U4 * un
    out[5] = U5 * un


@njit(cache=True)
def _lusgs(U, R, area, Sxi, Syi, Sxj, Syj, lci, lvi, lcj, lvj, Lam, dia, cfl, g, nvar):
    """Matrix-free LU-SGS: returns dU solving (approximately) J dU = -R.

    Lam: per-cell sum over its faces of (lam_c/2 + lam_v). A j-face with zero
    area (a wall between stacked blocks) couples nothing.
    """
    ni, nj = area.shape
    D = np.empty((ni, nj, 6))
    for i in range(ni):
        for j in range(nj):
            dd = Lam[i, j] * (1.0 + 1.0 / cfl)
            for k in range(4):
                D[i, j, k] = dd
            D[i, j, 4] = dd + dia[i, j, 0] * area[i, j]
            D[i, j, 5] = dd + dia[i, j, 1] * area[i, j]
    dU = np.zeros((ni, nj, 6))
    f0 = np.empty(6)
    f1 = np.empty(6)
    rhs = np.empty(6)
    # forward sweep
    for i in range(ni):
        for j in range(nj):
            for k in range(nvar):
                rhs[k] = -R[i, j, k]
            for nb in range(2):
                if nb == 0:
                    if i == 0:
                        continue
                    a, b = i - 1, j
                    sx, sy = -Sxi[i, j], -Syi[i, j]
                    lc, lv = lci[i, j], lvi[i, j]
                else:
                    if j == 0:
                        continue
                    a, b = i, j - 1
                    sx, sy = -Sxj[i, j], -Syj[i, j]
                    lc, lv = lcj[i, j], lvj[i, j]
                _flux_n(U[a, b, 0], U[a, b, 1], U[a, b, 2], U[a, b, 3], U[a, b, 4],
                        U[a, b, 5], sx, sy, g, f0)
                _flux_n(U[a, b, 0] + dU[a, b, 0], U[a, b, 1] + dU[a, b, 1],
                        U[a, b, 2] + dU[a, b, 2], U[a, b, 3] + dU[a, b, 3],
                        U[a, b, 4] + dU[a, b, 4], U[a, b, 5] + dU[a, b, 5], sx, sy, g, f1)
                for k in range(nvar):
                    rhs[k] -= 0.5 * (f1[k] - f0[k] - lc * dU[a, b, k]) - lv * dU[a, b, k]
            for k in range(nvar):
                dU[i, j, k] = rhs[k] / D[i, j, k]
    # backward sweep
    for i in range(ni - 1, -1, -1):
        for j in range(nj - 1, -1, -1):
            for k in range(nvar):
                rhs[k] = 0.0
            for nb in range(2):
                if nb == 0:
                    if i == ni - 1:
                        continue
                    a, b = i + 1, j
                    sx, sy = Sxi[i + 1, j], Syi[i + 1, j]
                    lc, lv = lci[i + 1, j], lvi[i + 1, j]
                else:
                    if j == nj - 1:
                        continue
                    a, b = i, j + 1
                    sx, sy = Sxj[i, j + 1], Syj[i, j + 1]
                    lc, lv = lcj[i, j + 1], lvj[i, j + 1]
                _flux_n(U[a, b, 0], U[a, b, 1], U[a, b, 2], U[a, b, 3], U[a, b, 4],
                        U[a, b, 5], sx, sy, g, f0)
                _flux_n(U[a, b, 0] + dU[a, b, 0], U[a, b, 1] + dU[a, b, 1],
                        U[a, b, 2] + dU[a, b, 2], U[a, b, 3] + dU[a, b, 3],
                        U[a, b, 4] + dU[a, b, 4], U[a, b, 5] + dU[a, b, 5], sx, sy, g, f1)
                for k in range(nvar):
                    rhs[k] += 0.5 * (f1[k] - f0[k] - lc * dU[a, b, k]) - lv * dU[a, b, k]
            for k in range(nvar):
                dU[i, j, k] -= rhs[k] / D[i, j, k]
    return dU


@njit(parallel=True, cache=True)
def _wall_distance(xc, yc, sx0, sy0, sx1, sy1):
    out = np.empty(xc.shape)
    for i in prange(xc.shape[0]):
        for j in range(xc.shape[1]):
            best = 1e30
            px, py = xc[i, j], yc[i, j]
            for s in range(sx0.size):
                dx, dy = sx1[s] - sx0[s], sy1[s] - sy0[s]
                t = ((px - sx0[s]) * dx + (py - sy0[s]) * dy) / (dx * dx + dy * dy)
                t = min(1.0, max(0.0, t))
                qx = sx0[s] + t * dx - px
                qy = sy0[s] + t * dy - py
                best = min(best, qx * qx + qy * qy)
            out[i, j] = math.sqrt(best)
    return out


# ----------------------------------------------------------------------------
# conversions
# ----------------------------------------------------------------------------
def cons_to_prim(U, g):
    W = np.empty_like(U)
    r = U[..., 0]
    W[..., 0] = r
    W[..., 1] = U[..., 1] / r
    W[..., 2] = U[..., 2] / r
    W[..., 3] = (g - 1) * (U[..., 3] - 0.5 * (U[..., 1] ** 2 + U[..., 2] ** 2) / r)
    W[..., 4] = U[..., 4] / r
    W[..., 5] = U[..., 5] / r
    return W


def prim_to_cons(W, g):
    U = np.empty_like(W)
    r = W[..., 0]
    U[..., 0] = r
    U[..., 1] = r * W[..., 1]
    U[..., 2] = r * W[..., 2]
    U[..., 3] = W[..., 3] / (g - 1) + 0.5 * r * (W[..., 1] ** 2 + W[..., 2] ** 2)
    U[..., 4] = r * W[..., 4]
    U[..., 5] = r * W[..., 5]
    return U


# ----------------------------------------------------------------------------
# set-up helpers
# ----------------------------------------------------------------------------
def sutherland_dim(T):
    return 1.716e-5 * (T / 273.15) ** 1.5 * (273.15 + 110.4) / (T + 110.4)


def first_cell_height(mach, reynolds, T_inf=268.7, y_plus=1.0, gamma=1.4, x_ref=0.05):
    """Wall spacing (in chords) for a target y+ using a turbulent flat-plate estimate.

    Uses adiabatic-wall density/viscosity and the skin friction at x_ref chords
    (near the leading edge, where the wall shear is highest).
    """
    Tw = 1 + 0.89 * 0.5 * (gamma - 1) * mach ** 2          # T_w / T_inf
    rw = 1 / Tw
    muw = sutherland_dim(Tw * T_inf) / sutherland_dim(T_inf)
    Rex = reynolds * x_ref
    cf = 0.455 / math.log(0.06 * Rex) ** 2 * 0.6            # rough compressibility factor
    tau = cf * 0.5 * mach ** 2                              # rho_inf a_inf^2 units
    utau = math.sqrt(tau / rw)
    nu_w = muw / (reynolds / mach) / rw
    return y_plus * nu_w / utau


def viscous_grid_spec(mach, reynolds, T_inf=268.7, y_plus=1.0, level="medium") -> GridSpec:
    h = first_cell_height(mach, reynolds, T_inf, y_plus)
    base = {
        "coarse": dict(n_chord=120, n_up=20, n_down=30, growth=1.2, h_max=0.016, y_cap=0.3),
        "medium": dict(n_chord=180, n_up=30, n_down=40, growth=1.15, h_max=0.01, y_cap=0.4),
        "fine": dict(n_chord=300, n_up=40, n_down=60, growth=1.1, h_max=0.006, y_cap=0.4),
    }[level]
    return GridSpec(h_wall=h, **base)


@dataclass
class RansConfig:
    mach: float = 3.0
    alpha_deg: float = 0.0
    reynolds: float = 5.3e7          # rho V c / mu at freestream
    T_inf: float = 268.7             # K, sets the Sutherland constant ratio
    turbulence: str = "sst"          # "sst" or "laminar"
    tu: float = 0.001                # freestream turbulence intensity
    mut_ratio: float = 1.0           # freestream mu_t / mu
    gamma: float = 1.4

    @property
    def re_a(self):
        return self.reynolds / self.mach

    @property
    def s_suth(self):
        return 110.4 / self.T_inf

    def w_inf(self):
        a = math.radians(self.alpha_deg)
        k = 1.5 * (self.tu * self.mach) ** 2
        mu = 1.0 / self.re_a
        w = k / (self.mut_ratio * mu) if self.turbulence == "sst" else 1.0
        return np.array([1.0, self.mach * math.cos(a), self.mach * math.sin(a),
                         1.0 / self.gamma, k, w])


@dataclass
class RansResult:
    cl: float
    cd: float
    cd_pressure: float
    cd_friction: float
    cm_le: float
    converged: bool
    iterations: int
    residual_drop: float
    wall_time: float
    y_plus_max: float
    separated: list                    # [(side, x_start, x_end), ...]
    grid: Grid = field(repr=False)
    cfg: RansConfig = field(repr=False)
    W_upper: np.ndarray = field(repr=False)
    W_lower: np.ndarray = field(repr=False)
    wall: dict = field(repr=False, default_factory=dict)
    history: list = field(default_factory=list, repr=False)

    @property
    def l_over_d(self):
        return self.cl / self.cd if self.cd > 0 else float("inf")


class RansSolver:
    def __init__(self, body, cfg: RansConfig, grid: GridSpec | str | None = "medium"):
        if grid is None or isinstance(grid, str):
            grid = viscous_grid_spec(cfg.mach, cfg.reynolds, cfg.T_inf, 1.0, grid or "medium")
        self.body = body
        self.cfg = cfg
        self.grid = make_grid(body, grid)
        g = self.grid
        self.nvar = 4 if cfg.turbulence == "laminar" else 6
        # wall distance
        segs = []
        for xs, ys in body.wall_polyline():
            for k in range(len(xs) - 1):
                segs.append((xs[k], ys[k], xs[k + 1], ys[k + 1]))
        s = np.array(segs, dtype=float).T
        self.d_u = _wall_distance(g.upper.xc, g.upper.yc, *s)
        self.d_l = _wall_distance(g.lower.xc, g.lower.yc, *s)
        # wall unit normals (+j direction) and ghost cell centres
        self._n_u = self._unit(g.upper.Sxj[:, 0], g.upper.Syj[:, 0])[g.wall]
        self._n_l = self._unit(g.lower.Sxj[:, -1], g.lower.Syj[:, -1])[g.wall]
        self.XCu, self.YCu, self.XCl, self.YCl = self._ghost_centres()

    @staticmethod
    def _unit(sx, sy):
        L = np.hypot(sx, sy)
        return np.stack([sx / L, sy / L], axis=1)

    def _ghost_centres(self):
        g = self.grid
        out = []
        for blk in (g.upper, g.lower):
            ni, nj = blk.shape
            XC = np.zeros((ni + 4, nj + 4))
            YC = np.zeros((ni + 4, nj + 4))
            XC[2:-2, 2:-2] = blk.xc
            YC[2:-2, 2:-2] = blk.yc
            out.append([XC, YC])
        (XCu, YCu), (XCl, YCl) = out
        wall, off = g.wall, ~g.wall
        I = slice(2, -2)
        # interface: neighbour block centres
        for a, b in ((XCu, XCl), (YCu, YCl)):
            a[I, 1][off] = b[I, -3][off]
            a[I, 0][off] = b[I, -4][off]
            b[I, -2][off] = a[I, 2][off]
            b[I, -1][off] = a[I, 3][off]
        # wall: reflect across the wall face line
        for XC, YC, X, Y, jn, gi, src in (
                (XCu, YCu, g.upper.X[:, 0], g.upper.Y[:, 0], None, (1, 0), (2, 3)),
                (XCl, YCl, g.lower.X[:, -1], g.lower.Y[:, -1], None, (-2, -1), (-3, -4))):
            x0, y0 = X[:-1][wall], Y[:-1][wall]
            x1, y1 = X[1:][wall], Y[1:][wall]
            tx, ty = x1 - x0, y1 - y0
            L2 = tx * tx + ty * ty
            for gj, sj in zip(gi, src):
                px, py = XC[I, sj][wall], YC[I, sj][wall]
                t = ((px - x0) * tx + (py - y0) * ty) / L2
                fx, fy = x0 + t * tx, y0 + t * ty
                xs = XC[I, gj].copy()
                ys = YC[I, gj].copy()
                xs[wall] = 2 * fx - px
                ys[wall] = 2 * fy - py
                XC[I, gj] = xs
                YC[I, gj] = ys
        # far-field / inflow / outflow ghosts: linear extrapolation
        for XC, YC, far in ((XCu, YCu, "top"), (XCl, YCl, "bottom")):
            for A in (XC, YC):
                if far == "top":
                    A[I, -2] = 2 * A[I, -3] - A[I, -4]
                    A[I, -1] = 2 * A[I, -2] - A[I, -3]
                else:
                    A[I, 1] = 2 * A[I, 2] - A[I, 3]
                    A[I, 0] = 2 * A[I, 1] - A[I, 2]
                A[1, :] = 2 * A[2, :] - A[3, :]
                A[0, :] = 2 * A[1, :] - A[2, :]
                A[-2, :] = 2 * A[-3, :] - A[-4, :]
                A[-1, :] = 2 * A[-2, :] - A[-3, :]
        return XCu, YCu, XCl, YCl

    # ------------------------------------------------------------------
    def _omega_wall(self, W1, d1):
        T = self.cfg.gamma * W1[..., 3] / W1[..., 0]
        nu = _suth_np(T, self.cfg.s_suth) / self.cfg.re_a / W1[..., 0]
        return 60.0 * nu / (B1 * d1 ** 2)

    def _wall_ghost(self, Wi, d1):
        G = Wi.copy()
        G[..., 1] = -Wi[..., 1]
        G[..., 2] = -Wi[..., 2]
        G[..., 4] = -Wi[..., 4]
        if self.nvar == 6:
            G[..., 5] = np.maximum(2 * self._omega_wall(Wi, d1) - Wi[..., 5], Wi[..., 5])
        return G

    def _fill(self, Wu, Wl):
        g = self.grid
        winf = self.cfg.w_inf()
        wall, off = g.wall, ~g.wall
        for W in (Wu, Wl):
            W[:2] = winf
            W[-2:] = W[-3:-2]
        Wu[:, -2:] = Wu[:, -3:-2]
        Wl[:, :2] = Wl[:, 2:3]
        I = slice(2, -2)
        uin, lin = Wu[I], Wl[I]
        uin[off, 1] = lin[off, -3]
        uin[off, 0] = lin[off, -4]
        lin[off, -2] = Wu[I][off, 2]
        lin[off, -1] = Wu[I][off, 3]
        du = self.d_u[wall, 0]
        dl = self.d_l[wall, -1]
        uin[wall, 1] = self._wall_ghost(uin[wall, 2], du)
        uin[wall, 0] = self._wall_ghost(uin[wall, 3], du)
        lin[wall, -2] = self._wall_ghost(lin[wall, -3], dl)
        lin[wall, -1] = self._wall_ghost(lin[wall, -4], dl)
        Wu[I] = uin
        Wl[I] = lin

    def _fill_scalar(self, Au, Al, ghost_wall_sign):
        """Ghost cells for cell scalars (ni+4, nj+4) such as mu_t and F1."""
        g = self.grid
        wall, off = g.wall, ~g.wall
        for A in (Au, Al):
            A[:2] = A[2:3]
            A[-2:] = A[-3:-2]
        Au[:, -2:] = Au[:, -3:-2]
        Al[:, :2] = Al[:, 2:3]
        I = slice(2, -2)
        u, l = Au[I], Al[I]
        u[off, 1] = l[off, -3]
        u[off, 0] = l[off, -4]
        l[off, -2] = Au[I][off, 2]
        l[off, -1] = Au[I][off, 3]
        u[wall, 1] = ghost_wall_sign * u[wall, 2]
        u[wall, 0] = ghost_wall_sign * u[wall, 3]
        l[wall, -2] = ghost_wall_sign * l[wall, -3]
        l[wall, -1] = ghost_wall_sign * l[wall, -4]
        Au[I] = u
        Al[I] = l

    def _fill_grad(self, Gu, Gl):
        """Gradients with one ghost layer: (ni+2, nj+2, 5, 2)."""
        g = self.grid
        out = []
        for G in (Gu, Gl):
            ni, nj = G.shape[:2]
            A = np.zeros((ni + 2, nj + 2, 5, 2))
            A[1:-1, 1:-1] = G
            A[0] = A[1]
            A[-1] = A[-2]
            A[:, 0] = A[:, 1]
            A[:, -1] = A[:, -2]
            out.append(A)
        Au, Al = out
        off = ~g.wall
        I = slice(1, -1)
        u, l = Au[I], Al[I]
        u[off, 0] = l[off, -2]
        l[off, -1] = Au[I][off, 1]
        Au[I] = u
        Al[I] = l
        return Au, Al

    def _rhs(self, Uu, Ul, second):
        c = self.cfg
        gam = c.gamma
        g = self.grid
        Ws = []
        for U in (Uu, Ul):
            W = np.empty((U.shape[0] + 4, U.shape[1] + 4, 6))
            W[2:-2, 2:-2] = cons_to_prim(U, gam)
            Ws.append(W)
        Wu, Wl = Ws
        self._fill(Wu, Wl)
        bu, bl = g.upper, g.lower
        Gu = _gradients(Wu, bu.Sxi, bu.Syi, bu.Sxj, bu.Syj, bu.area, gam)
        Gl = _gradients(Wl, bl.Sxi, bl.Syi, bl.Sxj, bl.Syj, bl.area, gam)
        lam = c.turbulence == "laminar"
        mu_u, f1_u, src_u, dia_u = _turb_aux(Wu, Gu, self.d_u, gam, c.s_suth, c.re_a, lam)
        mu_l, f1_l, src_l, dia_l = _turb_aux(Wl, Gl, self.d_l, gam, c.s_suth, c.re_a, lam)
        MUu = np.zeros(Wu.shape[:2])
        MUl = np.zeros(Wl.shape[:2])
        MUu[2:-2, 2:-2] = mu_u
        MUl[2:-2, 2:-2] = mu_l
        self._fill_scalar(MUu, MUl, -1.0)
        F1u = np.ones(Wu.shape[:2])
        F1l = np.ones(Wl.shape[:2])
        F1u[2:-2, 2:-2] = f1_u
        F1l[2:-2, 2:-2] = f1_l
        self._fill_scalar(F1u, F1l, 1.0)
        Ggu, Ggl = self._fill_grad(Gu, Gl)
        ru = _residual(Wu, Ggu, self.XCu, self.YCu, MUu, F1u, bu.Sxi, bu.Syi, bu.Sxj, bu.Syj,
                       src_u, bu.area, second, gam, c.s_suth, c.re_a)
        rl = _residual(Wl, Ggl, self.XCl, self.YCl, MUl, F1l, bl.Sxi, bl.Syi, bl.Sxj, bl.Syj,
                       src_l, bl.area, second, gam, c.s_suth, c.re_a)
        return ru, rl, dia_u, dia_l, (Wu, Wl, mu_u, mu_l)

    def _stacked_geometry(self):
        """Lower and upper blocks stacked along j into one implicit system, so the
        interface upstream/downstream of the body is treated implicitly."""
        g = self.grid
        bl, bu = g.lower, g.upper
        off = (~g.wall).astype(float)
        Sxj = np.concatenate([bl.Sxj[:, :-1], (bl.Sxj[:, -1] * off)[:, None], bu.Sxj[:, 1:]], axis=1)
        Syj = np.concatenate([bl.Syj[:, :-1], (bl.Syj[:, -1] * off)[:, None], bu.Syj[:, 1:]], axis=1)
        self._stack = dict(area=np.concatenate([bl.area, bu.area], axis=1),
                           Sxi=np.concatenate([bl.Sxi, bu.Sxi], axis=1),
                           Syi=np.concatenate([bl.Syi, bu.Syi], axis=1),
                           Sxj=Sxj, Syj=Syj, off=off)

    def _implicit(self, Ul, Uu, Rl, Ru, laml, lamu, dia_l, dia_u, cfl):
        if not hasattr(self, "_stack"):
            self._stacked_geometry()
        st = self._stack
        nl = Ul.shape[1]
        lam_cells = []
        for lci, lvi, lcj, lvj in (laml, lamu):
            lam_cells.append(0.5 * (lci[:-1] + lci[1:] + lcj[:, :-1] + lcj[:, 1:]) +
                             (lvi[:-1] + lvi[1:] + lvj[:, :-1] + lvj[:, 1:]))
        Lam = np.concatenate(lam_cells, axis=1)
        lci = np.concatenate([laml[0], lamu[0]], axis=1)
        lvi = np.concatenate([laml[1], lamu[1]], axis=1)
        off = st["off"][:, None]
        lcj = np.concatenate([laml[2][:, :-1], laml[2][:, -1:] * off, lamu[2][:, 1:]], axis=1)
        lvj = np.concatenate([laml[3][:, :-1], laml[3][:, -1:] * off, lamu[3][:, 1:]], axis=1)
        U = np.concatenate([Ul, Uu], axis=1)
        R = np.concatenate([Rl, Ru], axis=1)
        dia = np.concatenate([dia_l, dia_u], axis=1)
        dU = _lusgs(U, R, st["area"], st["Sxi"], st["Syi"], st["Sxj"], st["Syj"], lci, lvi,
                    lcj, lvj, Lam, dia, cfl, self.cfg.gamma, self.nvar)
        return dU[:, :nl], dU[:, nl:]

    def _limit_update(self, U, dU):
        gam = self.cfg.gamma
        if self.nvar == 4:
            dU[..., 4:] = 0.0
        r = U[..., 0]
        rn = r + dU[..., 0]
        p = (gam - 1) * (U[..., 3] - 0.5 * (U[..., 1] ** 2 + U[..., 2] ** 2) / r)
        Un = U + dU
        pn = (gam - 1) * (Un[..., 3] - 0.5 * (Un[..., 1] ** 2 + Un[..., 2] ** 2) / rn.clip(1e-12))
        ratio = np.maximum(np.abs(dU[..., 0]) / r, np.abs(pn - p) / p)
        ratio = np.where(rn > 0, ratio, 1e3)
        ratio = np.where(pn > 0, ratio, np.maximum(ratio, 1e3))
        f = np.minimum(1.0, 0.3 / np.maximum(ratio, 1e-30))[..., None]
        Un = U + f * dU
        if self.nvar == 6:
            # turbulence variables may change by at most a factor of 2 per iteration
            for k in (4, 5):
                Un[..., k] = np.clip(Un[..., k], 0.5 * U[..., k], 2.0 * U[..., k])
            winf = self.cfg.w_inf()
            Un[..., 4] = np.maximum(Un[..., 4], Un[..., 0] * winf[4] * 1e-3)
            Un[..., 5] = np.maximum(Un[..., 5], Un[..., 0] * winf[5] * 1e-3)
        return Un

    def _forces(self, Pu, Pl, Tu, Tl):
        g = self.grid
        c = self.cfg
        pinf = 1 / c.gamma
        bu, bl = g.upper, g.lower
        w = g.wall
        du = Pu[w, 0] - pinf
        dl = Pl[w, -1] - pinf
        Fp = np.array([np.sum(-du * bu.Sxj[w, 0]) + np.sum(dl * bl.Sxj[w, -1]),
                       np.sum(-du * bu.Syj[w, 0]) + np.sum(dl * bl.Syj[w, -1])])
        Fv = np.array([np.sum(Tu[w, 0, 0]) - np.sum(Tl[w, -1, 0]),
                       np.sum(Tu[w, 0, 1]) - np.sum(Tl[w, -1, 1])])
        a = math.radians(c.alpha_deg)
        q = 0.5 * c.mach ** 2

        def lift_drag(F):
            return ((F[1] * math.cos(a) - F[0] * math.sin(a)) / q,
                    (F[0] * math.cos(a) + F[1] * math.sin(a)) / q)
        clp, cdp = lift_drag(Fp)
        clv, cdv = lift_drag(Fv)
        # moment (pressure + friction) about the leading edge, nose-up positive
        xu = 0.5 * (bu.X[1:, 0] + bu.X[:-1, 0])[w]
        yu = 0.5 * (bu.Y[1:, 0] + bu.Y[:-1, 0])[w]
        xl = 0.5 * (bl.X[1:, -1] + bl.X[:-1, -1])[w]
        yl = 0.5 * (bl.Y[1:, -1] + bl.Y[:-1, -1])[w]
        fxu = -du * bu.Sxj[w, 0] + Tu[w, 0, 0]
        fyu = -du * bu.Syj[w, 0] + Tu[w, 0, 1]
        fxl = dl * bl.Sxj[w, -1] - Tl[w, -1, 0]
        fyl = dl * bl.Syj[w, -1] - Tl[w, -1, 1]
        mz = np.sum(-xu * fyu + yu * fxu) + np.sum(-xl * fyl + yl * fxl)
        return clp + clv, cdp, cdv, mz / q

    def _wall_data(self, Pu, Pl, Tu, Tl, Wu, Wl):
        g = self.grid
        c = self.cfg
        q = 0.5 * c.mach ** 2
        out = {}
        for side, blk, jf, P, T, W, sgn, d in (
                ("upper", g.upper, 0, Pu, Tu, Wu, 1.0, self.d_u[:, 0]),
                ("lower", g.lower, -1, Pl, Tl, Wl, -1.0, self.d_l[:, -1])):
            w = g.wall
            X, Y = blk.X[:, jf], blk.Y[:, jf]
            dx, dy = np.diff(X)[w], np.diff(Y)[w]
            L = np.hypot(dx, dy)
            tx, ty = dx / L, dy / L
            tau = sgn * (T[w, jf, 0] * tx + T[w, jf, 1] * ty) / L
            jc = 2 if side == "upper" else -3
            Wc = W[2:-2, jc][w]
            T1 = c.gamma * Wc[:, 3] / Wc[:, 0]
            mu = _suth_np(T1, c.s_suth) / c.re_a
            utau = np.sqrt(np.abs(tau) / Wc[:, 0])
            yplus = Wc[:, 0] * utau * d[w] / mu
            xm = 0.5 * (X[1:] + X[:-1])[w]
            out[side] = dict(x=xm, p=P[w, jf] * c.gamma, cp=(P[w, jf] - 1 / c.gamma) / q,
                             cf=tau / q, y_plus=yplus)
        return out

    @staticmethod
    def _separation(wall):
        seps = []
        for side, d in wall.items():
            neg = d["cf"] < 0
            if not neg.any():
                continue
            x = d["x"]
            idx = np.flatnonzero(np.diff(np.r_[0, neg.astype(int), 0]))
            for a, b in zip(idx[::2], idx[1::2]):
                if b - a >= 2:
                    seps.append((side, float(x[a]), float(x[b - 1])))
        return seps

    # ------------------------------------------------------------------
    def solve(self, max_iter=60000, max_time=900.0, tol=1e-7, cfl_start=0.5,
              cfl_max=100.0, cfl_growth=1.005, first_order_iters=300, force_tol=1e-4,
              force_window=2000, init=None, verbose=False, log_every=500):
        """Iterate to steady state.

        Stops when the density residual has dropped by `tol`, when Cl and Cd
        have varied by less than force_tol * |Cd| over the last `force_window`
        iterations, or after `max_time` seconds (then converged=False).
        """
        t0 = time.time()
        c = self.cfg
        gam = c.gamma
        g = self.grid
        winf = c.w_inf()
        if init is not None:
            Uu, Ul = (prim_to_cons(w, gam) for w in init)
            first_order_iters = 0
        else:
            Uu = np.broadcast_to(prim_to_cons(winf, gam), g.upper.shape + (6,)).copy()
            Ul = np.broadcast_to(prim_to_cons(winf, gam), g.lower.shape + (6,)).copy()
        cfl = cfl_start
        hist = []
        res0 = None
        converged = False
        bu, bl = g.upper, g.lower
        it = 0
        for it in range(1, max_iter + 1):
            second = it > first_order_iters
            (Ru, lciu, lviu, lcju, lvju, Pu, Tu), (Rl, lcil, lvil, lcjl, lvjl, Pl, Tl), \
                dia_u, dia_l, _ = self._rhs(Uu, Ul, second)
            res = math.sqrt((np.sum((Ru[..., 0] / bu.area) ** 2) +
                             np.sum((Rl[..., 0] / bl.area) ** 2)) / g.n_cells)
            if res0 is None or it == first_order_iters + 1:
                res0 = max(res, 1e-300)
            dUl, dUu = self._implicit(Ul, Uu, Rl, Ru, (lcil, lvil, lcjl, lvjl),
                                      (lciu, lviu, lcju, lvju), dia_l, dia_u, cfl)
            Uu = self._limit_update(Uu, dUu)
            Ul = self._limit_update(Ul, dUl)
            if not (np.isfinite(Uu).all() and np.isfinite(Ul).all()):
                where = []
                for name, U, blk in (("upper", Uu, bu), ("lower", Ul, bl)):
                    bad = np.argwhere(~np.isfinite(U).all(axis=-1))
                    if len(bad):
                        i, j = bad[0]
                        where.append(f"{name} cell ({i},{j}) at x={blk.xc[i, j]:.4f} "
                                     f"y={blk.yc[i, j]:.5f}, {len(bad)} cells")
                raise FloatingPointError(f"RANS diverged at iteration {it}: " + "; ".join(where))
            cfl = min(cfl * cfl_growth, cfl_max)
            if it % 10 == 0:
                cl, cdp, cdv, cm = self._forces(Pu, Pl, Tu, Tl)
                drop = res / res0
                hist.append((it, drop, cl, cdp + cdv, cdv))
                if verbose and it % log_every == 0:
                    print(f"it {it:6d} res {drop:9.2e} cl {cl:.5f} cd {cdp + cdv:.5f} "
                          f"(cdf {cdv:.5f}) cfl {cfl:.1f} t {time.time() - t0:.0f}s", flush=True)
                n_win = force_window // 10 + 1
                win = [h for h in hist[-n_win:] if h[0] > first_order_iters]
                if len(win) == n_win:
                    scale = max(abs(win[-1][3]), 1e-2)
                    spread = max(np.ptp([h[2] for h in win]), np.ptp([h[3] for h in win]))
                    if spread < force_tol * scale:
                        converged = True
                        break
                if second and drop < tol:
                    converged = True
                    break
                if time.time() - t0 > max_time:
                    break
        (Ru, *_, Pu, Tu), (Rl, *_, Pl, Tl), _, _, (Wu, Wl, mu_u, mu_l) = self._rhs(Uu, Ul, True)
        cl, cdp, cdv, cm = self._forces(Pu, Pl, Tu, Tl)
        wall = self._wall_data(Pu, Pl, Tu, Tl, Wu, Wl)
        yp = max(float(np.max(d["y_plus"])) for d in wall.values())
        return RansResult(cl, cdp + cdv, cdp, cdv, cm, converged, it,
                          hist[-1][1] if hist else 1.0, time.time() - t0, yp,
                          self._separation(wall), g, c,
                          cons_to_prim(Uu, gam), cons_to_prim(Ul, gam), wall, hist)


def _suth_np(T, S):
    return T ** 1.5 * (1 + S) / (T + S)


def solve_rans(body, mach, alpha_deg, reynolds=5.3e7, T_inf=268.7, turbulence="sst",
               grid="medium", **kw) -> RansResult:
    cfg = RansConfig(mach=mach, alpha_deg=alpha_deg, reynolds=reynolds, T_inf=T_inf,
                     turbulence=turbulence)
    return RansSolver(body, cfg, grid).solve(**kw)
