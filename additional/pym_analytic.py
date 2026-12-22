"""PYM posterior mean entropy with the analytic curvature of the posterior at its mode, as in the published MATLAB code (computeH_PYM.m).
The posterior, prior and quadrature are those of h_pym in code/core.py, which approximates the curvature by finite differences.
"""

import sys, pathlib, numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
import core
from scipy.optimize import minimize
from scipy.special import polygamma


def curvature(a, d, icts, mm, N, K):
    """Second derivatives of the negative log posterior in (alpha, d)."""
    i = np.arange(1, int(K))
    z = 1 / (a + i * d)
    t = lambda x: polygamma(1, x)
    H = np.array(
        [
            [t(a + N) - t(a + 1) + (z**2).sum(), (i * z**2).sum()],
            [(i * z**2).sum(), ((i * z) ** 2).sum() - (mm * (t(icts - d) - t(1 - d))).sum()],
        ]
    )
    p = lambda x, y: float(core._pym_logprior(np.array([x]), np.array([y]))[0])
    h, g = 1e-3 * a, 1e-3 * max(1 - d, 1e-3)
    P = np.array(
        [
            [(p(a + h, d) - 2 * p(a, d) + p(a - h, d)) / h**2, 0.0],
            [0.0, (p(a, d + g) - 2 * p(a, d) + p(a, d - g)) / g**2],
        ]
    )
    P[0, 1] = P[1, 0] = (p(a + h, d + g) - p(a + h, d - g) - p(a - h, d + g) + p(a - h, d - g)) / (4 * h * g)
    return H - P


def h_pym(vals, mult):
    icts, mm = vals.astype(float), mult.astype(float)
    N, K = float((icts * mm).sum()), float(mm.sum())
    if not np.any(icts > 1):
        return np.inf
    if K == 1:
        return np.nan
    f = lambda a, d: core._nlp(a, d, icts, mm, N, K)
    t = lambda u: (np.exp(u[0]), 1 / (1 + np.exp(-u[1])))
    best = None
    grid = [
        (la, ld)
        for la in np.log(K) + np.array([-9.0, -6.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 5.0, 8.0])
        for ld in (-8.0, -4.0, -2.0, -0.7, 0.5, 1.5, 3.0)
    ]
    grid.sort(key=lambda u: f(*t(u)))
    for u0 in (grid[0], grid[1], (np.log(K) + 3, -6.0)):
        r = minimize(
            lambda u: min(f(*t(u)), 1e300),
            u0,
            method="Nelder-Mead",
            options=dict(xatol=1e-7, fatol=1e-9, maxiter=1500, maxfev=1500),
        )
        if best is None or r.fun < best.fun - 1e-9:
            best = r
    a, d = t(best.x)
    H = curvature(a, d, icts, mm, N, K)
    e = np.finfo(float).eps
    if np.all(np.isfinite(H)) and H[0, 0] > 0 and np.linalg.det(H) > 0:
        C = np.linalg.inv(H)
        sa, sd = 6 * np.sqrt(C[0, 0]), 6 * np.sqrt(C[1, 1])
        ax, aw = core._gl(max(a - sa, e), a + sa)
        dx, dw = core._gl(max(d - sd, e), min(1 - e, max(d + sd, e)))
    else:
        ax, aw = core._CHEB
        dx, dw = core._gl(e, 1 - e)
    A, D = np.meshgrid(ax, dx)
    A, D, W = A.ravel(), D.ravel(), np.outer(dw, aw).ravel()
    L = core._pym_logli(A, D, icts, mm, N, K) + core._pym_logprior(A, D)
    g = np.isfinite(L) & (W > 0)
    if not g.any():
        return np.nan
    lw = L[g] + np.log(W[g])
    w = np.exp(lw - lw.max())
    return float((w * core._pym_condmean(A[g], D[g], icts, mm, N, K)).sum() / w.sum())
