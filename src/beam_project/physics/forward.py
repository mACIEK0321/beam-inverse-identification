"""Analytical-numerical forward model of a variable-height cantilever (plan stage 1).

Euler-Bernoulli, clamp at x = 0, free end at x = L, static transverse point loads.
Sign convention (plan 2.4): F > 0 and w > 0 downward, M > 0 = top surface in tension.

    M(x)        = sum_i F_i * max(a_i - x, 0)
    V(x)        = sum_i F_i * 1[x < a_i]            (M' = -V)
    kappa(x)    = M / (E I(x)),   I = b h^3 / 12
    sigma_top   = M h / (2 I) = 6 M / (b h^2),  eps_top = sigma_top / E
    theta(x)    = int_0^x kappa ds
    w(x)        = int_0^x (x - s) kappa(s) ds

Two integration methods are provided (DECISIONS.md D-010):

* ``"reference"`` - for every evaluation point the interval [0, x] is split at all
  breakpoints (x = 0, L/2, load positions) and integrated with high-order
  Gauss-Legendre. Slow (Python loop over points) but very accurate.
* ``"fast"`` - vectorised: one node set = uniform base grid + evaluation points + all
  breakpoints; on every segment kappa is smooth (M and h are linear), so a 3-point
  Gauss rule per segment plus the exact recursion
  ``theta_{j+1} = theta_j + A_j`` and ``w_{j+1} = w_j + theta_j * dx_j + B_j``
  gives O(dx^6) accuracy at negligible cost.

The maximum |sigma| is computed EXACTLY (not on a grid): on every segment between
breakpoints M and h are linear, so d(M/h^2)/dx = 0 gives a single candidate
``t* = (m1 h_a - 2 c1 M_a) / (c1 m1)`` (plan stage 1, "M' h - 2 M h' = 0").
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

from beam_project.physics.geometry import case_breakpoints, field_grid, slenderness, taper_ratio
from beam_project.schemas import BeamCase, BeamResponse, SensorLayout, SensorObservation

DEFAULT_FILTERS: dict[str, float] = {
    "min_slenderness": 10.0,
    "max_taper_ratio": 2.5,
    "max_stress_ratio": 0.5,
    "max_deflection_ratio": 0.02,
}

_X_TOL = 1e-12  # relative tolerance for "x lies on the beam"


@lru_cache(maxsize=None)
def _gauss_legendre(n: int) -> tuple[np.ndarray, np.ndarray]:
    t, wts = np.polynomial.legendre.leggauss(int(n))
    t.setflags(write=False)
    wts.setflags(write=False)
    return t, wts


# --------------------------------------------------------------------------- statics
def bending_moment(case: BeamCase, x: np.ndarray | float) -> np.ndarray:
    """M(x) [N m], positive = top surface in tension."""
    x = np.asarray(x, dtype=float)
    if case.K == 0:
        return np.zeros_like(x)
    a = case.load_x
    F = case.load_F
    return np.sum(F * np.maximum(a - x[..., None], 0.0), axis=-1)


def shear_force(case: BeamCase, x: np.ndarray | float) -> np.ndarray:
    """Conventional positive shear V(x) = sum F_i 1[x < a_i] [N]; M'(x) = -V(x)."""
    x = np.asarray(x, dtype=float)
    if case.K == 0:
        return np.zeros_like(x)
    return np.sum(case.load_F * (x[..., None] < case.load_x), axis=-1)


def curvature(case: BeamCase, x: np.ndarray | float) -> np.ndarray:
    """kappa(x) = M / (E I) [1/m]."""
    x = np.asarray(x, dtype=float)
    return bending_moment(case, x) / (case.material.E * case.geometry.I(x))


def stress_top(case: BeamCase, x: np.ndarray | float) -> np.ndarray:
    """Nominal bending stress on the top surface [Pa] (bottom surface = -sigma_top)."""
    x = np.asarray(x, dtype=float)
    g = case.geometry
    return 6.0 * bending_moment(case, x) / (g.b * g.h(x) ** 2)


# --------------------------------------------------------------------------- integration
def _check_x_eval(case: BeamCase, x_eval: np.ndarray) -> np.ndarray:
    x_eval = np.asarray(x_eval, dtype=float).reshape(-1)
    L = case.geometry.L
    if x_eval.size == 0:
        raise ValueError("x_eval must not be empty")
    if np.any(~np.isfinite(x_eval)) or np.any(x_eval < -_X_TOL * L) or np.any(x_eval > L * (1 + _X_TOL)):
        raise ValueError(f"x_eval must lie in [0, L={L}]")
    return np.clip(x_eval, 0.0, L)


def integrate_fast(
    case: BeamCase, x_eval: np.ndarray, n_base: int = 400, n_gauss: int = 3
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised slope/deflection.

    Returns ``(theta_eval, w_eval, nodes, theta_nodes, w_nodes)``; the node arrays are the
    full dense solution (used for max |w|).
    """
    x_eval = _check_x_eval(case, x_eval)
    L = case.geometry.L
    nodes = np.unique(np.concatenate((np.linspace(0.0, L, int(n_base) + 1), x_eval, case_breakpoints(case))))
    x0, x1 = nodes[:-1], nodes[1:]
    dx = x1 - x0
    t, wts = _gauss_legendre(n_gauss)
    s = x0[:, None] + 0.5 * (t[None, :] + 1.0) * dx[:, None]          # (nseg, ng)
    kap = curvature(case, s)
    half = 0.5 * dx
    A = half * np.sum(wts * kap, axis=1)                                # int kappa
    B = half * np.sum(wts * (x1[:, None] - s) * kap, axis=1)            # int (x1 - s) kappa
    theta_nodes = np.concatenate(([0.0], np.cumsum(A)))
    w_nodes = np.concatenate(([0.0], np.cumsum(theta_nodes[:-1] * dx + B)))
    idx = np.searchsorted(nodes, x_eval)
    return theta_nodes[idx], w_nodes[idx], nodes, theta_nodes, w_nodes


def integrate_reference(case: BeamCase, x_eval: np.ndarray, n_gauss: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Per-point Gauss-Legendre integration split at all breakpoints (accurate, slower)."""
    x_eval = _check_x_eval(case, x_eval)
    bps = case_breakpoints(case)
    t, wts = _gauss_legendre(n_gauss)
    theta = np.empty_like(x_eval)
    w = np.empty_like(x_eval)
    for k, x in enumerate(x_eval):
        if x <= 0.0:
            theta[k] = w[k] = 0.0
            continue
        edges = np.unique(np.concatenate(([0.0, x], bps[(bps > 0.0) & (bps < x)])))
        lo, hi = edges[:-1], edges[1:]
        s = lo[:, None] + 0.5 * (t[None, :] + 1.0) * (hi - lo)[:, None]
        kap = curvature(case, s)
        half = 0.5 * (hi - lo)[:, None]
        theta[k] = np.sum(half * wts * kap)
        w[k] = np.sum(half * wts * (x - s) * kap)
    return theta, w


# --------------------------------------------------------------------------- extrema
def sigma_extremum(case: BeamCase) -> tuple[float, float]:
    """Exact max |sigma_top| over [0, L] and its location (smallest x on ties)."""
    g = case.geometry
    bps = case_breakpoints(case)
    cands = [bps]
    xa, xb = bps[:-1], bps[1:]
    Ma, Mb = bending_moment(case, xa), bending_moment(case, xb)
    ha, hb = g.h(xa), g.h(xb)
    dx = xb - xa
    with np.errstate(divide="ignore", invalid="ignore"):
        m1 = (Mb - Ma) / dx
        c1 = (hb - ha) / dx
        tstar = (m1 * ha - 2.0 * c1 * Ma) / (c1 * m1)
    ok = np.isfinite(tstar) & (dx > 0) & (tstar > 0) & (tstar < dx)
    cands.append(xa[ok] + tstar[ok])
    xc = np.concatenate(cands)
    sig = np.abs(stress_top(case, xc))
    order = np.argsort(xc, kind="stable")
    xc, sig = xc[order], sig[order]
    k = int(np.argmax(sig))
    return float(sig[k]), float(xc[k])


def moment_extremum(case: BeamCase) -> tuple[float, float]:
    """Exact max |M| (M is piecewise linear -> extremum at a breakpoint)."""
    bps = case_breakpoints(case)
    m = np.abs(bending_moment(case, bps))
    k = int(np.argmax(m))
    return float(m[k]), float(bps[k])


# --------------------------------------------------------------------------- public API
def solve_forward(
    case: BeamCase,
    x_eval: np.ndarray | None = None,
    method: str = "fast",
    n_base: int = 400,
    n_gauss: int | None = None,
) -> BeamResponse:
    """Full response on ``x_eval`` [m] (default: 101-point grid) plus exact extrema."""
    g, E = case.geometry, case.material.E
    if x_eval is None:
        x_eval = field_grid(g.L, 101)
    x_eval = _check_x_eval(case, x_eval)

    if method == "fast":
        theta, w, nodes, _, w_nodes = integrate_fast(case, x_eval, n_base=n_base, n_gauss=n_gauss or 3)
        k = int(np.argmax(np.abs(w_nodes)))
        w_max, w_max_x = float(abs(w_nodes[k])), float(nodes[k])
    elif method == "reference":
        theta, w = integrate_reference(case, x_eval, n_gauss=n_gauss or 24)
        dense = np.unique(np.concatenate((field_grid(g.L, 201), case_breakpoints(case))))
        _, w_dense = integrate_reference(case, dense, n_gauss=n_gauss or 24)
        k = int(np.argmax(np.abs(w_dense)))
        w_max, w_max_x = float(abs(w_dense[k])), float(dense[k])
    else:
        raise ValueError(f"unknown method {method!r}; use 'fast' or 'reference'")

    M = bending_moment(case, x_eval)
    I = g.I(x_eval)  # noqa: E741
    sigma = 6.0 * M / (g.b * g.h(x_eval) ** 2)
    s_max, s_max_x = sigma_extremum(case)
    m_max, m_max_x = moment_extremum(case)
    return BeamResponse(
        x=x_eval,
        h=g.h(x_eval),
        I=I,
        M=M,
        V=shear_force(case, x_eval),
        kappa=M / (E * I),
        theta=theta,
        w=w,
        sigma_top=sigma,
        eps_top=sigma / E,
        sigma_max=s_max,
        sigma_max_x=s_max_x,
        w_max=w_max,
        w_max_x=w_max_x,
        M_max=m_max,
        M_max_x=m_max_x,
        reaction_force=float(case.load_F.sum()) if case.K else 0.0,
        reaction_moment=float(np.sum(case.load_F * case.load_x)) if case.K else 0.0,
        method=method,
        beam_length=g.L,
    )


def sensor_values(case: BeamCase, xi: np.ndarray, method: str = "fast", n_base: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """Clean deflection w [m] and top strain eps [-] at dimensionless positions ``xi``."""
    xi = np.asarray(xi, dtype=float).reshape(-1)
    x = xi * case.geometry.L
    if method == "fast":
        _, w, *_ = integrate_fast(case, x, n_base=n_base)
    elif method == "reference":
        _, w = integrate_reference(case, x)
    else:
        raise ValueError(f"unknown method {method!r}")
    eps = stress_top(case, x) / case.material.E
    return w, eps


def predict_sensors(case: BeamCase, layout: SensorLayout, method: str = "fast") -> SensorObservation:
    """Noise-free sensor readings for ``layout`` (all channels that exist are available)."""
    w, eps = sensor_values(case, layout.xi, method=method)
    return SensorObservation(layout=layout, w=w, eps=eps, mask_w=layout.has_w.copy(), mask_eps=layout.has_eps.copy())


def physical_limit_violations(
    case: BeamCase, response: BeamResponse, filters: dict[str, Any] | None = None
) -> list[str]:
    """Reasons why a case violates the project's (conservative, non-normative) filters."""
    f = {**DEFAULT_FILTERS, **(filters or {})}
    g = case.geometry
    reasons: list[str] = []
    if slenderness(g) < f["min_slenderness"]:
        reasons.append("slenderness")
    if taper_ratio(g) > f["max_taper_ratio"]:
        reasons.append("taper_ratio")
    fy = case.material.fy
    if not np.isnan(fy) and response.sigma_max > f["max_stress_ratio"] * fy:
        reasons.append("stress")
    if response.w_max / g.L > f["max_deflection_ratio"]:
        reasons.append("deflection")
    return reasons


def check_physical_limits(case: BeamCase, response: BeamResponse, filters: dict[str, Any] | None = None) -> bool:
    """True if the case satisfies all project filters (plan 2.3)."""
    return not physical_limit_violations(case, response, filters)
