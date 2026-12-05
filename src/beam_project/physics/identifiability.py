"""Local and global identifiability tools (plan stage 3).

Dimensionless setting (DECISIONS.md D-016):
* parameters  p = [F_1/F_ref, ..., F_K/F_ref, xi_1, ..., xi_K]  (F_ref = 250 N);
* observations y = [w/s_w (active w channels), eps/s_eps (active eps channels)] with the
  global RMS noise scales of :mod:`beam_project.data.noise`.
With noise level r every channel of y has std r, so for an alternative configuration
the norm d = ||y_alt - y||_2 / r is its Mahalanobis distance from the clean observation;
d < 1 means indistinguishable at that noise level (``rms * sqrt(n_channels)`` = ||.||_2). Full local Jacobian rank does NOT prove global uniqueness (plan stage 3).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import least_squares

from beam_project.data.noise import NoiseScales
from beam_project.inverse.parametrization import F_HI, F_LO, XI_HI, XI_LO, XI_SPACING, v_from_xi, xi_from_v
from beam_project.physics.forward import integrate_fast, stress_top
from beam_project.schemas import BeamCase, SensorLayout

F_REF = 250.0
_N_BASE_FIT = 120  # fast-solver base grid used inside fits (rel. error ~1e-10, see report)


def scaled_sensor_vector(case: BeamCase, layout: SensorLayout, mask_w: np.ndarray, mask_eps: np.ndarray,
                         scales: NoiseScales, n_base: int = _N_BASE_FIT) -> np.ndarray:
    x = layout.xi * case.geometry.L
    _, w, *_ = integrate_fast(case, x, n_base=n_base)
    eps = stress_top(case, x) / case.material.E
    return np.concatenate((w[mask_w] / scales.s_w, eps[mask_eps] / scales.s_eps))


def sensitivity_jacobian(case: BeamCase, layout: SensorLayout, scales: NoiseScales, F_ref: float = F_REF,
                         step: float = 1e-6, mask_w: np.ndarray | None = None,
                         mask_eps: np.ndarray | None = None) -> np.ndarray:
    """Central finite-difference Jacobian dy/dp, shape (n_active_channels, 2K)."""
    mw = layout.has_w if mask_w is None else np.asarray(mask_w, bool)
    me = layout.has_eps if mask_eps is None else np.asarray(mask_eps, bool)
    F0, xi0 = case.load_F, case.load_xi
    p0 = np.r_[F0 / F_ref, xi0]
    K = case.K
    cols = []
    for j in range(2 * K):
        dp = np.zeros_like(p0)
        dp[j] = step
        ys = []
        for sgn in (+1, -1):
            p = p0 + sgn * dp
            c = case.with_loads(p[:K] * F_ref, p[K:])
            ys.append(scaled_sensor_vector(c, layout, mw, me, scales))
        cols.append((ys[0] - ys[1]) / (2 * step))
    return np.column_stack(cols)


def jacobian_summary(J: np.ndarray, rtol: float = 1e-8) -> dict[str, Any]:
    """Singular values, numerical rank (s_i > rtol * s_max) and condition number."""
    s = np.linalg.svd(J, compute_uv=False)
    n_par = J.shape[1]
    rank = int(np.sum(s > rtol * s[0])) if s.size and s[0] > 0 else 0
    full = rank == n_par
    smin = float(s[-1]) if s.size == n_par else 0.0
    return {
        "singular_values": s.tolist(),
        "rank": rank,
        "n_params": n_par,
        "n_obs": J.shape[0],
        "full_rank": full,
        "sigma_min": smin,
        "cond": float(s[0] / smin) if full and smin > 0 else float("inf"),
    }


def _bounds(domain, F_lo):
    domain = domain or {}
    low, high = domain.get("F", (F_LO, F_HI))
    low = low if F_lo is None else max(low, F_lo)
    if low >= high:
        raise ValueError("the force interval for fitting must have positive width")
    positions = (*domain.get("load_xi", (XI_LO, XI_HI)), domain.get("min_load_spacing_xi", XI_SPACING))
    return low, high, positions


def fit_configuration(
    template: BeamCase,
    y_target: np.ndarray,
    layout: SensorLayout,
    mask_w: np.ndarray,
    mask_eps: np.ndarray,
    scales: NoiseScales,
    K: int,
    starts: list[tuple[np.ndarray, np.ndarray]],
    max_nfev: int = 300,
    F_lo: float | None = None,
    domain: dict | None = None,
) -> list[dict[str, Any]]:
    """Bounded least-squares fit of K loads (inside the domain) from each start (F, xi).

    Returns one dict per start: F, xi, rms (RMS scaled misfit), nfev, njev, status (of
    ``least_squares``; 0 = evaluation limit reached), success.
    This is a light-weight fitter for identifiability analysis; the benchmark solver B2
    is planned for stage 5.
    """
    low, high, positions = _bounds(domain, F_lo)
    lb = np.r_[np.full(K, low / F_REF), np.zeros(K)]
    ub = np.r_[np.full(K, high / F_REF), np.ones(K)]

    def resid(q):
        F, xi = q[:K] * F_REF, xi_from_v(q[K:], *positions)
        return scaled_sensor_vector(template.with_loads(F, xi), layout, mask_w, mask_eps, scales) - y_target

    out = []
    for F0, xi0 in starts:
        q0 = np.clip(np.r_[np.asarray(F0) / F_REF, v_from_xi(xi0, *positions)], lb, ub)
        r = least_squares(resid, q0, bounds=(lb, ub), x_scale="jac", max_nfev=max_nfev, xtol=1e-12, ftol=1e-12)
        F, xi = r.x[:K] * F_REF, xi_from_v(r.x[K:], *positions)
        out.append({"F": F, "xi": xi, "rms": float(np.sqrt(np.mean(r.fun**2))), "nfev": int(r.nfev),
                    "njev": int(r.njev or 0), "status": int(r.status), "success": bool(r.success)})
    return out


def random_starts(rng: np.random.Generator, K: int, n: int, F_lo: float | None = None,
                  domain: dict | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    low, high, (lo, hi, spacing) = _bounds(domain, F_lo)
    starts = []
    for _ in range(n):
        S = hi - lo - (K - 1) * spacing
        xi = lo + np.sort(rng.uniform(0, S, size=K)) + spacing * np.arange(K)
        starts.append((rng.uniform(low, high, size=K), xi))
    return starts


def config_distance(F_a, xi_a, F_b, xi_b) -> tuple[float, float]:
    """(max |dxi|, max |dF|) for equal-size, position-sorted configurations; inf otherwise."""
    if len(xi_a) != len(xi_b):
        return float("inf"), float("inf")
    return float(np.max(np.abs(np.asarray(xi_a) - xi_b))), float(np.max(np.abs(np.asarray(F_a) - F_b)))


def find_alternative(
    case: BeamCase,
    layout: SensorLayout,
    scales: NoiseScales,
    K_alt: int,
    rng: np.random.Generator,
    n_starts: int = 8,
    min_xi_diff: float = 0.05,
    min_F_diff: float = 15.0,
    F_lo: float | None = None,
    domain: dict | None = None,
) -> dict[str, Any] | None:
    """Best-fitting configuration with ``K_alt`` loads that is DIFFERENT from the truth
    (different K, or same K but some position differs by > min_xi_diff or some force by
    > min_F_diff). Uses the clean observation of ``case``. None if every start converges
    back to the truth. ``F_lo`` > 10 N restricts the alternative to 'significant' loads
    (excludes the trivial "add a 10 N load somewhere" alternatives)."""
    mw, me = layout.has_w, layout.has_eps
    y = scaled_sensor_vector(case, layout, mw, me, scales)
    starts = random_starts(rng, K_alt, n_starts, F_lo, domain)
    fits = fit_configuration(case, y, layout, mw, me, scales, K_alt, starts, F_lo=F_lo, domain=domain)
    best = None
    for f in fits:
        dxi, dF = config_distance(f["F"], f["xi"], case.load_F, case.load_xi)
        if K_alt == case.K and dxi <= min_xi_diff and dF <= min_F_diff:
            continue
        if best is None or f["rms"] < best["rms"]:
            best = {**f, "dxi": dxi, "dF": dF}
    return best
