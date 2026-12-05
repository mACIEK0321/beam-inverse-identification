"""Grid inverse method (plan stage 5A): nonnegative fit on a grid of candidate load positions.

The sensor response is linear in the load values, so for a fixed geometry the columns of the
influence matrix ``A`` are the scaled responses to a unit load at every grid position. Rows of missing
channels are dropped; the remaining rows are scaled by the training noise scales ``s_w`` / ``s_eps``
(``W`` of the plan), so every row has the same noise standard deviation.

    f = argmin_{f >= 0} ||A f - y||^2 + lam * sum(f / F_ref)

``lam = 0`` is plain NNLS; ``lam > 0`` (L1, sparser) is solved by coordinate descent with a
positivity constraint (scikit-learn ``Lasso(positive=True)``; ``nnls`` cannot add an L1 term).
Postprocessing groups neighbouring active grid points, merges groups closer than ``merge_distance``,
drops groups lighter than ``rel_threshold`` of the heaviest, keeps at most ``max_loads`` heaviest
groups and refits their values with bounds of the load domain. Defaults were tuned on the validation
split (``reports/classical_inverse``, DECISIONS.md D-028).
"""
import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import lsq_linear, nnls

from beam_project.physics.forward import sensor_values
from beam_project.physics.sensors import active_vector
from beam_project.schemas import BeamCase, InversePrediction

F_REF = 250.0
# tuned on the validation split, noise levels 0-10 % (reports/classical_inverse, D-028)
DEFAULTS = dict(n_grid=81, lam=0.0, rel_threshold=0.1, merge_distance=0.12, max_loads=3)


@dataclass
class InfluenceMatrix:
    """Unit-load responses on all candidate sensor positions for one geometry (the reusable cache)."""

    grid: np.ndarray       # (n_grid,) load positions xi
    w: np.ndarray          # (n_positions, n_grid) deflection [m] per 1 N
    eps: np.ndarray        # (n_positions, n_grid) top strain [-] per 1 N
    build_time_s: float

    @classmethod
    def build(cls, template, sensor_xi, grid):
        start = time.perf_counter()
        grid = np.asarray(grid, dtype=float)
        columns = [sensor_values(template.with_loads([1.0], [x]), sensor_xi) for x in grid]
        w = np.column_stack([c[0] for c in columns])
        eps = np.column_stack([c[1] for c in columns])
        return cls(grid, w, eps, time.perf_counter() - start)

    def rows(self, obs, scales):
        """Scaled matrix for the available channels, one column per grid point, per F_REF of load."""
        return F_REF * np.vstack((self.w[obs.mask_w] / scales.s_w, self.eps[obs.mask_eps] / scales.s_eps))


def load_grid(domain, n_grid):
    return np.linspace(*domain["load_xi"], int(n_grid))


def solve_weights(A, y, lam=0.0):
    """Nonnegative load weights in units of F_REF; returns (weights, iterations)."""
    if lam <= 0:
        try:
            weights, _ = nnls(A, y, maxiter=10 * A.shape[1])
            return weights, 0
        except RuntimeError:
            fit = lsq_linear(A, y, bounds=(0, np.inf))
            return fit.x, int(fit.nit)
    import warnings

    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import Lasso

    # sklearn minimises ||y - A u||^2 / (2 n) + alpha ||u||_1, i.e. alpha = lam / (2 n)
    model = Lasso(alpha=lam / (2 * len(y)), fit_intercept=False, positive=True, max_iter=20000, tol=1e-8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(A, y)
    return model.coef_.copy(), int(model.n_iter_)


def group_loads(weights, grid, rel_threshold, merge_distance, max_loads):
    """Resultant loads (mass [F_REF], position xi) from grid weights, at most ``max_loads``."""
    weights = np.asarray(weights, dtype=float)
    if weights.max(initial=0) <= 0:
        return []
    active = np.flatnonzero(weights > 1e-9 * weights.max())
    runs = np.split(active, np.flatnonzero(np.diff(active) > 1) + 1)
    groups = [[float(weights[r].sum()), float(np.average(grid[r], weights=weights[r]))] for r in runs]
    merged = True
    while merged and len(groups) > 1:
        merged = False
        gaps = np.diff([x for _, x in groups])
        j = int(np.argmin(gaps))
        if gaps[j] < merge_distance:
            (m1, x1), (m2, x2) = groups[j], groups[j + 1]
            groups[j:j + 2] = [[m1 + m2, (m1 * x1 + m2 * x2) / (m1 + m2)]]
            merged = True
    heaviest = max(m for m, _ in groups)
    groups = [g for g in groups if g[0] >= rel_threshold * heaviest]
    groups = sorted(groups, reverse=True)[:max_loads]
    return sorted(groups, key=lambda g: g[1])


def refit_values(template, sensor_xi, obs, scales, positions, domain):
    """Values of loads at fixed positions, bounded by the load domain (scaled least squares)."""
    columns = []
    for x in positions:
        w, eps = sensor_values(template.with_loads([1.0], [x]), sensor_xi)
        columns.append(np.r_[w[obs.mask_w] / scales.s_w, eps[obs.mask_eps] / scales.s_eps])
    y = active_vector(obs, scales.s_w, scales.s_eps)
    fit = lsq_linear(np.column_stack(columns), y, bounds=domain["F"])
    return fit.x, fit.fun, bool(fit.success)


def grid_fit(geometry, material, obs, scales, domain, n_grid=None, lam=None, rel_threshold=None,
             merge_distance=None, max_loads=None, influence=None):
    """Stage-5A prediction from one observation. ``influence`` reuses a cached matrix for this geometry
    (built if missing; ``extra['influence']`` returns it)."""
    p = dict(DEFAULTS)
    p.update({k: v for k, v in dict(n_grid=n_grid, lam=lam, rel_threshold=rel_threshold,
                                     merge_distance=merge_distance, max_loads=max_loads).items() if v is not None})
    start = time.perf_counter()
    template = BeamCase(geometry, material)
    y = active_vector(obs, scales.s_w, scales.s_eps)
    if not len(y):
        raise ValueError("missing observations")
    grid = load_grid(domain, p["n_grid"])
    if influence is None or len(influence.grid) != len(grid) or not np.allclose(influence.grid, grid):
        influence = InfluenceMatrix.build(template, obs.layout.xi, grid)
    weights, iterations = solve_weights(influence.rows(obs, scales), y, p["lam"])
    groups = group_loads(weights, grid, p["rel_threshold"], p["merge_distance"], p["max_loads"])
    if not groups:
        raise ValueError("Brak dodatniego rozwiązania na siatce.")
    positions = np.array([x for _, x in groups])
    values, residual, success = refit_values(template, obs.layout.xi, obs, scales, positions, domain)
    name = "Siatka NNLS" if p["lam"] <= 0 else "Siatka L1"
    return InversePrediction(name, len(positions), values, positions, converged=success,
                             residual=float(np.sqrt(np.mean(residual**2))), time_s=time.perf_counter() - start,
                             extra=dict(params=p, iterations=iterations, n_active=int(np.sum(weights > 0)),
                                        influence=influence))
