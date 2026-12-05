"""Continuous physical fit (plan stage 5B, the main classical benchmark B2).

For every candidate K the forces and positions are fitted with ``scipy.optimize.least_squares`` in the
stick-breaking parametrisation of :mod:`beam_project.inverse.parametrization` (positions stay ordered,
spaced and inside the domain). Starts are deterministic (a fixed seed per K, never the truth) plus the
stage-5A grid solution reduced to its K heaviest loads. Every start has the same evaluation limit
``max_nfev``; a start that reaches it is not converged and is not used.

K is chosen by a penalised misfit, ``RSS_K + penalty * K * sigma^2`` (RSS of the noise-scaled channels):

* ``rule="known"``: ``sigma = max(noise_level, noise_floor)``; the floor is the numerical scale for
  noise-free data (plan, stage 5B);
* ``rule="estimated"``: ``sigma^2`` is estimated from the residual of the largest fitted K,
  ``RSS_Kmax / (n - 2 Kmax)``, so the noise level does not have to be known (like the ANN).

The penalty, the rule and the limits were chosen on the validation split before opening the test
(``reports/classical_inverse``, DECISIONS.md D-028). ``K=...`` gives the separate oracle experiment.
"""
import time

import numpy as np

from beam_project.physics.identifiability import fit_configuration, random_starts
from beam_project.physics.sensors import active_vector
from beam_project.schemas import BeamCase, InversePrediction

START_SEED = 42
# tuned on the validation split (reports/classical_inverse, D-028)
DEFAULTS = dict(n_starts=5, max_nfev=200, rule="known", penalty=8.0, noise_floor=1e-3)


def start_points(K, domain, n_starts, grid=None, seed=START_SEED):
    """Deterministic starts for K loads and their labels; the 5A solution is the last one."""
    starts = random_starts(np.random.default_rng([seed, K]), K, n_starts, domain=domain)
    labels = ["deterministic"] * len(starts)
    if grid is not None and grid.K >= K:
        keep = np.sort(np.argsort(-grid.F, kind="stable")[:K])
        starts.append((grid.F[keep], grid.xi[keep]))
        labels.append("grid")
    return starts, labels


def fit_candidates(geometry, material, obs, scales, domain, grid=None, K_values=None, n_starts=None,
                   max_nfev=None, seed=START_SEED):
    """Best converged fit for every K. Returns ``{K: dict(best, fits, rss, time_s, nfev, n_converged)}``;
    ``best`` is None when no start converged (all fits are kept for the report)."""
    n_starts = DEFAULTS["n_starts"] if n_starts is None else n_starts
    max_nfev = DEFAULTS["max_nfev"] if max_nfev is None else max_nfev
    template = BeamCase(geometry, material)
    y = active_vector(obs, scales.s_w, scales.s_eps)
    out = {}
    for K in (domain["K"] if K_values is None else K_values):
        if len(y) < 2 * K:
            continue
        start = time.perf_counter()
        starts, labels = start_points(K, domain, n_starts, grid, seed)
        fits = fit_configuration(template, y, obs.layout, obs.mask_w, obs.mask_eps, scales, K, starts,
                                 max_nfev=max_nfev, domain=domain)
        for fit, label in zip(fits, labels):
            fit["start"] = label
        valid = [f for f in fits if f["success"] and np.isfinite(f["rms"])]
        best = min(valid, key=lambda f: f["rms"]) if valid else None
        out[K] = dict(best=best, fits=fits, rss=len(y) * best["rms"]**2 if best else np.inf,
                      time_s=time.perf_counter() - start, nfev=sum(f["nfev"] for f in fits),
                      n_converged=len(valid))
    return out


def select_K(candidates, n_obs, rule=None, penalty=None, noise_level=None, noise_floor=None):
    """K minimising ``RSS_K + penalty * K * sigma^2`` over converged candidates (None if there are none)."""
    rule = DEFAULTS["rule"] if rule is None else rule
    penalty = DEFAULTS["penalty"] if penalty is None else penalty
    floor = DEFAULTS["noise_floor"] if noise_floor is None else noise_floor
    usable = {K: c for K, c in candidates.items() if c["best"] is not None}
    if not usable:
        return None
    if rule == "known" and noise_level is not None:
        sigma2 = max(noise_level, floor)**2
    elif rule in ("known", "estimated"):
        top = max(usable)
        sigma2 = max(usable[top]["rss"] / max(n_obs - 2 * top, 1), floor**2)
    else:
        raise ValueError(f"unknown K selection rule {rule!r}")
    return min(usable, key=lambda K: usable[K]["rss"] + penalty * K * sigma2)


def continuous_fit(geometry, material, obs, scales, domain, noise_level=None, grid=None, K=None, **options):
    """Stage-5B prediction. ``noise_level=None`` switches to the estimated-noise rule; ``K`` fixes the
    number of loads (oracle experiment only). ``options``: n_starts, max_nfev, rule, penalty, noise_floor."""
    p = {**DEFAULTS, **options}
    start = time.perf_counter()
    candidates = fit_candidates(geometry, material, obs, scales, domain, grid, None if K is None else [K],
                                p["n_starts"], p["max_nfev"])
    n_obs = int(obs.mask_w.sum() + obs.mask_eps.sum())
    chosen = select_K(candidates, n_obs, p["rule"], p["penalty"], noise_level, p["noise_floor"])
    if chosen is None:
        raise ValueError("Za mało pomiarów lub solver nie uzyskał zbieżnego rozwiązania.")
    elapsed = time.perf_counter() - start
    info = dict(params=p, nfev=sum(c["nfev"] for c in candidates.values()),
                rss={k: c["rss"] for k, c in candidates.items()},
                converged_starts={k: c["n_converged"] for k, c in candidates.items()})

    def prediction(k):
        best = candidates[k]["best"]
        return InversePrediction("Dopasowanie ciągłe" if K is None else f"Dopasowanie ciągłe (K={K})", k,
                                 best["F"], best["xi"], residual=best["rms"], time_s=elapsed, extra=info)

    pred = prediction(chosen)
    pred.alternatives = [prediction(k) for k in sorted(candidates) if k != chosen and candidates[k]["best"]]
    return pred
