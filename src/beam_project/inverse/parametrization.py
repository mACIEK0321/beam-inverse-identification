"""Constraint-respecting parametrisation of load positions (DECISIONS.md D-014).

Domain: ``lo <= xi_1``, ``xi_K <= hi``, ``xi_{i+1} - xi_i >= d``.
Free length ``S = hi - lo - (K - 1) d`` (must be >= 0).

Stick-breaking with ``v in [0, 1]^K`` (box bounds -> usable directly with
``scipy.optimize.least_squares(bounds=...)``):

    remaining_i = prod_{j<=i} (1 - v_j)
    xi_i = lo + S (1 - remaining_i) + (i - 1) d

Every v in the box maps to a valid, ordered configuration and every valid configuration
has a preimage, so a solver can never leave the domain. The position head of the network uses the
same stick-breaking form (``models/load_identifier.py``, D-031); :func:`xi_from_shares` is the
equivalent softmax form from the plan (K + 1 shares).
"""

from __future__ import annotations

import numpy as np

XI_LO, XI_HI, XI_SPACING = 0.15, 0.95, 0.12
F_LO, F_HI = 10.0, 250.0


def free_length(K: int, lo: float = XI_LO, hi: float = XI_HI, d: float = XI_SPACING) -> float:
    S = hi - lo - (K - 1) * d
    if S < -1e-12:
        raise ValueError(f"K={K} loads with spacing {d} do not fit in [{lo}, {hi}]")
    return max(S, 0.0)


def xi_from_v(v: np.ndarray, lo: float = XI_LO, hi: float = XI_HI, d: float = XI_SPACING) -> np.ndarray:
    v = np.clip(np.asarray(v, dtype=float), 0.0, 1.0)
    K = v.size
    S = free_length(K, lo, hi, d)
    remaining = np.cumprod(1.0 - v)
    return lo + S * (1.0 - remaining) + d * np.arange(K)


def v_from_xi(xi: np.ndarray, lo: float = XI_LO, hi: float = XI_HI, d: float = XI_SPACING) -> np.ndarray:
    """Inverse map (for valid xi); used to start a solver from a given configuration."""
    xi = np.sort(np.asarray(xi, dtype=float))
    K = xi.size
    S = free_length(K, lo, hi, d)
    if S == 0:
        return np.zeros(K)
    used = np.clip((xi - lo - d * np.arange(K)) / S, 0.0, 1.0)  # = 1 - remaining_i (non-decreasing)
    remaining = 1.0 - used
    prev = np.r_[1.0, remaining[:-1]]
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(prev > 0, 1.0 - remaining / prev, 0.0)
    return np.clip(v, 0.0, 1.0)


def xi_from_shares(shares: np.ndarray, lo: float = XI_LO, hi: float = XI_HI, d: float = XI_SPACING) -> np.ndarray:
    """Plan stage-7 form: ``shares`` (..., K + 1) positive and summing to 1 (softmax output);
    xi_i = lo + S * cumsum(shares)[i - 1] + (i - 1) d. Works on batched numpy arrays."""
    shares = np.asarray(shares, dtype=float)
    K = shares.shape[-1] - 1
    S = free_length(K, lo, hi, d)
    return lo + S * np.cumsum(shares, axis=-1)[..., :K] + d * np.arange(K)


def is_valid_configuration(xi: np.ndarray, lo: float = XI_LO, hi: float = XI_HI, d: float = XI_SPACING,
                           tol: float = 1e-9) -> bool:
    xi = np.asarray(xi, dtype=float)
    if xi.size == 0:
        return False
    ok = xi.min() >= lo - tol and xi.max() <= hi + tol
    return bool(ok and (xi.size == 1 or np.min(np.diff(xi)) >= d - tol))
