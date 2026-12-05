"""Virtual sensors (plan stage 3).

Representation (DECISIONS.md D-012): every observation in the project lives on the FULL
set of 12 candidate positions. A layout (S3/S5/S8/S12) and the channel choice
("w", "eps" or both) only switch the ``has_w`` / ``has_eps`` flags. This gives the
fixed 54-feature ML input (6 geometry/material + 12 w + 12 eps + 12 + 12 masks) and lets
the classical solvers simply drop rows whose mask is 0.

Channels:
* ``w``   - transverse deflection [m], positive down;
* ``eps`` - longitudinal strain of the TOP surface [-] (strain gauge), = sigma_top / E.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np

from beam_project.physics.forward import predict_sensors, sensor_values
from beam_project.schemas import BeamCase, SensorLayout, SensorObservation

CANDIDATE_XI = np.array([0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.98])
LAYOUTS: dict[str, list[float]] = {
    "S3": [0.20, 0.50, 0.90],
    "S5": [0.10, 0.20, 0.50, 0.70, 0.90],
    "S8": [0.10, 0.20, 0.30, 0.50, 0.60, 0.70, 0.90, 0.98],
    "S12": CANDIDATE_XI.tolist(),
}
CHANNEL_SETS: dict[str, tuple[str, ...]] = {"w": ("w",), "eps": ("eps",), "both": ("w", "eps")}


def _positions_mask(candidate: np.ndarray, positions: Sequence[float]) -> np.ndarray:
    positions = np.asarray(positions, dtype=float)
    idx = np.array([int(np.argmin(np.abs(candidate - p))) for p in positions], dtype=int)
    if positions.size and np.max(np.abs(candidate[idx] - positions)) > 1e-9:
        raise ValueError(f"positions {positions} are not all candidate positions {candidate}")
    m = np.zeros(candidate.size, dtype=bool)
    m[idx] = True
    return m


def make_layout(
    name: str = "S8",
    channels: Iterable[str] | str = ("w", "eps"),
    candidate_xi: Sequence[float] | None = None,
    layouts: dict[str, Sequence[float]] | None = None,
) -> SensorLayout:
    """Layout on the 12 candidate positions. ``channels``: iterable of 'w'/'eps' or a key of
    CHANNEL_SETS ('w', 'eps', 'both'). The layout_id is e.g. ``'S8_both'``."""
    cand = np.asarray(candidate_xi if candidate_xi is not None else CANDIDATE_XI, dtype=float)
    lays = layouts if layouts is not None else LAYOUTS
    if name not in lays:
        raise KeyError(f"unknown layout {name!r}; available: {sorted(lays)}")
    if isinstance(channels, str):
        channels = CHANNEL_SETS[channels]
    channels = tuple(channels)
    bad = set(channels) - {"w", "eps"}
    if bad or not channels:
        raise ValueError(f"channels must be a non-empty subset of {{'w','eps'}}, got {channels}")
    pos = _positions_mask(cand, lays[name])
    tag = "both" if set(channels) == {"w", "eps"} else channels[0]
    return SensorLayout(xi=cand, has_w=pos & ("w" in channels), has_eps=pos & ("eps" in channels),
                        layout_id=f"{name}_{tag}")


def layout_from_config(cfg: dict[str, Any], name: str | None = None, channels: Iterable[str] | str | None = None) -> SensorLayout:
    s = cfg["sensors"]
    return make_layout(
        name or s["base_layout"],
        channels if channels is not None else s["base_channels"],
        candidate_xi=s["candidate_xi"],
        layouts=s["layouts"],
    )


def layout_without_positions(layout: SensorLayout, drop_xi: Sequence[float]) -> SensorLayout:
    """Same layout with all channels at the given positions removed (experiment E08)."""
    drop = _positions_mask(layout.xi, drop_xi)
    return SensorLayout(layout.xi, layout.has_w & ~drop, layout.has_eps & ~drop, layout_id=f"{layout.layout_id}_minus{int(drop.sum())}")


def clean_observation(case: BeamCase, layout: SensorLayout, method: str = "fast") -> SensorObservation:
    """Ideal (noise-free) readings directly from the forward solver."""
    return predict_sensors(case, layout, method=method)


def clean_all_candidates(case: BeamCase, candidate_xi: Sequence[float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Clean w and eps at all 12 candidate positions (what the dataset stores)."""
    cand = np.asarray(candidate_xi if candidate_xi is not None else CANDIDATE_XI, dtype=float)
    return sensor_values(case, cand)


def active_vector(obs: SensorObservation, s_w: float, s_eps: float) -> np.ndarray:
    """Stack the AVAILABLE channels into one dimensionless vector [w/s_w ..., eps/s_eps ...]
    (order: all w first, then all eps, each by ascending position). Used by the classical
    inverse solvers and the identifiability analysis."""
    return np.concatenate((obs.w[obs.mask_w] / s_w, obs.eps[obs.mask_eps] / s_eps))


def model_vector(case: BeamCase, layout: SensorLayout, mask_w: np.ndarray, mask_eps: np.ndarray,
                 s_w: float, s_eps: float) -> np.ndarray:
    """Noise-free prediction in the same stacked/scaled format as :func:`active_vector`."""
    w, eps = sensor_values(case, layout.xi)
    return np.concatenate((w[mask_w] / s_w, eps[mask_eps] / s_eps))
