"""Measurement noise, availability masks and sensor failures (plan stage 3).

Noise model (plan stage 3, DECISIONS.md D-013):
    std_type = r * s_type,  r in {0, 0.01, 0.05, 0.10}
where ``s_type`` is the GLOBAL RMS of the clean readings of that channel type (w or eps)
over ALL training cases and ALL 12 candidate positions. It is NOT a percentage of each
individual reading. Scales must be computed from the training split only
(:func:`compute_noise_scales`) and stored with the dataset.

Reproducibility: the Gaussian draw always covers all 2 x 12 channels in a fixed order
(w then eps) BEFORE masking, so a given ``rng`` state yields identical noise on a given
channel for every layout - layouts can be compared on paired noise realisations.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from beam_project.schemas import SensorLayout, SensorObservation


@dataclass(frozen=True)
class NoiseScales:
    s_w: float    # [m]  global RMS of clean deflections
    s_eps: float  # [-]  global RMS of clean strains
    source: str = "train"
    n_cases: int = 0

    def __post_init__(self) -> None:
        for name in ("s_w", "s_eps"):
            v = float(getattr(self, name))
            if not np.isfinite(v) or v <= 0:
                raise ValueError(f"{name} must be positive, got {v}")

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "NoiseScales":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def compute_noise_scales(w_clean: np.ndarray, eps_clean: np.ndarray, source: str = "train") -> NoiseScales:
    """Global RMS over all cases and all candidate positions. Inputs: (n_cases, 12)."""
    w_clean = np.asarray(w_clean, dtype=float)
    eps_clean = np.asarray(eps_clean, dtype=float)
    if w_clean.ndim != 2 or w_clean.shape != eps_clean.shape:
        raise ValueError("w_clean and eps_clean must be 2-D arrays of equal shape (n_cases, n_positions)")
    if not (np.all(np.isfinite(w_clean)) and np.all(np.isfinite(eps_clean))):
        raise ValueError("clean readings must be finite")
    return NoiseScales(
        s_w=float(np.sqrt(np.mean(w_clean**2))),
        s_eps=float(np.sqrt(np.mean(eps_clean**2))),
        source=source,
        n_cases=int(w_clean.shape[0]),
    )


def add_noise(
    w_clean: np.ndarray, eps_clean: np.ndarray, level: float, scales: NoiseScales, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Additive Gaussian noise with std = level * s_type for every channel (no masking)."""
    if level < 0:
        raise ValueError("noise level must be >= 0")
    w_clean = np.asarray(w_clean, dtype=float)
    eps_clean = np.asarray(eps_clean, dtype=float)
    z = rng.standard_normal((2,) + w_clean.shape)  # fixed-size draw (see module docstring)
    return w_clean + level * scales.s_w * z[0], eps_clean + level * scales.s_eps * z[1]


def sample_failures(
    mask_w: np.ndarray,
    mask_eps: np.ndarray,
    rng: np.random.Generator,
    n_fail: int = 0,
    p_missing: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove available channels: ``n_fail`` channels chosen uniformly among the active ones,
    and then each remaining active channel independently with probability ``p_missing``.
    At least one channel is always kept."""
    mw, me = np.array(mask_w, dtype=bool), np.array(mask_eps, dtype=bool)
    flat = np.concatenate((mw, me))
    active = np.flatnonzero(flat)
    if n_fail > 0 and active.size > 1:
        k = min(int(n_fail), active.size - 1)
        flat[rng.choice(active, size=k, replace=False)] = False
    if p_missing > 0:
        active = np.flatnonzero(flat)
        drop = active[rng.random(active.size) < p_missing]
        if drop.size >= active.size:  # keep at least one channel
            drop = drop[:-1]
        flat[drop] = False
    n = mw.size
    return flat[:n], flat[n:]


def make_observation(
    w_clean: np.ndarray,
    eps_clean: np.ndarray,
    layout: SensorLayout,
    level: float,
    scales: NoiseScales,
    rng: np.random.Generator,
    n_fail: int = 0,
    p_missing: float = 0.0,
    noise_seed: int | None = None,
) -> SensorObservation:
    """Noisy, masked observation for ``layout`` from clean readings at ``layout.xi``."""
    w, eps = add_noise(w_clean, eps_clean, level, scales, rng)
    mw, me = sample_failures(layout.has_w, layout.has_eps, rng, n_fail=n_fail, p_missing=p_missing)
    return SensorObservation(layout=layout, w=w, eps=eps, mask_w=mw, mask_eps=me,
                             noise_level=float(level), noise_seed=noise_seed)
