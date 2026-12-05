"""Shared data contracts (plan stage 0).

Conventions (see DECISIONS.md, D-004 .. D-007):

* Everything is SI inside the code: m, N, Pa, strain [-].
* Positive force and positive deflection point DOWN. Positive bending moment = tension
  of the TOP surface (cantilever under downward loads -> M >= 0, sigma_top >= 0).
* A load position is stored as an absolute coordinate ``x`` [m] measured from the clamp
  (x = 0). The dimensionless position is ``xi = x / L``.
* Loads inside a :class:`BeamCase` are always sorted by ascending position.
* Missing sensor readings are stored as ``NaN`` together with a 0/1 mask. A missing
  reading is NEVER a measured zero; zero-filling is only done by ML preprocessing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

SCHEMA_VERSION = 1

_ATOL_POS = 1e-12


def _check_positive_finite(name: str, value: float) -> float:
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return value


# --------------------------------------------------------------------------- geometry
@dataclass(frozen=True)
class BeamGeometry:
    """Cantilever with rectangular cross-section, constant width ``b`` and a height
    profile that is piecewise linear through (0, h0), (L/2, h1), (L, h2)."""

    L: float
    b: float
    h0: float
    h1: float
    h2: float

    def __post_init__(self) -> None:
        for name in ("L", "b", "h0", "h1", "h2"):
            object.__setattr__(self, name, _check_positive_finite(name, getattr(self, name)))

    # -- profile -----------------------------------------------------------------
    @property
    def heights(self) -> np.ndarray:
        return np.array([self.h0, self.h1, self.h2])

    @property
    def control_x(self) -> np.ndarray:
        """x coordinates of the geometry control points [m]."""
        return np.array([0.0, 0.5 * self.L, self.L])

    @property
    def geometry_breakpoints(self) -> np.ndarray:
        """Interior points where h'(x) is discontinuous."""
        return np.array([0.5 * self.L])

    def h(self, x: np.ndarray | float) -> np.ndarray:
        """Section height h(x) [m] (piecewise linear interpolation)."""
        return np.interp(np.asarray(x, dtype=float), self.control_x, self.heights)

    def dh_dx(self, x: np.ndarray | float) -> np.ndarray:
        """Slope h'(x); at x = L/2 the right-hand value is returned."""
        x = np.asarray(x, dtype=float)
        s1 = (self.h1 - self.h0) / (0.5 * self.L)
        s2 = (self.h2 - self.h1) / (0.5 * self.L)
        return np.where(x < 0.5 * self.L, s1, s2)

    def I(self, x: np.ndarray | float) -> np.ndarray:  # noqa: E743 - engineering symbol
        """Second moment of area I(x) = b h(x)^3 / 12 [m^4]."""
        return self.b * self.h(x) ** 3 / 12.0

    @property
    def h_max(self) -> float:
        return float(self.heights.max())

    @property
    def h_min(self) -> float:
        return float(self.heights.min())

    def as_vector(self) -> np.ndarray:
        return np.array([self.L, self.b, self.h0, self.h1, self.h2])


@dataclass(frozen=True)
class Material:
    name: str
    E: float  # Young's modulus [Pa]
    fy: float = float("nan")  # nominal yield strength [Pa]; only used for data filtering

    def __post_init__(self) -> None:
        object.__setattr__(self, "E", _check_positive_finite("E", self.E))
        fy = float(self.fy)
        if not np.isnan(fy):
            _check_positive_finite("fy", fy)
        object.__setattr__(self, "fy", fy)


# --------------------------------------------------------------------------- loads
@dataclass(frozen=True)
class PointLoad:
    """Transverse point load; ``F`` > 0 points down, ``x`` [m] measured from the clamp."""

    F: float
    x: float

    def __post_init__(self) -> None:
        F, x = float(self.F), float(self.x)
        if not np.isfinite(F):
            raise ValueError(f"F must be finite, got {F!r}")
        if not np.isfinite(x) or x < 0.0:
            raise ValueError(f"load position x must be finite and >= 0, got {x!r}")
        object.__setattr__(self, "F", F)
        object.__setattr__(self, "x", x)


@dataclass(frozen=True)
class BeamCase:
    """One forward problem: geometry + material + 0..n loads (sorted by position)."""

    geometry: BeamGeometry
    material: Material
    loads: tuple[PointLoad, ...] = ()
    case_id: str | None = None
    geometry_id: str | None = None

    def __post_init__(self) -> None:
        loads = tuple(sorted(self.loads, key=lambda p: p.x))
        L = self.geometry.L
        for p in loads:
            if p.x > L * (1.0 + 1e-12):
                raise ValueError(f"load position x={p.x} lies outside the beam [0, L={L}]")
        object.__setattr__(self, "loads", loads)

    @property
    def K(self) -> int:
        return len(self.loads)

    @property
    def load_F(self) -> np.ndarray:
        return np.array([p.F for p in self.loads], dtype=float)

    @property
    def load_x(self) -> np.ndarray:
        return np.array([p.x for p in self.loads], dtype=float)

    @property
    def load_xi(self) -> np.ndarray:
        return self.load_x / self.geometry.L

    @classmethod
    def from_xi(
        cls,
        geometry: BeamGeometry,
        material: Material,
        F: Sequence[float],
        xi: Sequence[float],
        **kwargs: Any,
    ) -> "BeamCase":
        """Convenience constructor with dimensionless positions xi = x / L."""
        F = np.atleast_1d(np.asarray(F, dtype=float))
        xi = np.atleast_1d(np.asarray(xi, dtype=float))
        if F.shape != xi.shape:
            raise ValueError(f"F and xi must have the same shape, got {F.shape} and {xi.shape}")
        loads = tuple(PointLoad(float(f), float(s) * geometry.L) for f, s in zip(F, xi))
        return cls(geometry=geometry, material=material, loads=loads, **kwargs)

    def with_loads(self, F: Sequence[float], xi: Sequence[float]) -> "BeamCase":
        """Same geometry/material, different loads (used by inverse methods)."""
        return BeamCase.from_xi(self.geometry, self.material, F, xi,
                                case_id=self.case_id, geometry_id=self.geometry_id)


# --------------------------------------------------------------------------- sensors
@dataclass(frozen=True)
class SensorLayout:
    """Sensor positions (dimensionless xi) and which channels exist at each position.

    ``has_w[i]``  -> deflection sensor at xi[i]
    ``has_eps[i]`` -> top-surface strain gauge at xi[i]
    """

    xi: np.ndarray
    has_w: np.ndarray
    has_eps: np.ndarray
    layout_id: str = "custom"

    def __post_init__(self) -> None:
        xi = np.asarray(self.xi, dtype=float).reshape(-1)
        has_w = np.asarray(self.has_w, dtype=bool).reshape(-1)
        has_eps = np.asarray(self.has_eps, dtype=bool).reshape(-1)
        if not (xi.shape == has_w.shape == has_eps.shape):
            raise ValueError(
                f"xi, has_w, has_eps must have equal length, got {xi.shape}, {has_w.shape}, {has_eps.shape}"
            )
        if np.any(~np.isfinite(xi)) or np.any(xi < -_ATOL_POS) or np.any(xi > 1.0 + _ATOL_POS):
            raise ValueError(f"sensor positions must lie in [0, 1], got {xi}")
        if xi.size > 1 and np.any(np.diff(xi) <= 0):
            raise ValueError("sensor positions must be strictly increasing")
        object.__setattr__(self, "xi", xi)
        object.__setattr__(self, "has_w", has_w)
        object.__setattr__(self, "has_eps", has_eps)

    @property
    def n_positions(self) -> int:
        return int(self.xi.size)

    @property
    def n_channels(self) -> int:
        return int(self.has_w.sum() + self.has_eps.sum())


@dataclass
class SensorObservation:
    """Measurements at the positions of ``layout``.

    ``w`` [m] and ``eps`` [-] have one entry per layout position; entries that are not
    available are NaN and the corresponding mask is 0.
    """

    layout: SensorLayout
    w: np.ndarray
    eps: np.ndarray
    mask_w: np.ndarray
    mask_eps: np.ndarray
    noise_level: float = 0.0
    noise_seed: int | None = None

    def __post_init__(self) -> None:
        n = self.layout.n_positions
        self.w = np.asarray(self.w, dtype=float).reshape(-1)
        self.eps = np.asarray(self.eps, dtype=float).reshape(-1)
        self.mask_w = np.asarray(self.mask_w, dtype=bool).reshape(-1)
        self.mask_eps = np.asarray(self.mask_eps, dtype=bool).reshape(-1)
        for name in ("w", "eps", "mask_w", "mask_eps"):
            if getattr(self, name).shape != (n,):
                raise ValueError(f"{name} must have shape ({n},), got {getattr(self, name).shape}")
        if np.any(self.mask_w & ~self.layout.has_w) or np.any(self.mask_eps & ~self.layout.has_eps):
            raise ValueError("a channel cannot be available where the layout has no sensor")
        if np.any(~np.isfinite(self.w[self.mask_w])) or np.any(~np.isfinite(self.eps[self.mask_eps])):
            raise ValueError("available (masked-in) readings must be finite")
        # enforce the 'missing is NaN' convention
        self.w = np.where(self.mask_w, self.w, np.nan)
        self.eps = np.where(self.mask_eps, self.eps, np.nan)

    @property
    def n_active(self) -> int:
        return int(self.mask_w.sum() + self.mask_eps.sum())


# --------------------------------------------------------------------------- responses
@dataclass
class BeamResponse:
    """Forward-model result on the grid ``x`` (plus exact scalar extrema)."""

    x: np.ndarray          # [m]
    h: np.ndarray          # [m]
    I: np.ndarray          # [m^4]  # noqa: E741
    M: np.ndarray          # [N m]  positive = top in tension
    V: np.ndarray          # [N]    conventional shear, M' = -V
    kappa: np.ndarray      # [1/m]
    theta: np.ndarray      # [rad]  slope, positive = deflecting downwards
    w: np.ndarray          # [m]    positive down
    sigma_top: np.ndarray  # [Pa]   nominal bending stress at top surface (bottom = -sigma_top)
    eps_top: np.ndarray    # [-]
    sigma_max: float = float("nan")      # max |sigma| over the whole beam (exact, not grid)
    sigma_max_x: float = float("nan")    # its location [m]
    w_max: float = float("nan")          # max |w| [m]
    w_max_x: float = float("nan")
    M_max: float = float("nan")          # max |M| [N m]
    M_max_x: float = float("nan")
    reaction_force: float = 0.0          # vertical support reaction, magnitude sum(F) (acts upwards)
    reaction_moment: float = 0.0         # clamp moment magnitude sum(F a)
    method: str = "fast"
    beam_length: float | None = None

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, dtype=float)
        if self.x.ndim != 1 or not self.x.size:
            raise ValueError("the response grid must be a non-empty vector")
        for name in ("h", "I", "M", "V", "kappa", "theta", "w", "sigma_top", "eps_top"):
            values = np.asarray(getattr(self, name), dtype=float)
            if values.shape != self.x.shape:
                raise ValueError(f"{name} must match the response grid shape {self.x.shape}")
            setattr(self, name, values)

    @property
    def xi(self) -> np.ndarray:
        length = self.beam_length if self.beam_length is not None else self.x[-1]
        return self.x / length if length > 0 else self.x


# --------------------------------------------------------------------------- inverse
@dataclass
class InversePrediction:
    """Output of any inverse method (classical or ML). Never contains ground truth."""

    method: str
    K: int
    F: np.ndarray                     # [N], sorted by position, shape (K,)
    xi: np.ndarray                    # [-], ascending, shape (K,)
    prob_K: np.ndarray | None = None  # class probabilities for K = 1, 2, 3 (ML only)
    residual: float = float("nan")    # normalised residual on the active channels
    status: str = "ok"                # see stage 9 statuses
    time_s: float = float("nan")      # wall time of the prediction [s]
    converged: bool = True
    alternatives: list["InversePrediction"] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.F = np.asarray(self.F, dtype=float).reshape(-1)
        self.xi = np.asarray(self.xi, dtype=float).reshape(-1)
        if self.F.shape != self.xi.shape:
            raise ValueError("F and xi must have the same shape")
        if self.F.size != self.K:
            raise ValueError(f"K={self.K} does not match number of loads {self.F.size}")
        order = np.argsort(self.xi, kind="stable")
        self.F, self.xi = self.F[order], self.xi[order]

    def to_case(self, template: BeamCase) -> BeamCase:
        """Build a forward case with the template's geometry/material and predicted loads."""
        return template.with_loads(self.F, self.xi)
