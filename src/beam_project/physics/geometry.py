"""Geometry / material helpers built on the contracts in :mod:`beam_project.schemas`."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from beam_project.schemas import BeamCase, BeamGeometry, Material


def make_geometry(L: float, b: float, h: Sequence[float]) -> BeamGeometry:
    h0, h1, h2 = (float(v) for v in h)
    return BeamGeometry(L=L, b=b, h0=h0, h1=h1, h2=h2)


def materials_from_config(cfg: dict[str, Any]) -> list[Material]:
    return [Material(name=m["name"], E=float(m["E"]), fy=float(m["fy"])) for m in cfg["domain"]["materials"]]


def material_by_name(cfg: dict[str, Any], name: str) -> Material:
    for m in materials_from_config(cfg):
        if m.name == name:
            return m
    raise KeyError(f"material {name!r} not in config; available: {[m.name for m in materials_from_config(cfg)]}")


def case_breakpoints(case: BeamCase) -> np.ndarray:
    """Sorted unique points in [0, L] where M'(x) or h'(x) is discontinuous, incl. 0 and L."""
    L = case.geometry.L
    pts = np.concatenate(([0.0, L], case.geometry.geometry_breakpoints, case.load_x))
    pts = np.clip(pts, 0.0, L)
    return np.unique(pts)


def slenderness(geometry: BeamGeometry) -> float:
    """L / max(h) (filter: >= 10)."""
    return geometry.L / geometry.h_max


def taper_ratio(geometry: BeamGeometry) -> float:
    """max(h) / min(h) (filter: <= 2.5)."""
    return geometry.h_max / geometry.h_min


def field_grid(L: float, n: int = 101) -> np.ndarray:
    """Common response grid x = L * linspace(0, 1, n) [m]."""
    return L * np.linspace(0.0, 1.0, int(n))


def outside_training_domain(case: BeamCase, cfg: dict) -> list[str]:
    """Names of inputs outside the in-distribution sampling domain."""
    g, domain = case.geometry, cfg["domain"]
    values = {"L": [g.L], "b": [g.b], "h": g.heights, "F": case.load_F, "load_xi": case.load_xi}
    outside = []
    for key, items in values.items():
        lo, hi = domain[key]
        if np.any(np.asarray(items) < lo - 1e-12) or np.any(np.asarray(items) > hi + 1e-12):
            outside.append(key)
    if g.h2 >= cfg["dataset"]["ood_h2_threshold"]:
        outside.append("ood_h2")
    if np.any(np.diff(case.load_xi) < domain["min_load_spacing_xi"] - 1e-12):
        outside.append("spacing")
    if case.K not in domain["K"]:
        outside.append("K")
    return outside
