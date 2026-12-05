"""Static calibration experiment with one piecewise-constant effective-E reduction."""
import numpy as np
from numpy.polynomial.legendre import leggauss

from beam_project.physics.sensors import clean_all_candidates
from beam_project.schemas import BeamCase

NODES, WEIGHTS = leggauss(16)


def probe_signatures(geometry, material, sensor_xi, settings):
    """Healthy w, epsilon and zone contributions for a unit compliance increment.

    Deflection change integrates (x-t)*M(t)/(EI(t)) over the affected section.
    All four quarter intervals are smooth since the height breakpoint is a boundary.
    A gauge exactly on an internal boundary samples the interval on its right.
    """
    s = np.asarray(sensor_xi)
    edges = np.asarray(settings["zone_edges"])
    if not np.array_equal(edges, np.linspace(0, 1, 5)):
        raise ValueError("the diagnostic checkpoint uses four equal-length zones")
    force = settings["probe_force_N"]
    probe = BeamCase.from_xi(geometry, material, [force], [1.])
    w, eps = clean_all_candidates(probe, s)
    x = s * geometry.L
    start = edges[:-1, None] * geometry.L
    half = .5 * np.maximum(0, np.minimum(x, edges[1:, None]*geometry.L) - start)
    t = start[:, :, None] + half[:, :, None] * (1 + NODES)
    curvature = force * (geometry.L - t) / (material.E * geometry.I(t))
    dw = half * ((x[None, :, None] - t) * curvature * WEIGHTS).sum(-1)
    zone_index = np.minimum(np.searchsorted(edges[1:], s, side="right"), len(edges)-2)
    de = eps[None, :] * (zone_index == np.arange(len(edges)-1)[:, None])
    return np.r_[w, eps], np.concatenate((dw, de), axis=1)


def weakened_readings(healthy, signatures, zone, loss):
    """Return one controlled measurement, zone 0 = healthy, 1..4 = quarter."""
    if zone not in range(5) or not 0 <= loss < 1:
        raise ValueError("invalid zone or stiffness reduction")
    if zone == 0:
        return healthy.copy()
    return healthy + signatures[zone-1] * loss / (1 - loss)
