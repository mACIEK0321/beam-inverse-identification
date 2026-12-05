"""Contracts and validation (stage 0)."""

import numpy as np
import pytest

from beam_project.physics.geometry import case_breakpoints, slenderness, taper_ratio
from beam_project.schemas import (
    BeamCase,
    BeamGeometry,
    InversePrediction,
    Material,
    PointLoad,
    SensorLayout,
    SensorObservation,
)

STEEL = Material("steel_ref", 210e9, 355e6)


@pytest.mark.parametrize("field", ["L", "b", "h0", "h1", "h2"])
@pytest.mark.parametrize("bad", [0.0, -0.01, np.nan, np.inf])
def test_geometry_rejects_non_positive(field, bad):
    kw = dict(L=1.0, b=0.03, h0=0.04, h1=0.03, h2=0.02)
    kw[field] = bad
    with pytest.raises(ValueError):
        BeamGeometry(**kw)


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan])
def test_material_rejects_bad_E(bad):
    with pytest.raises(ValueError):
        Material("x", bad, 250e6)


def test_height_profile_piecewise_linear():
    g = BeamGeometry(L=1.0, b=0.03, h0=0.04, h1=0.02, h2=0.03)
    np.testing.assert_allclose(g.h([0.0, 0.25, 0.5, 0.75, 1.0]), [0.04, 0.03, 0.02, 0.025, 0.03])
    np.testing.assert_allclose(g.I(0.5), 0.03 * 0.02**3 / 12)
    np.testing.assert_allclose(g.dh_dx([0.1, 0.9]), [-0.04, 0.02])
    assert slenderness(g) == pytest.approx(25.0)
    assert taper_ratio(g) == pytest.approx(2.0)


def test_case_sorts_loads_and_validates_position():
    g = BeamGeometry(1.0, 0.03, 0.04, 0.04, 0.04)
    c = BeamCase(g, STEEL, (PointLoad(10, 0.8), PointLoad(20, 0.3)))
    np.testing.assert_allclose(c.load_x, [0.3, 0.8])
    np.testing.assert_allclose(c.load_F, [20, 10])
    with pytest.raises(ValueError):
        BeamCase(g, STEEL, (PointLoad(10, 1.2),))
    with pytest.raises(ValueError):
        PointLoad(10, -0.1)
    with pytest.raises(ValueError):
        BeamCase.from_xi(g, STEEL, [1, 2], [0.5])
    np.testing.assert_allclose(case_breakpoints(c), [0.0, 0.3, 0.5, 0.8, 1.0])


def test_sensor_layout_and_observation_validation():
    with pytest.raises(ValueError):
        SensorLayout(xi=[0.1, 0.2], has_w=[1], has_eps=[1, 1])
    with pytest.raises(ValueError):
        SensorLayout(xi=[0.5, 0.2], has_w=[1, 1], has_eps=[1, 1])
    with pytest.raises(ValueError):
        SensorLayout(xi=[0.5, 1.2], has_w=[1, 1], has_eps=[1, 1])
    lay = SensorLayout(xi=[0.2, 0.5], has_w=[True, False], has_eps=[True, True])
    obs = SensorObservation(lay, w=[1e-3, 5.0], eps=[1e-4, 2e-4], mask_w=[True, False], mask_eps=[True, False])
    assert np.isnan(obs.w[1]) and np.isnan(obs.eps[1])  # missing reading is NaN, never 0
    assert obs.n_active == 2
    with pytest.raises(ValueError):  # channel available where the layout has no sensor
        SensorObservation(lay, w=[1, 1], eps=[1, 1], mask_w=[True, True], mask_eps=[True, True])
    with pytest.raises(ValueError):  # available reading must be finite
        SensorObservation(lay, w=[np.nan, 0], eps=[1, 1], mask_w=[True, False], mask_eps=[True, True])


def test_inverse_prediction_sorts_and_checks_K():
    p = InversePrediction("x", K=2, F=[10, 20], xi=[0.8, 0.3])
    np.testing.assert_allclose(p.xi, [0.3, 0.8])
    np.testing.assert_allclose(p.F, [20, 10])
    with pytest.raises(ValueError):
        InversePrediction("x", K=3, F=[10, 20], xi=[0.8, 0.3])
