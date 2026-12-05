"""Classical inverse solvers (plan stage 5) and the shared load metrics."""
import numpy as np
import pandas as pd
import pytest

from beam_project.config import load_config
from beam_project.data.noise import NoiseScales
from beam_project.evaluation.model_metrics import detection_metrics, prediction_frame
from beam_project.inverse import continuous_solver as cs
from beam_project.inverse import grid_solver as gs
from beam_project.physics.forward import predict_sensors
from beam_project.physics.sensors import layout_from_config
from beam_project.schemas import BeamCase, BeamGeometry, Material

SCALES = NoiseScales(1.4e-3, 9.6e-5)
GEOMETRY = BeamGeometry(0.8, 0.04, 0.04, 0.032, 0.026)
MATERIAL = Material("aluminium_ref", 70e9, 250e6)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def observation(cfg, F, xi):
    return predict_sensors(BeamCase.from_xi(GEOMETRY, MATERIAL, F, xi), layout_from_config(cfg))


def test_grid_fit_recovers_single_load_and_reuses_influence(cfg):
    obs = observation(cfg, [120.0], [0.6])
    pred = gs.grid_fit(GEOMETRY, MATERIAL, obs, SCALES, cfg["domain"])
    assert pred.K == 1 and pred.method == "Siatka NNLS"
    assert abs(pred.xi[0] - 0.6) < 0.01 and abs(pred.F[0] - 120) < 3
    influence = pred.extra["influence"]
    again = gs.grid_fit(GEOMETRY, MATERIAL, obs, SCALES, cfg["domain"], influence=influence)
    assert again.extra["influence"] is influence
    np.testing.assert_allclose(again.F, pred.F)


def test_l1_penalty_shrinks_weights(cfg):
    obs = observation(cfg, [80.0, 150.0], [0.3, 0.8])
    template = BeamCase(GEOMETRY, MATERIAL)
    influence = gs.InfluenceMatrix.build(template, obs.layout.xi, gs.load_grid(cfg["domain"], 41))
    A = influence.rows(obs, SCALES)
    y = np.r_[obs.w[obs.mask_w] / SCALES.s_w, obs.eps[obs.mask_eps] / SCALES.s_eps]
    plain, _ = gs.solve_weights(A, y, 0.0)
    sparse, _ = gs.solve_weights(A, y, 0.1)
    assert np.all(plain >= 0) and np.all(sparse >= 0)
    assert sparse.sum() < plain.sum()
    pred = gs.grid_fit(GEOMETRY, MATERIAL, obs, SCALES, cfg["domain"], lam=1e-3)
    assert pred.method == "Siatka L1" and 1 <= pred.K <= 3


def test_group_loads_merges_thresholds_and_limits():
    grid = np.linspace(0.15, 0.95, 81)
    weights = np.zeros(81)
    weights[[10, 11]] = [1.0, 1.0]   # one run -> resultant at the middle
    weights[16] = 0.5                # 0.06 away -> merged with merge distance 0.12
    weights[40] = 0.02               # light group -> dropped by the threshold
    weights[[60, 75]] = 0.8
    groups = gs.group_loads(weights, grid, 0.1, 0.12, 3)
    assert len(groups) == 3
    assert groups[0][0] == pytest.approx(2.5)
    assert all(m >= 0.1 * 2.5 for m, _ in groups)
    assert len(gs.group_loads(weights, grid, 0.0, 0.12, 2)) == 2
    assert gs.group_loads(np.zeros(81), grid, 0.1, 0.12, 3) == []


def test_continuous_fit_recovers_noise_free_single_load(cfg):
    obs = observation(cfg, [140.0], [0.47])
    grid = gs.grid_fit(GEOMETRY, MATERIAL, obs, SCALES, cfg["domain"])
    pred = cs.continuous_fit(GEOMETRY, MATERIAL, obs, SCALES, cfg["domain"], 0.0, grid)
    assert pred.K == 1
    assert abs(pred.F[0] - 140) < 1.0 and abs(pred.xi[0] - 0.47) < 0.005
    assert pred.time_s > 0 and pred.extra["nfev"] > 0
    assert {p.K for p in pred.alternatives} <= {2, 3}


def test_oracle_K_and_start_points_never_use_truth(cfg):
    obs = observation(cfg, [60.0, 200.0], [0.35, 0.85])
    pred = cs.continuous_fit(GEOMETRY, MATERIAL, obs, SCALES, cfg["domain"], 0.01, K=2)
    assert pred.K == 2 and not pred.alternatives
    starts, labels = cs.start_points(2, cfg["domain"], 5)
    again, _ = cs.start_points(2, cfg["domain"], 5)
    assert labels == ["deterministic"] * 5
    for (F1, xi1), (F2, xi2) in zip(starts, again):
        np.testing.assert_array_equal(F1, F2)
        np.testing.assert_array_equal(xi1, xi2)


def test_select_K_penalises_extra_loads():
    def cand(rss):
        return dict(best=dict(F=[1.0], xi=[0.5], rms=0.0), rss=rss)
    candidates = {1: cand(16 * 0.01**2), 2: cand(16 * 0.0098**2), 3: cand(16 * 0.0097**2)}
    assert cs.select_K(candidates, 16, "known", 2.0, 0.01) == 1
    assert cs.select_K(candidates, 16, "known", 0.0, 0.01) == 3
    assert cs.select_K(candidates, 16, "estimated", 2.0) == 1
    assert cs.select_K({1: dict(best=None, rss=np.inf)}, 16) is None
    with pytest.raises(ValueError):
        cs.select_K(candidates, 16, "unknown")


def test_prediction_frame_and_detection_metrics():
    meta = pd.DataFrame(dict(case_id=["a", "b"], geometry_id=[0, 1], L=[1.0, 0.5], material=["x", "x"]))
    true_F = np.array([[100, 0, 0], [50, 60, 0]], float)
    true_xi = np.array([[0.5, 0, 0], [0.3, 0.6, 0]], float)
    pred_F = np.array([[110, 0, 0], [0, 0, 0]], float)
    pred_xi = np.array([[0.52, 0, 0], [0, 0, 0]], float)
    frame = prediction_frame(meta, [1, 2], true_F, true_xi, [1, 0], pred_F, pred_xi, 0.01)
    assert frame.force_mae_N.iloc[0] == pytest.approx(10)
    assert frame.position_mae_mm.iloc[0] == pytest.approx(20)
    assert np.isnan(frame.force_mae_N.iloc[1]) and frame.sum_F_pred.iloc[1] == 0
    d = detection_metrics(frame)
    assert d["precision"] == 1.0 and d["recall"] == pytest.approx(1 / 3)
    assert d["matched_force_mae_N"] == pytest.approx(10)
