"""Regression checks for the generator, geometry split and observation contract."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from beam_project.config import load_config
from beam_project.data.generate import generate
from beam_project.data.noise import NoiseScales, make_observation
from beam_project.data.split import prepare, training_observation
from beam_project.evaluation.identifiability_report import _ambiguity_job, case_to_dict
from beam_project.physics.forward import solve_forward
from beam_project.physics.sensors import layout_from_config
from beam_project.schemas import BeamCase, BeamGeometry, Material


def test_partial_grid_uses_beam_length():
    g = BeamGeometry(0.8, 0.03, 0.03, 0.03, 0.03)
    case = BeamCase.from_xi(g, Material("ref", 70e9), [50], [.5])
    response = solve_forward(case, [.4, .2])
    np.testing.assert_allclose(response.xi, [.5, .25])
    with pytest.raises(ValueError, match="w must match"):
        replace(response, w=np.zeros(1))


def test_ambiguity_report_uses_configured_load_domain():
    cfg = load_config()
    cfg["domain"].update(F=[310, 420], load_xi=[.32, .82], min_load_spacing_xi=.24)
    case = BeamCase.from_xi(BeamGeometry(.8, .03, .03, .03, .03), Material("ref", 70e9, 250e6),
                            [350], [.5])
    rows = _ambiguity_job((0, case_to_dict(case), dict(s_w=.001, s_eps=.0001), 1, 17, cfg))
    alternatives = [r for r in rows if r["K_alt"] == 2]
    assert alternatives and all(r["F_alt"] is not None for r in alternatives)
    for row in alternatives:
        assert np.all((np.array(row["F_alt"]) >= 310) & (np.array(row["F_alt"]) <= 420))
        assert .32 <= row["xi_alt"][0] < row["xi_alt"][1] <= .82 + 1e-12
        assert np.diff(row["xi_alt"])[0] >= .24 - 1e-12


def test_dataset_round_trip_and_replay(tmp_path):
    cfg = load_config()
    cfg["dataset"]["loads_per_geometry"] = 3
    cfg["grid"]["n_field"] = 33  # most sensors do not coincide with field points
    source = tmp_path / "pilot"
    repeat = tmp_path / "repeat"
    generate(cfg, source, n_cases=31)
    generate(cfg, repeat, n_cases=31)
    with pytest.raises(FileExistsError):
        generate(cfg, source, n_cases=31)
    prepared = source / "prepared"
    prepare(cfg, source, prepared)
    frame = pd.read_parquet(prepared / "cases.parquet")
    pd.testing.assert_frame_equal(frame.drop(columns="split"), pd.read_parquet(repeat / "cases.parquet"))
    assert frame.case_id.is_unique
    assert (frame.groupby("geometry_id").split.nunique() == 1).all()
    assert (frame.groupby(["L", "b", "h0", "h1", "h2"]).split.nunique() == 1).all()
    assert set(frame.split) == {"train", "val", "test", "ood"}
    np.testing.assert_array_equal(frame.h2 >= cfg["dataset"]["ood_h2_threshold"], frame.split == "ood")
    scales = NoiseScales.load(prepared / "noise_scales.json")
    norm = json.loads((prepared / "normalization.json").read_text())
    train = frame.split == "train"
    np.testing.assert_allclose(norm["mean"], frame.loc[train, norm["features"]].mean())
    layout = layout_from_config(cfg)
    with np.load(source / "fields.npz") as f, np.load(repeat / "fields.npz") as replay:
        for key in f.files:
            np.testing.assert_array_equal(f[key], replay[key])
        np.testing.assert_array_equal(frame.case_id, f["case_id"])
        np.testing.assert_array_equal(frame.K, f["load_mask"].sum(axis=1))
        assert np.all(np.isfinite(f["field_w"])) and f["field_w"].shape == (len(frame), 33)
        w, eps = f["sensor_w_clean"], f["sensor_eps_clean"]
        assert w.shape == eps.shape == (len(frame), 12)
        assert scales.s_w == pytest.approx(np.sqrt(np.mean(w[train] ** 2)))
        assert scales.s_eps == pytest.approx(np.sqrt(np.mean(eps[train] ** 2)))
        j = frame.index[train][0]
        a = training_observation(cfg, scales, frame.case_id[j], w[j], eps[j], epoch=2)
        b = training_observation(cfg, scales, frame.case_id[j], w[j], eps[j], epoch=2)
        np.testing.assert_array_equal(a.w, b.w)
        assert a.noise_seed != training_observation(cfg, scales, frame.case_id[j], w[j], eps[j], epoch=3).noise_seed
        idx = frame.index[frame.split == "test"]
        with np.load(prepared / "test_1.npz") as frozen:
            np.testing.assert_array_equal(frozen["case_id"], frame.case_id[idx])
            j = idx[0]
            obs = make_observation(w[j], eps[j], layout, frozen["noise_level"].item(), scales,
                                   np.random.default_rng(frozen["noise_seed"][0]))
            for name in ("w", "eps"):
                np.testing.assert_array_equal(getattr(obs, name), frozen[f"sensor_{name}"][0])
                np.testing.assert_array_equal(getattr(obs, f"mask_{name}"), frozen[f"mask_{name}"][0])
