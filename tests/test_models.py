"""Configurable networks, training with callbacks, evaluation and the model library."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from beam_project.config import load_config  # noqa: E402
from beam_project.evaluation.model_metrics import evaluate_load_model, match_loads  # noqa: E402
from beam_project.inverse.parametrization import is_valid_configuration  # noqa: E402
from beam_project.models.load_identifier import (CHECKPOINT_VERSION, LoadIdentifier, activate_loads,  # noqa: E402
                                                 load_model, objective, predict_arrays)
from beam_project.training import runs  # noqa: E402
from beam_project.training.hyperparams import load_hyperparameters  # noqa: E402
from beam_project.training.jobs import TrainingJob  # noqa: E402
from beam_project.training.train_loads import fit  # noqa: E402

SAMPLE = Path(__file__).resolve().parents[1] / "data/sample"


DOMAIN = load_config()["domain"]
LOSS = dict(loss_alpha=1.0, loss_beta=1.0, F_ref=250.0, smooth_l1_delta=0.02)


def test_network_has_only_two_regression_heads_of_three_neurons():
    model = LoadIdentifier(DOMAIN, dict(hidden=[16, 8], activation="gelu", dropout=.1))
    assert {name.split(".")[0] for name in model.state_dict()} == {"encoder", "force_head", "position_head"}
    assert model.encoder[0].in_features == 54
    assert model.force_head.out_features == model.position_head.out_features == 3
    force, xi = model(torch.zeros(4, 54))
    assert force.shape == xi.shape == (4, 3)


@pytest.mark.parametrize("scale", [1, 30])
def test_outputs_respect_ranges_order_and_spacing_for_any_weights(scale):
    """Random heads, also saturated ones: every set of active loads is a valid configuration."""
    torch.manual_seed(0)
    model = LoadIdentifier(DOMAIN, dict(hidden=[32]))
    seen = set()
    for _ in range(20):
        for head in (model.force_head, model.position_head):
            torch.nn.init.normal_(head.weight, std=scale)
            torch.nn.init.normal_(head.bias, std=scale)
        pred = predict_arrays(model, torch.randn(200, 54), threshold=60.0)
        assert pred["raw_F"].min() >= 0 and pred["raw_F"].max() <= 250
        for k, force, xi in zip(pred["K"], pred["F"], pred["xi"]):
            seen.add(int(k))
            assert (force[:k] >= 60).all() and not force[k:].any() and not xi[k:].any()
            assert k == 0 or is_valid_configuration(xi[:k], *DOMAIN["load_xi"], DOMAIN["min_load_spacing_xi"], tol=1e-6)
    assert seen == {0, 1, 2, 3}


def test_position_head_can_represent_every_load_count():
    """A single load may lie at the far end of the range although it uses the first slot."""
    model = LoadIdentifier(DOMAIN, dict(hidden=[4]))
    for target in ([.95], [.15], [.15, .95], [.83, .95], [.15, .27, .39], [.71, .83, .95]):
        raw = torch.zeros(1, 3, requires_grad=True)
        optimizer = torch.optim.Adam([raw], lr=.3)
        model.position_head = torch.nn.Identity()
        model.force_head = torch.nn.Identity()
        wanted = torch.tensor([target])
        for _ in range(400):
            loss = (model.decode(raw)[1][:, :len(target)] - wanted).square().sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        np.testing.assert_allclose(model.decode(raw)[1][0, :len(target)].detach(), target, atol=.01)


def test_activation_threshold_counts_zeroes_and_compacts():
    force = np.array([[100., 4.9, 5.0], [4., 3., 2.], [4., 80., 60.]])
    xi = np.array([[.5, .7, 1.1], [.2, .4, .6], [.3, .9, 1.02]])
    count, values, positions = activate_loads(force, xi, DOMAIN, 5.0)
    assert count.tolist() == [2, 0, 2]
    np.testing.assert_allclose(values, [[100, 5, 0], [0, 0, 0], [80, 60, 0]])
    np.testing.assert_allclose(positions, [[.5, .95, 0], [0, 0, 0], [.83, .95, 0]])
    assert activate_loads(force, xi, DOMAIN, 3.0)[0].tolist() == [3, 2, 3]


def test_loss_uses_all_forces_but_only_positions_of_existing_loads():
    force = torch.tensor([[100., 0., 0.]])
    xi = torch.tensor([[.5, 0., 0.]])
    assert objective((force, torch.tensor([[.5, .9, .99]])), force, xi, LOSS) == 0
    assert objective((torch.tensor([[100., 0., 25.]]), xi), force, xi, LOSS) == pytest.approx((.1 - .01) / 3)
    assert objective((force, torch.tensor([[.6, .9, .99]])), force, xi, LOSS) == pytest.approx(.1 - .01, rel=1e-4)


def test_hyperparameters_are_validated():
    cfg = load_config()
    assert load_hyperparameters(cfg)["lr"] == pytest.approx(1e-3)
    with pytest.raises(ValueError):
        load_hyperparameters(cfg, {"unknown": 1})
    with pytest.raises(ValueError):
        load_hyperparameters(cfg, {"hidden": []})
    assert load_hyperparameters(cfg)["activation_threshold"] == 5.0
    for wrong in ({"activation_threshold": 0}, {"activation_threshold": 300}, {"smooth_l1_delta": 0}):
        with pytest.raises(ValueError):
            load_hyperparameters(cfg, wrong)


def test_match_loads_pairs_nearest_configuration():
    t, p = match_loads([100, 50], [.3, .8], [55, 95], [.78, .33])
    assert dict(zip(t, p)) == {0: 1, 1: 0}


@pytest.mark.skipif(not (SAMPLE / "prepared/val_1.npz").is_file(), reason="sample dataset missing")
def test_training_run_library_and_evaluation(tmp_path):
    cfg = load_config()
    records = []
    out = runs.new_run_path("loads", "test", root=tmp_path)
    summary = fit(cfg, SAMPLE, out, dict(hidden=[16], max_epochs=3, batch_size=32, activation_threshold=8.0),
                  progress=records.append, sanity=False)
    assert [r["epoch"] for r in records] == [1, 2, 3] and summary["hyperparameters"]["hidden"] == [16]
    model, _ = load_model(out / "best.pt")
    assert model.architecture["hidden"] == [16] and model.activation_threshold == 8.0
    run = runs.list_runs("loads", tmp_path)[0]
    assert run.origin == "run" and len(run.history) == 3
    result = evaluate_load_model(run.checkpoint, cfg, SAMPLE, "val", max_field_cases=5)
    s = result["summary"]
    assert 0 <= s["accuracy"] <= 1 and len(result["noise_sweep"]) == 4
    assert result["activation_threshold_N"] == 8.0 and np.shape(s["confusion"]) == (3, 4)
    assert s["accuracy"] + s["missing_share"] + s["extra_share"] == pytest.approx(1)
    files = sorted(p.name for p in (out / "evaluation").iterdir())
    other = evaluate_load_model(run.checkpoint, cfg, SAMPLE, "val", max_field_cases=5, threshold=200.0)
    assert other["summary"]["missing_share"] > s["missing_share"]
    sweep = result["threshold_sweep"].set_index("threshold_N")
    at_five = evaluate_load_model(run.checkpoint, cfg, SAMPLE, "val", max_field_cases=5, threshold=5.0)["summary"]
    assert sweep.accuracy[5] == pytest.approx(at_five["accuracy"])
    assert sweep.force_mae_all_N[5] == pytest.approx(at_five["force_mae_all_N"])
    assert files == sorted(p.name for p in (out / "evaluation").iterdir())  # what-if thresholds are not stored
    saved = runs.save_to_library(run, "Mała sieć", "test", {"README.md": "# x"}, root=tmp_path)
    assert (saved.path / "evaluation").is_dir() and saved.card["title"] == "Mała sieć"
    runs.set_active(saved, root=tmp_path)
    assert runs.active_run("loads", tmp_path).key == saved.key
    with pytest.raises(FileExistsError):
        runs.save_to_library(run, "Mała sieć", root=tmp_path)
    cached = evaluate_load_model(saved.checkpoint, cfg, SAMPLE, "val", max_field_cases=5)
    assert np.isclose(cached["summary"]["accuracy"], result["summary"]["accuracy"])


@pytest.mark.skipif(not (SAMPLE / "prepared/val_1.npz").is_file(), reason="sample dataset missing")
def test_background_job_runs_fit_like_the_web_app(tmp_path):
    """Same call as ui/models.training_tab: ``out`` goes to both the job and ``fit``."""
    cfg = load_config()
    out = runs.new_run_path("loads", "job", root=tmp_path)
    job = TrainingJob("loads", fit, 2, {}, cfg=cfg, source=SAMPLE, out=out,
                      hyper=dict(hidden=[8], max_epochs=2, batch_size=32), sanity=False)
    job.join(120)
    assert job.status == "finished", job.error
    assert job.out == out and (out / "best.pt").is_file() and [r["epoch"] for r in job.history] == [1, 2]

    stopped = TrainingJob("loads", fit, 200, {}, cfg=cfg, source=SAMPLE, out=tmp_path / "stopped",
                          hyper=dict(hidden=[8], max_epochs=200, patience=200, batch_size=32), sanity=False)
    stopped.stop()
    stopped.join(120)
    assert stopped.status == "stopped" and len(stopped.history) < 200


def test_run_source_is_portable(tmp_path):
    """Absolute dataset paths written by the web app map back to ``data/...`` (library models move between PCs)."""
    folder = tmp_path / "run"
    folder.mkdir()
    windows_path = "C:" + chr(92) + chr(92).join(["Users", "someone", "projekt 3", "data", "pilot"])
    (folder / "run_metadata.json").write_text(json.dumps({"extra": {"source": windows_path}}), encoding="utf-8")
    assert runs.Run("loads", folder, "run").source.as_posix().endswith("data/pilot")
    (folder / "run_metadata.json").write_text('{"extra": {}}', encoding="utf-8")
    assert runs.Run("loads", folder, "run").source == Path("data/target")


@pytest.mark.skipif(not (SAMPLE / "prepared/val_1.npz").is_file(), reason="sample dataset missing")
def test_evaluate_loads_cli_writes_report(tmp_path):
    from beam_project.evaluation.evaluate_loads import evaluate

    cfg = load_config()
    fit(cfg, SAMPLE, tmp_path / "model", dict(hidden=[8], max_epochs=1, batch_size=32), sanity=False)
    metrics, predictions = evaluate(cfg, SAMPLE, tmp_path / "model/best.pt", tmp_path / "report", "val")
    stored = json.loads((tmp_path / "report/metrics.json").read_text(encoding="utf-8"))
    assert stored["split"] == "val" and stored["n"] == len(predictions) and len(stored["noise_sweep"]) == 4
    assert {"accuracy", "force_mae_all_N", "detection", "threshold_sweep", "unseen_w_rmse_mm", "field", "per_k"} <= set(stored)
    saved = pd.read_parquet(tmp_path / "report/predictions.parquet")
    assert {"pred_K", "true_K", "sum_force_error_N", "w_rmse_unseen_mm"} <= set(saved.columns)
    assert saved.w_rmse_unseen_mm.notna().all()  # all cases get field errors in the CLI report


def test_models_with_the_former_classifier_are_not_offered(tmp_path):
    """Runs stored before D-031 (also in the team store) must not break the app."""
    assert runs.MODEL_FORMAT == CHECKPOINT_VERSION
    old = runs.library_dir("loads", tmp_path) / "stary"
    old.mkdir(parents=True)
    torch.save(dict(version=2), old / "best.pt")
    (old / "run_metadata.json").write_text('{"extra": {"best_epoch": 3}}', encoding="utf-8")
    (tmp_path / "library/active.json").write_text('{"loads": "library:stary"}', encoding="utf-8")
    assert runs.list_runs("loads", tmp_path) == [] and runs.active_run("loads", tmp_path) is None
    assert [r.key for r in runs.legacy_runs("loads", tmp_path)] == ["library:stary"]
    with pytest.raises(ValueError, match="train the model again"):
        load_model(old / "best.pt")


def test_identify_without_active_loads_gives_an_unloaded_beam():
    from beam_project.evaluation.diagnostics import network_outputs, residual_rms
    from beam_project.data.noise import NoiseScales, make_observation
    from beam_project.models.load_identifier import identify
    from beam_project.physics.forward import solve_forward
    from beam_project.physics.sensors import clean_all_candidates, layout_from_config
    from beam_project.schemas import BeamCase, BeamGeometry, Material

    cfg = load_config()
    case = BeamCase.from_xi(BeamGeometry(.8, .04, .04, .03, .025), Material("aluminium_ref", 70e9, 250e6), [100], [.6])
    sensor_xi = cfg["sensors"]["candidate_xi"]
    scales = NoiseScales(s_w=1e-3, s_eps=1e-4)
    obs = make_observation(*clean_all_candidates(case, sensor_xi), layout_from_config(cfg, "S8", "both"), 0.0, scales,
                           np.random.default_rng(0))
    prep = dict(normalization=dict(mean=[0.] * 6, std=[1., 1., 1., 1., 1., 1e11]), scales=dict(s_w=1e-3, s_eps=1e-4),
                sensor_xi=sensor_xi)
    pred = identify(LoadIdentifier(DOMAIN, dict(hidden=[8])).eval(), prep, case.geometry, case.material, obs, 249.9)
    assert pred.K == 0 and solve_forward(pred.to_case(case)).w_max == 0
    assert residual_rms(case, pred, obs, scales) > 0
    table = network_outputs(pred, case.geometry.L)
    assert len(table) == 3 and not table["Siła po progu [N]"].any()


@pytest.mark.skipif(not (SAMPLE / "prepared/val_1.npz").is_file(), reason="sample dataset missing")
def test_architecture_study_saves_models_and_writes_report(tmp_path):
    from beam_project.evaluation.architecture_report import write_report
    from beam_project.training.architecture_study import VARIANTS, save_variant, study_run, train_one

    cfg = load_config()
    variants = [v for v in VARIANTS if v.key in ("mini", "baseline")]
    for variant in variants:
        for seed in (3, 4):
            train_one(cfg, SAMPLE, variant, seed, tmp_path / "study", max_epochs=1)
    assert study_run(variants[0], 4, tmp_path / "study").hyperparameters["seed"] == 4
    saved = save_variant(cfg, SAMPLE, variants[0], 3, tmp_path / "study", tmp_path)
    assert saved.name == variants[0].title and (saved.path / "confusion.png").is_file()
    assert save_variant(cfg, SAMPLE, variants[0], 3, tmp_path / "study", tmp_path) is None  # already there
    table = write_report(cfg, SAMPLE, tmp_path / "report", tmp_path / "study", variants)
    assert len(table) == 4 and table.n_parameters.nunique() == 2
    names = {p.name for p in (tmp_path / "report").iterdir()}
    assert names == {"report.md", "architectures.png", "summary.json", "run_metadata.json"}


def test_architecture_variants_isolate_size_and_shape():
    """The "shape" networks must match the baseline parameter count, the "size" networks must grow."""
    from beam_project.models.layers import n_parameters
    from beam_project.training.architecture_study import BASELINE, VARIANTS

    count = {v.key: n_parameters(LoadIdentifier(DOMAIN, dict(hidden=list(v.hidden)))) for v in VARIANTS}
    sizes = [count[v.key] for v in VARIANTS if v.group == "size"]
    assert sizes == sorted(sizes)
    for variant in VARIANTS:
        if variant.group == "shape":
            assert count[variant.key] == pytest.approx(count[BASELINE], rel=.02)
