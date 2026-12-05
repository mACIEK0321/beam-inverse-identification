"""Configurable networks, training with callbacks, evaluation and the model library."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from beam_project.config import load_config  # noqa: E402
from beam_project.evaluation.model_metrics import evaluate_load_model, match_loads  # noqa: E402
from beam_project.models.load_identifier import LoadIdentifier, load_model  # noqa: E402
from beam_project.models.stiffness_detector import Detector  # noqa: E402
from beam_project.training import runs  # noqa: E402
from beam_project.training.hyperparams import load_hyperparameters  # noqa: E402
from beam_project.training.jobs import TrainingJob  # noqa: E402
from beam_project.training.train_loads import fit  # noqa: E402

SAMPLE = Path(__file__).resolve().parents[1] / "data/sample"


def test_default_architectures_keep_original_state_dict_keys():
    cfg = load_config()
    assert [k for k in LoadIdentifier(cfg["domain"]).state_dict() if k.startswith("encoder")] == [
        "encoder.0.weight", "encoder.0.bias", "encoder.2.weight", "encoder.2.bias", "encoder.4.weight", "encoder.4.bias"]
    assert list(Detector().state_dict())[-1] == "4.bias"
    custom = LoadIdentifier(cfg["domain"], dict(hidden=[16, 8], activation="gelu", dropout=.1))
    logits, heads = custom(torch.zeros(4, 54))
    assert logits.shape == (4, 3) and heads[2][1].shape == (4, 3)


def test_hyperparameters_are_validated():
    cfg = load_config()
    assert load_hyperparameters(cfg)["lr"] == pytest.approx(1e-3)
    with pytest.raises(ValueError):
        load_hyperparameters(cfg, {"unknown": 1})
    with pytest.raises(ValueError):
        load_hyperparameters(cfg, {"hidden": []})


def test_match_loads_pairs_nearest_configuration():
    t, p = match_loads([100, 50], [.3, .8], [55, 95], [.78, .33])
    assert dict(zip(t, p)) == {0: 1, 1: 0}


@pytest.mark.skipif(not (SAMPLE / "prepared/val_1.npz").is_file(), reason="sample dataset missing")
def test_training_run_library_and_evaluation(tmp_path):
    cfg = load_config()
    records = []
    out = runs.new_run_path("loads", "test", root=tmp_path)
    summary = fit(cfg, SAMPLE, out, dict(hidden=[16], max_epochs=3, batch_size=32), progress=records.append,
                  sanity=False)
    assert [r["epoch"] for r in records] == [1, 2, 3] and summary["hyperparameters"]["hidden"] == [16]
    model, _ = load_model(out / "best.pt")
    assert model.architecture["hidden"] == [16]
    run = runs.list_runs("loads", tmp_path)[0]
    assert run.origin == "run" and len(run.history) == 3
    result = evaluate_load_model(run.checkpoint, cfg, SAMPLE, "val", max_field_cases=5)
    assert 0 <= result["summary"]["accuracy"] <= 1 and len(result["noise_sweep"]) == 4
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
    assert {"accuracy", "ece", "unseen_w_rmse_mm", "field", "per_k"} <= set(stored)
    saved = pd.read_parquet(tmp_path / "report/predictions.parquet")
    assert {"pred_K", "true_K", "sum_force_error_N", "w_rmse_unseen_mm"} <= set(saved.columns)
    assert saved.w_rmse_unseen_mm.notna().all()  # all cases get field errors in the CLI report
