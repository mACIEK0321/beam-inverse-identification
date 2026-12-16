"""Evaluate a frozen load identifier on unseen geometries (CLI; same metrics as the web application).

Writes to ``--out``:

* ``metrics.json`` - load count from the activation threshold (accuracy, macro F1, confusion, missing / extra
  loads), force error over all three outputs, force/position errors for the correct K, load detection,
  sum-of-forces and clamp-moment errors, per-K table, noise and threshold sweeps and Virtual Sensing A field
  errors (all grid points and points without a sensor);
* ``predictions.parquet`` - one row per case: true and predicted loads, raw force outputs, errors and
  per-case field errors;
* ``run_metadata.json`` - configuration, checkpoint digest and library versions.

The test split is the default, because this report compares frozen models (plan, stage 10); tune
hyperparameters on ``--split val``.
"""
import argparse
import json
from pathlib import Path

from beam_project.config import load_config, save_run_metadata
from beam_project.evaluation.model_metrics import SPLITS, compute_load_evaluation, file_digest, json_default
from beam_project.models.load_identifier import DEFAULT_MODEL


def evaluate(cfg, source, checkpoint, out, split="test", level=None, max_field_cases=None, threshold=None):
    level = cfg["noise"]["base_level"] if level is None else level
    result, frame, field_cases = compute_load_evaluation(checkpoint, cfg, source, split, level, max_field_cases,
                                                         threshold)
    summary = result["summary"]
    field = result["field"]
    metrics = dict(split=split, noise_level=level, activation_threshold_N=result["activation_threshold_N"], **summary,
                   detection=result["detection"],
                   # names kept from the first version of this report
                   unseen_w_rmse_mm=field["w_rmse_unseen_mm"], unseen_sigma_rmse_MPa=field["sigma_rmse_unseen_MPa"],
                   field=field, per_k=result["per_k"], noise_sweep=result["noise_sweep"],
                   threshold_sweep=result["threshold_sweep"])
    predictions = frame.merge(field_cases.drop(columns=["true_K", "pred_K"]), on="case_id", how="left")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=json_default), encoding="utf-8")
    predictions.to_parquet(out / "predictions.parquet", index=False)
    save_run_metadata(out, cfg, "beam_project.evaluation.evaluate_loads",
                      dict(checkpoint=str(checkpoint), checkpoint_sha1=file_digest(checkpoint), source=str(source),
                           split=split, noise_level=level,
                           activation_threshold_N=result["activation_threshold_N"]))
    print(json.dumps({k: v for k, v in metrics.items() if isinstance(v, (int, float))}), flush=True)
    return metrics, predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config")
    parser.add_argument("--source", type=Path, default=Path("data/target"))
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=Path("reports/model_ai"))
    parser.add_argument("--split", choices=list(SPLITS), default="test")
    parser.add_argument("--noise", type=float, help="noise level r (default: noise.base_level from the config)")
    parser.add_argument("--max-field-cases", type=int, help="subsample for field errors (default: all cases)")
    parser.add_argument("--threshold", type=float,
                        help="activation threshold [N] (default: the value stored with the model)")
    args = parser.parse_args()
    evaluate(load_config(args.config), args.source, args.model, args.out, args.split, args.noise,
             args.max_field_cases, args.threshold)
