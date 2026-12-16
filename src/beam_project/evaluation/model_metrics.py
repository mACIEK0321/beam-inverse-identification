"""Effectiveness of the trained load identifier on frozen observations, shared by the CLI and the web application.

Validation is the default split for tuning hyperparameters; the test and OOD splits are meant for the
final comparison of frozen models (plan, stage 10).
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import confusion_matrix, f1_score

from beam_project import units
from beam_project.physics.forward import solve_forward
from beam_project.physics.sensors import layout_from_config
from beam_project.schemas import BeamCase, BeamGeometry, Material

SPLITS = {"val": "walidacja", "test": "test", "ood": "OOD (nowe geometrie)"}
EVALUATION_VERSION = 2
THRESHOLDS = (1, 2, 3, 5, 7.5, 10, 12.5, 15, 20, 25, 30, 40, 50)  # [N] activation thresholds of the sweep
COUNT_LABELS = [0, 1, 2, 3]  # predicted counts: 0 means that no output reached the threshold


def file_digest(path):
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def match_loads(true_F, true_xi, pred_F, pred_xi, f_scale=250.0):
    """Hungarian matching on |Δxi| + |ΔF|/f_scale; returns index pairs (true, predicted)."""
    true_F, true_xi, pred_F, pred_xi = (np.asarray(v, dtype=float) for v in (true_F, true_xi, pred_F, pred_xi))
    if not len(true_F) or not len(pred_F):
        return np.array([], int), np.array([], int)
    cost = abs(true_xi[:, None] - pred_xi[None]) + abs(true_F[:, None] - pred_F[None]) / f_scale
    return linear_sum_assignment(cost)


@torch.inference_mode()
def predict_split(model, data, split, level, threshold=None):
    """One row per case of the frozen split with true loads, predicted loads after thresholding and the raw
    force outputs ``raw_F1..3``. ``threshold=None`` uses the value stored with the model."""
    from beam_project.models.load_identifier import predict_arrays

    x, cls, force, xi = data.frozen(split, level).tensors
    pred = predict_arrays(model, x, threshold)
    idx = np.flatnonzero(data.frame.split == split)
    frame = prediction_frame(data.frame.iloc[idx], cls.numpy() + 1, force.numpy(), xi.numpy(), pred["K"], pred["F"],
                             pred["xi"], level)
    for k in range(3):
        frame[f"raw_F{k+1}"] = pred["raw_F"][:, k]
    return frame


def prediction_frame(meta, true_K, true_F, true_xi, pred_K, pred_F, pred_xi, level, extra=None):
    """One row per case with true and predicted loads (padded to 3 slots) and the per-case errors used by
    :func:`summarize`. Shared by the network and the classical solvers; ``pred_K = 0`` marks a case
    without any predicted load (counted as a wrong K, zero predicted load). Absent loads are NaN in the table;
    ``force_mae_all_N`` treats them as 0 N and is defined for every case."""
    true_K = np.asarray(true_K, dtype=int)
    true_F, true_xi, pred_F, pred_xi = (np.asarray(v, dtype=float) for v in (true_F, true_xi, pred_F, pred_xi))
    pred_K = np.asarray(pred_K, dtype=int)
    k_slots = np.arange(3)[None] < true_K[:, None]
    true_F = np.where(k_slots, true_F, np.nan)
    true_xi = np.where(k_slots, true_xi, np.nan)
    pred_slots = np.arange(3)[None] < pred_K[:, None]
    pred_F = np.where(pred_slots, pred_F, np.nan)
    pred_xi = np.where(pred_slots, pred_xi, np.nan)
    L = meta.L.to_numpy()
    frame = pd.DataFrame(dict(case_id=meta.case_id.to_numpy(), geometry_id=meta.geometry_id.to_numpy(),
                              L=L, material=meta.material.to_numpy(), true_K=true_K, pred_K=pred_K,
                              **(extra or {}), noise_level=level))
    for name, values in (("true_F", true_F), ("true_xi", true_xi), ("pred_F", pred_F), ("pred_xi", pred_xi)):
        for k in range(3):
            frame[f"{name}{k+1}"] = values[:, k]
    frame["sum_F_true"] = np.nansum(true_F, 1)
    frame["sum_F_pred"] = np.nansum(pred_F, 1)
    frame["sum_force_error_N"] = abs(frame.sum_F_pred - frame.sum_F_true)
    # clamp moment sum(F*a): a robust quantity even when K is ambiguous (DECISIONS Q-001)
    frame["moment_true_Nm"] = np.nansum(true_F * true_xi, 1) * L
    frame["moment_pred_Nm"] = np.nansum(pred_F * pred_xi, 1) * L
    frame["moment_error_Nm"] = abs(frame.moment_pred_Nm - frame.moment_true_Nm)
    frame["force_mae_all_N"] = abs(np.nan_to_num(pred_F) - np.nan_to_num(true_F)).mean(1)
    same = true_K == pred_K
    with np.errstate(invalid="ignore"):
        frame["force_mae_N"] = np.where(same, np.nanmean(np.where(same[:, None], abs(pred_F - true_F), 0), 1),
                                        np.nan)
        frame["position_mae_mm"] = np.where(
            same, units.m_to_mm(np.nanmean(np.where(same[:, None], abs(pred_xi - true_xi), 0), 1) * L), np.nan)
    return frame


def detection_metrics(frame, tolerance=0.05):
    """Load detection independent of K (plan 6.2): Hungarian matching on positions, a pair within
    ``tolerance`` (fraction of L) is a true positive; unmatched true / predicted loads are FN / FP."""
    tp = fp = fn = 0
    force_errors = []
    for row in frame.itertuples(index=False):
        t_xi = np.array([getattr(row, f"true_xi{k+1}") for k in range(3)])
        t_F = np.array([getattr(row, f"true_F{k+1}") for k in range(3)])
        p_xi = np.array([getattr(row, f"pred_xi{k+1}") for k in range(3)])
        p_F = np.array([getattr(row, f"pred_F{k+1}") for k in range(3)])
        t_ok, p_ok = np.isfinite(t_xi), np.isfinite(p_xi)
        t_xi, t_F, p_xi, p_F = t_xi[t_ok], t_F[t_ok], p_xi[p_ok], p_F[p_ok]
        hits = 0
        if len(t_xi) and len(p_xi):
            rows, cols = linear_sum_assignment(abs(t_xi[:, None] - p_xi[None]))
            good = abs(t_xi[rows] - p_xi[cols]) <= tolerance
            hits = int(good.sum())
            force_errors.extend(abs(t_F[rows][good] - p_F[cols][good]))
        tp += hits
        fp += len(p_xi) - hits
        fn += len(t_xi) - hits
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(tolerance_L=tolerance, precision=precision, recall=recall, f1=f1,
                matched_force_mae_N=float(np.mean(force_errors)) if force_errors else float("nan"))


def _macro_f1(truth, pred):
    return float(f1_score(truth, pred, average="macro", labels=[1, 2, 3], zero_division=0))


def summarize(frame):
    """Scores of one split. ``confusion`` has the true counts 1..3 in rows and the predicted 0..3 in columns."""
    truth, pred = frame.true_K.to_numpy(), frame.pred_K.to_numpy()
    return dict(n=len(frame), geometries=int(frame.geometry_id.nunique()),
                accuracy=float(np.mean(truth == pred)),
                macro_f1=_macro_f1(truth, pred),
                confusion=confusion_matrix(truth, pred, labels=COUNT_LABELS)[1:].tolist(),
                missing_share=float(np.mean(pred < truth)), extra_share=float(np.mean(pred > truth)),
                force_mae_all_N=float(frame.force_mae_all_N.mean()),
                force_mae_correct_K_N=float(frame.force_mae_N.mean()),
                position_mae_correct_K_mm=float(frame.position_mae_mm.mean()),
                sum_force_mae_N=float(frame.sum_force_error_N.mean()),
                sum_force_rel_error=float((frame.sum_force_error_N / frame.sum_F_true).mean()),
                moment_mae_Nm=float(frame.moment_error_Nm.mean()))


def per_k(frame):
    rows = []
    for k, group in frame.groupby("true_K"):
        rows.append(dict(K=int(k), n=len(group), accuracy=float((group.pred_K == k).mean()),
                         force_mae_all_N=float(group.force_mae_all_N.mean()),
                         force_mae_N=float(group.force_mae_N.mean()),
                         position_mae_mm=float(group.position_mae_mm.mean()),
                         sum_force_mae_N=float(group.sum_force_error_N.mean())))
    return pd.DataFrame(rows)


def threshold_sweep(frame, thresholds=THRESHOLDS):
    """Load count and force errors as a function of the activation threshold, from the raw force outputs."""
    raw = frame[["raw_F1", "raw_F2", "raw_F3"]].to_numpy()
    true_F = frame[["true_F1", "true_F2", "true_F3"]].fillna(0).to_numpy()
    truth = frame.true_K.to_numpy()
    rows = []
    for threshold in thresholds:
        active = raw >= threshold
        count = active.sum(1)
        kept = np.where(active, raw, 0.0)
        kept = np.take_along_axis(kept, np.argsort(~active, axis=1, kind="stable"), 1)
        rows.append(dict(threshold_N=float(threshold), accuracy=float(np.mean(count == truth)),
                         macro_f1=_macro_f1(truth, count), missing_share=float(np.mean(count < truth)),
                         extra_share=float(np.mean(count > truth)),
                         force_mae_all_N=float(abs(kept - true_F).mean())))
    return pd.DataFrame(rows)


def noise_sweep(model, data, split, levels, threshold=None):
    rows = []
    for level in levels:
        frame = predict_split(model, data, split, level, threshold)
        s = summarize(frame)
        rows.append(dict(noise_level=level, accuracy=s["accuracy"], macro_f1=s["macro_f1"],
                         detection_f1=detection_metrics(frame)["f1"], force_mae_all_N=s["force_mae_all_N"],
                         force_mae_N=s["force_mae_correct_K_N"], position_mae_mm=s["position_mae_correct_K_mm"],
                         sum_force_mae_N=s["sum_force_mae_N"], moment_mae_Nm=s["moment_mae_Nm"]))
    return pd.DataFrame(rows)


def field_errors(frame, data, cfg, max_cases=None, seed=0):
    """Virtual Sensing A: fields from the predicted loads vs reference fields of the dataset.

    Returns per-case errors (all grid points and points without a sensor of the base layout) and the
    error profile along the beam (mean absolute error per grid point).
    """
    sel = np.arange(len(frame))
    if max_cases and len(frame) > max_cases:
        sel = np.sort(np.random.default_rng(seed).choice(len(frame), max_cases, replace=False))
    position = {cid: i for i, cid in enumerate(data.frame.case_id)}
    rows_in_dataset = np.array([position[c] for c in frame.case_id.iloc[sel]])
    with np.load(data.source / "fields.npz") as fields:
        xi_grid = fields["field_xi"]
        w_ref = fields["field_w"][rows_in_dataset]
        s_ref = fields["field_sigma"][rows_in_dataset]
    layout = layout_from_config(cfg)
    unseen = ~np.isclose(xi_grid[:, None], layout.xi[layout.has_w | layout.has_eps][None]).any(axis=1)
    w_pred = np.zeros_like(w_ref)
    s_pred = np.zeros_like(s_ref)
    for j, i in enumerate(sel):
        r = data.frame.iloc[rows_in_dataset[j]]
        row = frame.iloc[i]
        k = int(row.pred_K)
        F = [row[f"pred_F{n+1}"] for n in range(k)]
        xi = [row[f"pred_xi{n+1}"] for n in range(k)]
        case = BeamCase.from_xi(BeamGeometry(r.L, r.b, r.h0, r.h1, r.h2), Material(r.material, r.E, r.fy), F, xi)
        response = solve_forward(case, x_eval=xi_grid * r.L)
        w_pred[j], s_pred[j] = response.w, response.sigma_top
    w_err = units.m_to_mm(w_pred - w_ref)
    s_err = units.pa_to_mpa(s_pred - s_ref)
    w_peak = units.m_to_mm(abs(w_ref).max(1))
    s_peak = units.pa_to_mpa(abs(s_ref).max(1))
    per_case = pd.DataFrame(dict(
        case_id=frame.case_id.iloc[sel].to_numpy(), true_K=frame.true_K.iloc[sel].to_numpy(),
        pred_K=frame.pred_K.iloc[sel].to_numpy(),
        w_rmse_mm=np.sqrt((w_err**2).mean(1)), w_rmse_unseen_mm=np.sqrt((w_err[:, unseen]**2).mean(1)),
        sigma_rmse_MPa=np.sqrt((s_err**2).mean(1)), sigma_rmse_unseen_MPa=np.sqrt((s_err[:, unseen]**2).mean(1)),
        w_rel_error=np.sqrt((w_err**2).mean(1)) / w_peak, sigma_rel_error=np.sqrt((s_err**2).mean(1)) / s_peak,
        w_max_error_pct=100 * (units.m_to_mm(abs(w_pred).max(1)) - w_peak) / w_peak,
        sigma_max_error_pct=100 * (units.pa_to_mpa(abs(s_pred).max(1)) - s_peak) / s_peak))
    profile = pd.DataFrame(dict(xi=xi_grid, w_mae_mm=abs(w_err).mean(0), sigma_mae_MPa=abs(s_err).mean(0),
                                w_rel_mae=(abs(w_err) / w_peak[:, None]).mean(0),
                                sigma_rel_mae=(abs(s_err) / s_peak[:, None]).mean(0), sensor=~unseen))
    summary = dict(n=len(sel), w_rmse_mm=float(np.sqrt((w_err**2).mean())),
                   w_rmse_unseen_mm=float(np.sqrt((w_err[:, unseen]**2).mean())),
                   sigma_rmse_MPa=float(np.sqrt((s_err**2).mean())),
                   sigma_rmse_unseen_MPa=float(np.sqrt((s_err[:, unseen]**2).mean())),
                   w_rel_error_median=float(per_case.w_rel_error.median()),
                   sigma_rel_error_median=float(per_case.sigma_rel_error.median()),
                   w_max_abs_error_pct_median=float(per_case.w_max_error_pct.abs().median()),
                   sigma_max_abs_error_pct_median=float(per_case.sigma_max_error_pct.abs().median()))
    return per_case, profile, summary


def compute_load_evaluation(checkpoint, cfg, source, split, level, max_field_cases=600, threshold=None):
    """Evaluation of one checkpoint on a frozen split, without caching.

    ``threshold`` [N] overrides the activation threshold stored with the model.
    Returns ``(result, predictions, field_cases)``: the JSON-serialisable bundle used by the app and the CLI,
    one row per case with the predicted loads, and per-case Virtual Sensing errors.
    """
    from beam_project.data.dataset import LoadData
    from beam_project.models.load_identifier import load_model

    torch.set_num_threads(2)
    model, prep = load_model(checkpoint)
    data = LoadData(source, cfg)
    if prep != data.prep:
        raise ValueError("checkpoint preprocessing differs from the selected dataset")
    threshold = model.activation_threshold if threshold is None else float(threshold)
    frame = predict_split(model, data, split, level, threshold)
    field_cases, profile, field = field_errors(frame, data, cfg, max_field_cases)
    result = dict(split=split, level=level, source=str(source), activation_threshold_N=threshold,
                  summary=summarize(frame), detection=detection_metrics(frame),
                  per_k=per_k(frame).to_dict("records"),
                  noise_sweep=noise_sweep(model, data, split, cfg["noise"]["levels"], threshold).to_dict("records"),
                  threshold_sweep=threshold_sweep(frame).to_dict("records"), field=field,
                  field_profile=profile.to_dict("records"))
    return result, frame, field_cases


def evaluate_load_model(checkpoint, cfg, source, split="val", level=None, max_field_cases=600, cache=True,
                        threshold=None):
    """Full evaluation bundle of a load-identifier checkpoint; cached next to the checkpoint.

    The cache is keyed by the checkpoint digest, so copies in the model library stay valid. Files are written
    only for the activation threshold stored with the model; other thresholds are what-if analyses.
    """
    from beam_project.models.load_identifier import load_model

    level = cfg["noise"]["base_level"] if level is None else level
    checkpoint = Path(checkpoint)
    folder = checkpoint.parent / "evaluation"
    stored_threshold = load_model(checkpoint)[0].activation_threshold
    threshold = stored_threshold if threshold is None else float(threshold)
    cache = cache and threshold == stored_threshold
    stem = f"{split}_{level:g}"
    digest = file_digest(checkpoint)
    if cache and (folder / f"{stem}.json").is_file():
        stored = json.loads((folder / f"{stem}.json").read_text(encoding="utf-8"))
        if stored.get("checkpoint_sha1") == digest and stored.get("version") == EVALUATION_VERSION \
                and (folder / f"{stem}_predictions.parquet").is_file():
            stored["predictions"] = pd.read_parquet(folder / f"{stem}_predictions.parquet")
            return _tables(stored)
    result, frame, _ = compute_load_evaluation(checkpoint, cfg, source, split, level, max_field_cases, threshold)
    result.update(version=EVALUATION_VERSION, checkpoint_sha1=digest)
    if cache:
        folder.mkdir(exist_ok=True)
        (folder / f"{stem}.json").write_text(json.dumps(result, indent=2, default=json_default), encoding="utf-8")
        frame.to_parquet(folder / f"{stem}_predictions.parquet", index=False)
    result["predictions"] = frame
    return _tables(result)


def _tables(result):
    for key in ("per_k", "noise_sweep", "threshold_sweep", "field_profile"):
        result[key] = pd.DataFrame(result[key])
    return result


def json_default(value):
    if isinstance(value, (np.integer, np.bool_)):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(type(value))
