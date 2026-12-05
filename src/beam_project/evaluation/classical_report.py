"""Classical inverse methods on the frozen S8 observations used by the ANN (plan stages 5A and 5B).

    PYTHONPATH=src python -m beam_project.evaluation.classical_report --out reports/classical_inverse

Every setting is chosen on the validation split; the test split is evaluated once with frozen settings.

1. 5A tuning (validation, 81 grid points): NNLS and L1 penalties x group mass threshold x merge distance,
   chosen by the mean macro F1 of K over the four noise levels.
2. 5A grid resolution (validation): accuracy and time for 21-321 grid points; the smallest grid within
   0.005 macro F1 of the best one is kept.
3. 5B (validation): fits for K = 1, 2, 3 from deterministic starts and the 5A start with fixed evaluation
   limits; the K selection rule (known or estimated noise) and its penalty are chosen; effect of the
   number of starts and convergence statistics.
4. Test: 5A and 5B with frozen settings at every noise level, the oracle-K experiment (same fits, true K
   given) and the ANN baseline on the same cases.
5. Time: a separate sequential pass (one process, one BLAS thread) on test geometries; the first
   measurement of a geometry builds the influence matrix (cold cache), later ones reuse it.

Writes ``report.md``, ``summary.json``, ``predictions.parquet`` (test, every method and noise level),
PNG figures and ``run_metadata.json``.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from beam_project.config import derive_rng, load_config, save_run_metadata
from beam_project.data.noise import NoiseScales
from beam_project.evaluation.model_metrics import detection_metrics, json_default, prediction_frame, summarize
from beam_project.inverse import continuous_solver as cs
from beam_project.inverse import grid_solver as gs
from beam_project.physics.sensors import active_vector, layout_from_config
from beam_project.schemas import BeamCase, BeamGeometry, Material, SensorObservation

GRID_SIZES = (21, 41, 81, 161, 321)
LAMBDAS = (0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)
THRESHOLDS = (0.0, 0.05, 0.1, 0.2, 0.3)
MERGES = (0.06, 0.12, 0.18)
PENALTIES = (0, 1, 2, 4, 8, 16, 32, 64, 128)
RULES = ("known", "estimated")
SUBSET_STREAM = 55
SUCCESS_TOL = dict(F_N=1.0, xi=0.005)  # stage-5 completion check (noise-free, K = 1)
METHODS = {"grid": "Siatka (5A)", "cont": "Dopasowanie ciągłe (5B)", "oracle": "Oracle K (5B, podane K)",
           "cont_alt": "Dopasowanie ciągłe (5B, druga reguła K)", "ann": "ANN"}
_LIMITS = None


# ----------------------------------------------------------------------------------------------- jobs
def _init_worker():
    global _LIMITS
    _LIMITS = threadpool_limits(1)


def _setup(job):
    g = job["geometry"]
    geometry = BeamGeometry(g["L"], g["b"], g["h0"], g["h1"], g["h2"])
    material = Material(g["material"], g["E"], g["fy"])
    layout = layout_from_config(job["cfg"])
    scales = NoiseScales(job["scales"]["s_w"], job["scales"]["s_eps"])
    return geometry, material, layout, scales, job["cfg"]["domain"]


def _obs(layout, reading, level):
    return SensorObservation(layout, *reading, noise_level=level)


def _pad(values):
    out = np.full(3, np.nan)
    out[:len(values)] = values
    return out


def _grid_record(case_id, level, groups, template, layout, obs, scales, domain, cache):
    if not groups:
        return dict(case_id=case_id, level=level, K=0, F=_pad([]), xi=_pad([]), residual=np.nan)
    positions = tuple(round(x, 12) for _, x in groups)
    if positions not in cache:
        values, fun, _ = gs.refit_values(template, layout.xi, obs, scales, np.array(positions), domain)
        cache[positions] = values, float(np.sqrt(np.mean(fun**2)))
    values, residual = cache[positions]
    return dict(case_id=case_id, level=level, K=len(positions), F=_pad(values), xi=_pad(positions), residual=residual)


def grid_tuning_job(job):
    """All weight solvers x postprocessing variants at 81 grid points."""
    geometry, material, layout, scales, domain = _setup(job)
    template = BeamCase(geometry, material)
    grid = gs.load_grid(domain, 81)
    influence = gs.InfluenceMatrix.build(template, layout.xi, grid)
    rows = []
    for case in job["cases"]:
        for level, reading in case["obs"].items():
            obs = _obs(layout, reading, level)
            A, y = influence.rows(obs, scales), active_vector(obs, scales.s_w, scales.s_eps)
            cache = {}
            for lam in LAMBDAS:
                weights, _ = gs.solve_weights(A, y, lam)
                for thr in THRESHOLDS:
                    for merge in MERGES:
                        groups = gs.group_loads(weights, grid, thr, merge, 3)
                        rows.append(dict(lam=lam, rel_threshold=thr, merge_distance=merge,
                                         **_grid_record(case["case_id"], level, groups, template, layout, obs,
                                                        scales, domain, cache)))
    return rows


def grid_resolution_job(job):
    """Tuned postprocessing for every grid size; build and solve times per case."""
    geometry, material, layout, scales, domain = _setup(job)
    template = BeamCase(geometry, material)
    p = job["grid_params"]
    rows = []
    for n_grid in GRID_SIZES:
        grid = gs.load_grid(domain, n_grid)
        influence = gs.InfluenceMatrix.build(template, layout.xi, grid)
        for case in job["cases"]:
            for level, reading in case["obs"].items():
                obs = _obs(layout, reading, level)
                start = time.perf_counter()
                weights, _ = gs.solve_weights(influence.rows(obs, scales), active_vector(obs, scales.s_w, scales.s_eps),
                                              p["lam"])
                groups = gs.group_loads(weights, grid, p["rel_threshold"], p["merge_distance"], p["max_loads"])
                record = _grid_record(case["case_id"], level, groups, template, layout, obs, scales, domain, {})
                rows.append(dict(n_grid=n_grid, build_s=influence.build_time_s, solve_s=time.perf_counter() - start,
                                 **record))
    return rows


def continuous_job(job):
    """5A prediction with the frozen settings and every 5B fit (per K and start) for each case and level."""
    geometry, material, layout, scales, domain = _setup(job)
    influence = None
    rows = []
    for case in job["cases"]:
        for level, reading in case["obs"].items():
            obs = _obs(layout, reading, level)
            try:
                grid = gs.grid_fit(geometry, material, obs, scales, domain, influence=influence, **job["grid_params"])
                influence = grid.extra.pop("influence")
                grid_row = dict(K=grid.K, F=_pad(grid.F), xi=_pad(grid.xi), residual=grid.residual)
            except ValueError:
                grid, grid_row = None, dict(K=0, F=_pad([]), xi=_pad([]), residual=np.nan)
            candidates = cs.fit_candidates(geometry, material, obs, scales, domain, grid, None,
                                           job["n_starts"], job["max_nfev"])
            fits = {K: dict(time_s=c["time_s"],
                            starts=[(f["start"], f["success"], f["status"], f["rms"], f["nfev"], f["F"], f["xi"])
                                    for f in c["fits"]]) for K, c in candidates.items()}
            rows.append(dict(case_id=case["case_id"], level=level, n_obs=int(obs.mask_w.sum() + obs.mask_eps.sum()),
                             grid=grid_row, fits=fits))
    return rows


def _run_jobs(function, jobs, workers):
    rows = []
    if workers <= 1:
        _init_worker()
        for job in jobs:
            rows.extend(function(job))
        return rows
    with ProcessPoolExecutor(workers, initializer=_init_worker) as pool:
        for part in pool.map(function, jobs):
            rows.extend(part)
    return rows


# ------------------------------------------------------------------------------------- evaluation
class Split:
    """Subset of whole geometries of one split with its frozen observations and truth."""

    def __init__(self, data, cfg, split, n_geometries, levels):
        frame = data.frame
        groups = sorted(frame.loc[frame.split == split, "geometry_id"].unique())
        chosen = set(derive_rng(cfg["seeds"]["split"], SUBSET_STREAM).permutation(groups)[:n_geometries])
        rows = np.flatnonzero((frame.split == split) & frame.geometry_id.isin(chosen))
        self.meta = frame.iloc[rows].reset_index(drop=True)
        self.true_K = self.meta.K.to_numpy()
        self.true_F = data.forces.numpy()[rows].astype(float)
        self.true_xi = data.xis.numpy()[rows].astype(float)
        self.levels = list(levels)
        readings = {}
        for level in self.levels:
            idx, w, eps, mw, me = data.frozen_observations(split, level)
            where = np.searchsorted(idx, rows)
            readings[level] = (w[where], eps[where], mw[where], me[where])
        self.jobs_cases = []
        for gid, part in self.meta.groupby("geometry_id", sort=False):
            first = part.iloc[0]
            cases = [dict(case_id=r.case_id, obs={lvl: tuple(a[i] for a in readings[lvl]) for lvl in self.levels})
                     for i, r in zip(part.index, part.itertuples())]
            self.jobs_cases.append((dict(L=first.L, b=first.b, h0=first.h0, h1=first.h1, h2=first.h2,
                                         material=first.material, E=first.E, fy=first.fy), cases))

    def jobs(self, cfg, scales, **extra):
        return [dict(geometry=g, cases=c, cfg=cfg, scales=scales, **extra) for g, c in self.jobs_cases]

    def frame(self, preds, level, extra=None):
        """``preds``: DataFrame with case_id, K, F (3,), xi (3,) for one level -> prediction frame."""
        preds = preds.set_index("case_id").loc[self.meta.case_id]
        return prediction_frame(self.meta, self.true_K, self.true_F, self.true_xi, preds.K.to_numpy(),
                                np.stack(preds.F.to_numpy()), np.stack(preds.xi.to_numpy()), level, extra)


def scores(frame, detection=True):
    s = summarize(frame)
    out = dict(n=s["n"], accuracy=s["accuracy"], macro_f1=s["macro_f1"], force_mae_N=s["force_mae_correct_K_N"],
               position_mae_mm=s["position_mae_correct_K_mm"], sum_force_mae_N=s["sum_force_mae_N"],
               moment_mae_Nm=s["moment_mae_Nm"], no_solution=float(np.mean(frame.pred_K == 0)),
               confusion=confusion_matrix(frame.true_K, frame.pred_K, labels=[0, 1, 2, 3])[1:].tolist())
    if detection:
        d = detection_metrics(frame)
        out.update(detection_precision=d["precision"], detection_recall=d["recall"], detection_f1=d["f1"],
                   detection_force_mae_N=d["matched_force_mae_N"])
    return out


def candidates_from(fits, n_obs, n_det=None, use_grid=True):
    """Candidate structure of :func:`continuous_solver.fit_candidates` from stored fits, optionally with only
    the first ``n_det`` deterministic starts and with or without the 5A start."""
    out = {}
    for K, entry in fits.items():
        starts = [s for s in entry["starts"] if s[0] == "deterministic"][:n_det]
        if use_grid:
            starts += [s for s in entry["starts"] if s[0] == "grid"]
        valid = [s for s in starts if s[1] and np.isfinite(s[3])]
        best = min(valid, key=lambda s: s[3]) if valid else None
        out[K] = dict(best=dict(F=best[5], xi=best[6], rms=best[3]) if best else None,
                      rss=n_obs * best[3]**2 if best else np.inf, n_converged=len(valid))
    return out


def continuous_predictions(records, rule, penalty, noise_floor, n_det=None, use_grid=True, oracle_K=None):
    rows = []
    for r in records:
        cands = candidates_from(r["fits"], r["n_obs"], n_det, use_grid)
        if oracle_K is not None:
            K = oracle_K[r["case_id"]] if cands.get(oracle_K[r["case_id"]], {}).get("best") else None
        else:
            K = cs.select_K(cands, r["n_obs"], rule, penalty, r["level"], noise_floor)
        best = cands[K]["best"] if K else None
        rows.append(dict(case_id=r["case_id"], level=r["level"], K=K or 0,
                         F=_pad(best["F"] if best else []), xi=_pad(best["xi"] if best else []),
                         residual=best["rms"] if best else np.nan))
    return pd.DataFrame(rows)


def by_level(split, preds, detection=True):
    return {level: scores(split.frame(part, level), detection) for level, part in preds.groupby("level")}


def mean_f1(per_level):
    return float(np.mean([s["macro_f1"] for s in per_level.values()]))


# ------------------------------------------------------------------------------------------- run
def run(cfg, source, out, n_val, n_test, n_timing, workers, ann_model=None):
    from beam_project.data.dataset import LoadData

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data = LoadData(source, cfg)
    scales = dict(s_w=data.prep["scales"]["s_w"], s_eps=data.prep["scales"]["s_eps"])
    levels = cfg["noise"]["levels"]
    val = Split(data, cfg, "val", n_val, levels)
    test = Split(data, cfg, "test", n_test, levels)
    summary = dict(source=Path(source).as_posix(), layout=layout_from_config(cfg).layout_id, noise_levels=levels,
                   val=dict(geometries=n_val, cases=len(val.meta)), test=dict(geometries=n_test, cases=len(test.meta)),
                   workers=workers)
    clock = time.perf_counter()

    # 1. 5A tuning on validation
    tuning = pd.DataFrame(_run_jobs(grid_tuning_job, val.jobs(cfg, scales), workers))
    variants = []
    for key, part in tuning.groupby(["lam", "rel_threshold", "merge_distance"]):
        per_level = by_level(val, part, detection=False)
        variants.append(dict(lam=key[0], rel_threshold=key[1], merge_distance=key[2], macro_f1=mean_f1(per_level),
                             sum_force_mae_N=float(np.mean([s["sum_force_mae_N"] for s in per_level.values()])),
                             no_solution=float(np.mean([s["no_solution"] for s in per_level.values()]))))
    variants = pd.DataFrame(variants).sort_values(["macro_f1", "sum_force_mae_N"], ascending=[False, True])
    best = variants.iloc[0]
    grid_params = dict(n_grid=81, lam=float(best.lam), rel_threshold=float(best.rel_threshold),
                       merge_distance=float(best.merge_distance), max_loads=3)
    methods = variants.groupby("lam", as_index=False).macro_f1.max()
    heatmap = variants[variants.lam == best.lam]
    print(f"[5A tuning] {grid_params} macro F1 {best.macro_f1:.3f} ({time.perf_counter() - clock:.0f} s)", flush=True)

    # 2. grid resolution on validation
    resolution_rows = pd.DataFrame(_run_jobs(grid_resolution_job, val.jobs(cfg, scales, grid_params=grid_params),
                                             workers))
    resolution = []
    for n_grid, part in resolution_rows.groupby("n_grid"):
        per_level = by_level(val, part)
        resolution.append(dict(n_grid=int(n_grid), macro_f1=mean_f1(per_level),
                               detection_f1=float(np.mean([s["detection_f1"] for s in per_level.values()])),
                               position_mae_mm=float(np.mean([s["position_mae_mm"] for s in per_level.values()])),
                               force_mae_N=float(np.mean([s["force_mae_N"] for s in per_level.values()])),
                               build_ms_median=1e3 * float(part.drop_duplicates("case_id").build_s.median()),
                               solve_ms_median=1e3 * float(part.solve_s.median()),
                               solve_ms_p95=1e3 * float(part.solve_s.quantile(.95))))
    resolution = pd.DataFrame(resolution)
    grid_params["n_grid"] = int(resolution[resolution.macro_f1 >= resolution.macro_f1.max() - 0.005].n_grid.min())
    print(f"[5A resolution] n_grid={grid_params['n_grid']} ({time.perf_counter() - clock:.0f} s)", flush=True)

    # 3. 5B on validation
    limits = dict(n_starts=cs.DEFAULTS["n_starts"], max_nfev=cs.DEFAULTS["max_nfev"])
    val_fits = _run_jobs(continuous_job, val.jobs(cfg, scales, grid_params=grid_params, **limits), workers)
    floor = cs.DEFAULTS["noise_floor"]
    selection = []
    for rule in RULES:
        for penalty in PENALTIES:
            per_level = by_level(val, continuous_predictions(val_fits, rule, penalty, floor), detection=False)
            for level, s in per_level.items():
                selection.append(dict(rule=rule, penalty=penalty, noise_level=level, macro_f1=s["macro_f1"],
                                      accuracy=s["accuracy"], sum_force_mae_N=s["sum_force_mae_N"]))
    selection = pd.DataFrame(selection)
    ranking = selection.groupby(["rule", "penalty"], as_index=False).agg(macro_f1=("macro_f1", "mean"),
                                                                       sum_force_mae_N=("sum_force_mae_N", "mean"))
    ranking = ranking.sort_values(["macro_f1", "sum_force_mae_N"], ascending=[False, True])
    chosen = dict(rule=ranking.iloc[0].rule, penalty=float(ranking.iloc[0].penalty), noise_floor=floor)
    other_rule = [r for r in RULES if r != chosen["rule"]][0]
    other = ranking[ranking.rule == other_rule].iloc[0]
    chosen_other = dict(rule=other_rule, penalty=float(other.penalty), noise_floor=floor)
    truth_K = dict(zip(val.meta.case_id, val.true_K))
    multistart = []
    for use_grid in (False, True):
        for n_det in range(1, limits["n_starts"] + 1):
            preds = continuous_predictions(val_fits, chosen["rule"], chosen["penalty"], floor, n_det, use_grid)
            found = []
            for r in val_fits:
                K = truth_K[r["case_id"]]
                full = candidates_from(r["fits"], r["n_obs"])[K]["rss"] if K in r["fits"] else np.inf
                part = candidates_from(r["fits"], r["n_obs"], n_det, use_grid)[K]["rss"] if K in r["fits"] else np.inf
                found.append(part <= full * (1 + 1e-6) + 1e-12)
            multistart.append(dict(n_starts=n_det, grid_start=use_grid, best_found=float(np.mean(found)),
                                   macro_f1=mean_f1(by_level(val, preds, detection=False))))
    multistart = pd.DataFrame(multistart)
    print(f"[5B validation] {chosen} ({time.perf_counter() - clock:.0f} s)", flush=True)

    # 4. test with frozen settings
    test_fits = _run_jobs(continuous_job, test.jobs(cfg, scales, grid_params=grid_params, **limits), workers)
    test_truth = dict(zip(test.meta.case_id, test.true_K))
    predictions = {
        "grid": pd.DataFrame([dict(case_id=r["case_id"], level=r["level"], **r["grid"]) for r in test_fits]),
        "cont": continuous_predictions(test_fits, **chosen),
        "oracle": continuous_predictions(test_fits, None, None, None, oracle_K=test_truth),
        "cont_alt": continuous_predictions(test_fits, **chosen_other),
    }
    if ann_model is not None and Path(ann_model).is_file():
        predictions["ann"] = ann_predictions(ann_model, data, test, levels)
    results, frames = [], []
    for key, preds in predictions.items():
        for level, part in preds.groupby("level"):
            frame = test.frame(part, level, extra=dict(residual=part.set_index("case_id").loc[test.meta.case_id]
                                                       .residual.to_numpy()))
            frame.insert(0, "method", METHODS[key])
            frames.append(frame)
            results.append(dict(method=METHODS[key], noise_level=level, **scores(frame),
                                residual_median=float(frame.residual.median())))
    results = pd.DataFrame(results)
    print(f"[test] done ({time.perf_counter() - clock:.0f} s)", flush=True)

    convergence = convergence_stats({"val": val_fits, "test": test_fits})
    completion = completion_check(pd.concat(frames))
    timing = timing_pass(test, cfg, scales, grid_params, limits, chosen, n_timing)

    summary.update(grid_params=grid_params, continuous_limits=limits, k_rule=chosen, k_rule_other=chosen_other,
                   grid_tuning=variants.to_dict("records"), grid_resolution=resolution.to_dict("records"),
                   k_selection=selection.to_dict("records"), multistart=multistart.to_dict("records"),
                   convergence=convergence, test_results=results.to_dict("records"), completion_check=completion,
                   timing=timing, runtime_s=time.perf_counter() - clock)
    pd.concat(frames).to_parquet(out / "predictions.parquet", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=json_default), encoding="utf-8")
    figures(out, methods, heatmap, grid_params, resolution, selection, chosen, multistart, results, timing, cfg)
    (out / "report.md").write_text(markdown(summary, results, resolution, ranking, multistart, cfg), encoding="utf-8")
    return summary


def ann_predictions(checkpoint, data, split, levels):
    import torch

    from beam_project.evaluation.model_metrics import predict_split
    from beam_project.models.load_identifier import load_model

    torch.set_num_threads(2)
    model, prep = load_model(checkpoint)
    if prep != data.prep:
        raise ValueError("checkpoint preprocessing differs from the selected dataset")
    rows = []
    ids = set(split.meta.case_id)
    for level in levels:
        frame = predict_split(model, data, "test", level)
        frame = frame[frame.case_id.isin(ids)]
        for r in frame.itertuples():
            rows.append(dict(case_id=r.case_id, level=level, K=int(r.pred_K),
                             F=np.array([r.pred_F1, r.pred_F2, r.pred_F3]),
                             xi=np.array([r.pred_xi1, r.pred_xi2, r.pred_xi3]), residual=np.nan))
    return pd.DataFrame(rows)


def convergence_stats(fits_by_split):
    out = {}
    for split, records in fits_by_split.items():
        starts = [s for r in records for entry in r["fits"].values() for s in entry["starts"]]
        no_K = [K for r in records for K, entry in r["fits"].items() if not any(s[1] for s in entry["starts"])]
        out[split] = dict(
            fits=len(starts), converged=float(np.mean([s[1] for s in starts])),
            evaluation_limit_reached=float(np.mean([s[2] == 0 for s in starts])),
            nfev_median=float(np.median([s[4] for s in starts])), nfev_max=int(max(s[4] for s in starts)),
            status_counts={int(k): int(v) for k, v in zip(*np.unique([s[2] for s in starts], return_counts=True))},
            K_without_converged_start=len(no_K), cases_without_solution=int(sum(
                not any(s[1] for e in r["fits"].values() for s in e["starts"]) for r in records)),
            best_from_grid_start=float(np.mean([
                min((s for s in e["starts"] if s[1]), key=lambda s: s[3])[0] == "grid"
                for r in records for e in r["fits"].values() if any(s[1] for s in e["starts"])])),
            time_per_case_s_median=float(np.median([sum(e["time_s"] for e in r["fits"].values()) for r in records])))
    return out


def completion_check(frames):
    """Noise-free single loads: share of test cases with |dF| <= 1 N and |dxi| <= 0.005 (plan stage 5)."""
    part = frames[(frames.noise_level == 0) & (frames.true_K == 1)]
    out = dict(tolerance=SUCCESS_TOL, cases=int(part.case_id.nunique()))
    for method, rows in part.groupby("method"):
        ok = ((rows.pred_K == 1) & (abs(rows.pred_F1 - rows.true_F1) <= SUCCESS_TOL["F_N"])
              & (abs(rows.pred_xi1 - rows.true_xi1) <= SUCCESS_TOL["xi"]))
        out[method] = dict(success=float(ok.mean()), correct_K=float((rows.pred_K == 1).mean()),
                           max_F_error_N=float(abs(rows.pred_F1 - rows.true_F1).max()),
                           max_xi_error=float(abs(rows.pred_xi1 - rows.true_xi1).max()))
    return out


def timing_pass(split, cfg, scales, grid_params, limits, chosen, n_geometries):
    """Sequential timing at the base noise level: cold (first measurement of a geometry, influence matrix
    built) and warm (cache reused) 5A, and the 5B fits (no cache)."""
    level = cfg["noise"]["base_level"]
    domain = cfg["domain"]
    layout = layout_from_config(cfg)
    noise = NoiseScales(scales["s_w"], scales["s_eps"])
    jobs = split.jobs(cfg, scales)[:n_geometries]
    times = dict(build=[], grid_cold=[], grid_warm=[], continuous=[], b2_total=[])
    with threadpool_limits(1):
        g, m, *_ = _setup(jobs[0])
        warmup = _obs(layout, jobs[0]["cases"][0]["obs"][level], level)
        cs.continuous_fit(g, m, warmup, noise, domain, level, gs.grid_fit(g, m, warmup, noise, domain, **grid_params))
        for job in jobs:
            geometry, material, *_ = _setup(job)
            influence = None
            for case in job["cases"]:
                obs = _obs(layout, case["obs"][level], level)
                start = time.perf_counter()
                grid = gs.grid_fit(geometry, material, obs, noise, domain, influence=influence, **grid_params)
                elapsed = time.perf_counter() - start
                if influence is None:
                    times["grid_cold"].append(elapsed)
                    times["build"].append(grid.extra["influence"].build_time_s)
                else:
                    times["grid_warm"].append(elapsed)
                influence = grid.extra["influence"]
                start = time.perf_counter()
                cs.continuous_fit(geometry, material, obs, noise, domain, level, grid, **chosen, **limits)
                times["continuous"].append(time.perf_counter() - start)
                times["b2_total"].append(times["continuous"][-1] + elapsed)
    stats = {k: dict(n=len(v), median_ms=1e3 * float(np.median(v)), p95_ms=1e3 * float(np.quantile(v, .95)))
             for k, v in times.items() if v}
    return dict(noise_level=level, geometries=len(jobs), stats=stats, samples_s=times)


# ---------------------------------------------------------------------------------------- outputs
def figures(out, methods, heatmap, grid_params, resolution, selection, chosen, multistart, results, timing, cfg):
    from beam_project.visualization import classical_charts as charts

    base = cfg["noise"]["base_level"]
    labels = {"build": "Macierz wpływu (cache)", "grid_cold": "5A, pierwsza geometria", "grid_warm": "5A, cache",
              "continuous": "5B, dopasowania K=1..3", "b2_total": "5B razem z 5A (cache)"}
    sweep = results[results.method != METHODS["cont_alt"]]
    base_rows = results[(results.noise_level == base) & (results.method != METHODS["cont_alt"])]
    figs = {
        "grid_tuning.png": charts.grid_tuning_figure(methods, heatmap, grid_params),
        "grid_resolution.png": charts.resolution_figure(resolution),
        "k_selection.png": charts.k_selection_figure(selection, chosen),
        "multistart.png": charts.multistart_figure(multistart),
        "noise_sweep.png": charts.noise_sweep_figure(sweep),
        "confusion.png": charts.confusion_figure(dict(zip(base_rows.method, base_rows.confusion))),
        "timing.png": charts.timing_figure({labels[k]: v for k, v in timing["samples_s"].items() if v}),
    }
    for name, fig in figs.items():
        fig.savefig(out / name, dpi=120)


def _f(value, fmt="{:.3f}"):
    return "—" if value is None or (isinstance(value, float) and not np.isfinite(value)) else fmt.format(value)


def markdown(s, results, resolution, ranking, multistart, cfg):
    base = cfg["noise"]["base_level"]
    gp, rule = s["grid_params"], s["k_rule"]
    rule_names = {"known": "znany poziom szumu", "estimated": "szum estymowany z residuum największego K"}
    t = s["timing"]["stats"]
    conv = s["convergence"]
    solver = "NNLS" if gp["lam"] == 0 else "L1, λ={:g}".format(gp["lam"])
    L = [
        "# Klasyczne metody odwrotne (Etapy 5A i 5B)",
        "",
        f"Zamrożone obserwacje `{s['layout']}` z `{s['source']}/prepared/` (te same co dla ANN, "
        "`LoadData.frozen_observations`). Podzbiór całych geometrii wylosowany stałym seedem: "
        f"walidacja {s['val']['geometries']} geometrii ({s['val']['cases']} przypadków), test {s['test']['geometries']} "
        f"geometrii ({s['test']['cases']} przypadków), poziomy szumu {', '.join(f'{v:.0%}' for v in s['noise_levels'])}. "
        "Wszystkie ustawienia wybrano na walidacji; test oceniono raz, z zamrożonymi ustawieniami. "
        "Kanały są skalowane przez `s_w` i `s_eps` z treningu (macierz `W` z planu), więc każdy kanał ma "
        "to samo odchylenie szumu. Odtworzenie: `PYTHONPATH=src python -m beam_project.evaluation.classical_report`.",
        "",
        "## Wyniki na teście",
        "",
        f"Szum {base:.0%} (poziom bazowy, jak w raporcie ANN). Siły i położenia liczone tylko dla przypadków z trafnym K "
        "(udział = trafność K). Detekcja: dopasowanie węgierskie położeń z tolerancją 5% L (plan 6.2).",
        "",
        "| Metoda | Trafność K | Macro F1 | F1 detekcji | MAE siły [N] | MAE położenia [mm] | MAE ΣF [N] | MAE momentu [N·m] | Brak rozwiązania | Mediana residuum |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results[results.noise_level == base].itertuples():
        L.append(f"| {r.method} | {r.accuracy:.1%} | {r.macro_f1:.3f} | {r.detection_f1:.3f} | {_f(r.force_mae_N, '{:.1f}')} | "
                 f"{_f(r.position_mae_mm, '{:.1f}')} | {r.sum_force_mae_N:.1f} | {r.moment_mae_Nm:.2f} | "
                 f"{r.no_solution:.1%} | {_f(r.residual_median, '{:.4f}')} |")
    L += ["", "Wszystkie poziomy szumu (macro F1 K / F1 detekcji / MAE ΣF [N]):", "",
          "| Metoda | " + " | ".join(f"{v:.0%}" for v in s["noise_levels"]) + " |",
          "|---|" + "---|" * len(s["noise_levels"])]
    for method, rows in results.groupby("method", sort=False):
        cells = [f"{r.macro_f1:.3f} / {r.detection_f1:.3f} / {r.sum_force_mae_N:.1f}" for r in rows.itertuples()]
        L.append(f"| {method} | " + " | ".join(cells) + " |")
    L += ["", "![Szum](noise_sweep.png)", "", "![Macierze pomyłek](confusion.png)", ""]
    cc = s["completion_check"]
    L += ["### Warunek zakończenia Etapu 5", "",
          f"Przypadki testowe bez szumu z jedną siłą ({cc['cases']}); sukces, gdy K=1, |ΔF| ≤ {cc['tolerance']['F_N']:g} N "
          f"i |Δξ| ≤ {cc['tolerance']['xi']:g}.", "",
          "| Metoda | Sukces | Trafne K | Maks. |ΔF| [N] | Maks. |Δξ| |", "|---|---|---|---|---|"]
    for method, v in cc.items():
        if isinstance(v, dict) and "success" in v:
            L.append(f"| {method} | {v['success']:.1%} | {v['correct_K']:.1%} | {_f(v['max_F_error_N'], '{:.3g}')} | "
                     f"{_f(v['max_xi_error'], '{:.3g}')} |")
    L += ["", "Porażki i trudne przypadki nie są usuwane: wszystkie predykcje testu są w `predictions.parquet`.", ""]

    L += ["## 5A. Siatka obciążeń", "",
          "Macierz wpływu `A` (odpowiedzi czujników na jednostkową siłę w punktach siatki 0,15–0,95 L) jest liczona "
          "raz dla geometrii i ponownie używana (cache). Wiersze niedostępnych kanałów są usuwane. "
          "Wagi `f ≥ 0` wyznacza NNLS (λ = 0) albo NNLS z karą L1 `λ·Σf/F_ref` (Lasso z ograniczeniem dodatniości). "
          "Postprocessing: sąsiednie aktywne punkty → grupa (wypadkowa siła i położenie ważone siłą), łączenie grup "
          "bliższych niż odległość łączenia, odrzucenie grup lżejszych niż próg względem najcięższej, limit 3 "
          "najcięższych grup, ponowne dopasowanie wartości w granicach 10–250 N. Residual po postprocessingu jest zapisany "
          "w predykcjach.", "",
          f"Wybrane na walidacji (średnie macro F1 po poziomach szumu): **{solver}**, "
          f"próg masy grupy **{gp['rel_threshold']:g}**, odległość łączenia **{gp['merge_distance']:g} L**, "
          f"siatka **{gp['n_grid']}** punktów.", "",
          "![Strojenie 5A](grid_tuning.png)", "",
          "### Rozdzielczość siatki (walidacja)", "",
          "| Punkty siatki | Macro F1 | F1 detekcji | MAE położenia [mm] | MAE siły [N] | Macierz wpływu [ms] | Rozwiązanie, mediana / P95 [ms] |",
          "|---|---|---|---|---|---|---|"]
    for r in resolution.itertuples():
        L.append(f"| {r.n_grid} | {r.macro_f1:.3f} | {r.detection_f1:.3f} | {r.position_mae_mm:.1f} | {r.force_mae_N:.1f} | "
                 f"{r.build_ms_median:.1f} | {r.solve_ms_median:.2f} / {r.solve_ms_p95:.2f} |")
    L += ["", "Wybrano najmniejszą siatkę o macro F1 nie gorszym niż 0,005 od najlepszej.", "",
          "![Rozdzielczość](grid_resolution.png)", ""]

    lim = s["continuous_limits"]
    L += ["## 5B. Dopasowanie ciągłe", "",
          f"Dla każdego K ∈ {{1, 2, 3}}: `least_squares` w parametryzacji zachowującej kolejność, odstęp i domenę (D-014), "
          f"{lim['n_starts']} deterministycznych startów (stały seed na K, nigdy prawda) oraz start z rozwiązania 5A "
          f"ograniczonego do K najcięższych sił. Limit {lim['max_nfev']} wywołań modelu na start, ustalony przed testem; "
          "start, który osiągnął limit, nie jest używany. Wybór K: `RSS_K + c·K·σ²`.", "",
          f"Wybrano na walidacji: **{rule_names[rule['rule']]}**, kara **c = {rule['penalty']:g}**, numeryczna skala "
          f"szumu dla danych bez szumu {rule['noise_floor']:g}. Druga reguła ({rule_names[s['k_rule_other']['rule']]}, "
          f"najlepsze c = {s['k_rule_other']['penalty']:g}) jest w tabelach jako osobny wiersz. Reguła ze znanym szumem "
          "korzysta z informacji, której ANN nie dostaje; reguła z estymacją jej nie potrzebuje.", "",
          "| Reguła | c | Średnie macro F1 (walidacja) |", "|---|---|---|"]
    for r in ranking.groupby("rule").head(4).itertuples():
        L.append(f"| {rule_names[r.rule]} | {r.penalty:g} | {r.macro_f1:.3f} |")
    L += ["", "![Wybór K](k_selection.png)", "", "### Liczba startów (walidacja)", "",
          "| Starty deterministyczne | + start z 5A | Macro F1 | Najlepsze RSS dla prawdziwego K |", "|---|---|---|---|"]
    for r in multistart.itertuples():
        L.append(f"| {r.n_starts} | {'tak' if r.grid_start else 'nie'} | {r.macro_f1:.3f} | {r.best_found:.1%} |")
    L += ["", "![Starty](multistart.png)", "", "### Zbieżność", "",
          "| Zbiór | Dopasowania (start × K × przypadek × szum) | Zbieżne | Limit wywołań | Mediana / maks. wywołań | "
          "K bez zbieżnego startu | Przypadki bez rozwiązania | Najlepszy start = 5A |", "|---|---|---|---|---|---|---|---|"]
    for split, c in conv.items():
        L.append(f"| {split} | {c['fits']} | {c['converged']:.1%} | {c['evaluation_limit_reached']:.1%} | "
                 f"{c['nfev_median']:.0f} / {c['nfev_max']} | {c['K_without_converged_start']} | "
                 f"{c['cases_without_solution']} | {c['best_from_grid_start']:.1%} |")
    L += ["", "Statusy `least_squares` (liczba dopasowań): " + "; ".join(
        f"{split}: " + ", ".join(f"{k}: {v}" for k, v in c["status_counts"].items()) for split, c in conv.items())
        + " (0 = limit wywołań, 1 = gtol, 2 = ftol, 3 = xtol, 4 = ftol i xtol).", ""]
    L += ["### Eksperyment oracle", "",
          "Wiersz „Oracle K” używa tych samych dopasowań co 5B, ale bierze najlepsze dopasowanie dla prawdziwego K. "
          "Starty nie korzystają z prawdy. To górne oszacowanie jakości sił i położeń przy znanym K, a nie wynik metody.", ""]

    L += ["## Czas obliczeń", "",
          f"Osobny przebieg sekwencyjny: {s['timing']['geometries']} geometrii testowych × 10 pomiarów, szum "
          f"{s['timing']['noise_level']:.0%}, 1 proces, 1 wątek BLAS, po jednym rozgrzewającym wywołaniu. "
          "„Pierwsza geometria” obejmuje budowę macierzy wpływu, kolejne pomiary tej samej belki korzystają z cache. "
          "Dopasowanie ciągłe nie używa cache (każda ewaluacja to rozwiązanie belki).", "",
          "| Etap | n | Mediana [ms] | P95 [ms] |", "|---|---|---|---|"]
    names = {"build": "Budowa macierzy wpływu", "grid_cold": "5A, pierwszy pomiar geometrii",
             "grid_warm": "5A, kolejne pomiary (cache)", "continuous": "5B, dopasowania K=1..3",
             "b2_total": "5B razem z 5A"}
    for k, v in t.items():
        L.append(f"| {names[k]} | {v['n']} | {v['median_ms']:.1f} | {v['p95_ms']:.1f} |")
    L += ["", "![Czas](timing.png)", "",
          "## Uwagi", "",
          "* Liczba sił jest ograniczona fizycznie (Q-001, D-023): rozbicie siły na dwie bliskie lub dołożenie małej siły "
          "przy utwierdzeniu często mieści się w szumie. Dlatego obok trafności K podajemy ΣF, moment i detekcję z tolerancją.",
          "* Variable projection (opcjonalny punkt planu) nie jest zaimplementowana.",
          f"* Raport liczony na podzbiorze geometrii, bo 5B kosztuje ok. {conv['test']['time_per_case_s_median']:.1f} s na "
          "przypadek i poziom szumu; ANN oceniono na tych samych przypadkach.", ""]
    return "\n".join(L)


def main(argv=None):
    from beam_project.models.load_identifier import DEFAULT_MODEL

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config")
    parser.add_argument("--source", type=Path, default=Path("data/target"))
    parser.add_argument("--out", type=Path, default=Path("reports/classical_inverse"))
    parser.add_argument("--val-geometries", type=int, default=40)
    parser.add_argument("--test-geometries", type=int, default=100)
    parser.add_argument("--timing-geometries", type=int, default=5)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--ann-model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    summary = run(cfg, args.source, args.out, args.val_geometries, args.test_geometries, args.timing_geometries,
                  args.workers, args.ann_model)
    save_run_metadata(args.out, cfg, "beam_project.evaluation.classical_report",
                      extra={k: str(v) for k, v in vars(args).items()})
    print(json.dumps(dict(grid=summary["grid_params"], k_rule=summary["k_rule"],
                          runtime_s=round(summary["runtime_s"])), default=json_default))


if __name__ == "__main__":
    main()
