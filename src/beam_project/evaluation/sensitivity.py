"""How the identifier reacts when one hidden load is moved or scaled (interactive playground)."""
import numpy as np
import pandas as pd

from beam_project.data.noise import make_observation
from beam_project.evaluation.model_metrics import match_loads
from beam_project.physics.sensors import clean_all_candidates


def sweep_load(model, prep, case, layout, scales, level, seed, load_index, parameter, values, n_fail=0,
               threshold=None):
    """Re-identify the loads for each value of F_i (``parameter='F'``) or x_i in metres (``'x'``).

    Every point reuses the same noise seed, so differences come from the load change only.
    The swept load is compared with the predicted load matched to it by the Hungarian assignment.
    """
    from beam_project.models.load_identifier import identify

    rows = []
    for value in values:
        F, x = case.load_F.copy(), case.load_x.copy()
        if parameter == "F":
            F[load_index] = value
        else:
            x[load_index] = value
        if not 0 <= x[load_index] <= case.geometry.L:
            continue
        variant = case.with_loads(F, x / case.geometry.L)
        target = int(np.argsort(x, kind="stable").tolist().index(load_index))
        w, eps = clean_all_candidates(variant, prep["sensor_xi"])
        obs = make_observation(w, eps, layout, level, scales, np.random.default_rng(seed), n_fail=n_fail)
        pred = identify(model, prep, case.geometry, case.material, obs, threshold)
        true_idx, pred_idx = match_loads(variant.load_F, variant.load_xi, pred.F, pred.xi)
        hit = np.flatnonzero(true_idx == target)
        matched = pred_idx[hit[0]] if hit.size else None
        rows.append(dict(value=value, true_K=variant.K, pred_K=pred.K,
                         **{f"raw_F{i+1}": f for i, f in enumerate(pred.extra["raw_F"])},
                         true_F=variant.load_F[target], true_x=variant.load_x[target],
                         pred_F=pred.F[matched] if matched is not None else np.nan,
                         pred_x=pred.xi[matched] * case.geometry.L if matched is not None else np.nan,
                         sum_F_true=variant.load_F.sum(), sum_F_pred=pred.F.sum()))
    return pd.DataFrame(rows)
