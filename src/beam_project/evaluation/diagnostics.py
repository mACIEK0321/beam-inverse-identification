"""Reliability information shown next to a single prediction (plan, stage 9 - first part)."""
import numpy as np
import pandas as pd

from beam_project.physics.sensors import active_vector, model_vector


def residual_rms(template, prediction, obs, scales):
    """RMS misfit on the active channels in units of the training channel RMS (s_w, s_eps)."""
    case = prediction.to_case(template)
    diff = model_vector(case, obs.layout, obs.mask_w, obs.mask_eps, scales.s_w, scales.s_eps) \
        - active_vector(obs, scales.s_w, scales.s_eps)
    return float(np.sqrt(np.mean(diff**2)))


def hypotheses(template, prediction, obs, scales, length):
    """The chosen head and the alternative heads with probabilities and residuals."""
    rows = []
    for rank, pred in enumerate([prediction, *prediction.alternatives]):
        rows.append({"Hipoteza": "wybrana" if rank == 0 else "alternatywna", "K": pred.K,
                     "P(K)": float(pred.prob_K[pred.K - 1]), "Residual RMS": residual_rms(template, pred, obs, scales),
                     "Siły [N]": ", ".join(f"{f:.0f}" for f in pred.F),
                     "Położenia [mm]": ", ".join(f"{1000 * x * length:.0f}" for x in pred.xi)})
    return pd.DataFrame(rows).sort_values("K").reset_index(drop=True)
