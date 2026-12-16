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


def network_outputs(prediction, length):
    """The three force outputs of the network and what remains of them after the activation threshold."""
    raw, threshold = prediction.extra["raw_F"], prediction.extra["threshold"]
    active = raw >= threshold
    force, position = np.zeros(len(raw)), np.zeros(len(raw))
    force[active], position[active] = prediction.F, 1000 * prediction.xi * length
    return pd.DataFrame({"Wyjście": [f"F{i+1}" for i in range(len(raw))], "Wartość z sieci [N]": raw,
                         "Stan": np.where(active, "aktywna", "nieaktywna (zerowana)"),
                         "Siła po progu [N]": force, "Położenie po progu [mm]": position})
