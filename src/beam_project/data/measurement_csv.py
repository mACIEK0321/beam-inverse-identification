"""Engineering-unit CSV contract for external sensor measurements."""
from io import StringIO

import numpy as np
import pandas as pd

from beam_project import units
from beam_project.schemas import SensorLayout, SensorObservation

COLUMNS = ["sensor_xi", "w_mm", "epsilon_microstrain", "has_w", "has_epsilon"]


def observation_frame(obs):
    return pd.DataFrame(dict(sensor_xi=obs.layout.xi, w_mm=units.m_to_mm(obs.w),
                             epsilon_microstrain=units.strain_to_microstrain(obs.eps),
                             has_w=obs.mask_w.astype(int), has_epsilon=obs.mask_eps.astype(int)))


def parse_observation(text, expected_xi):
    frame = pd.read_csv(StringIO(text))
    if not set(COLUMNS) <= set(frame):
        raise ValueError("Wymagane kolumny: " + ", ".join(COLUMNS))
    frame = frame[COLUMNS].apply(pd.to_numeric, errors="raise").sort_values("sensor_xi")
    if len(frame) != len(expected_xi) or not np.allclose(frame.sensor_xi, expected_xi, rtol=0, atol=1e-10):
        raise ValueError("Podaj dokładnie po jednym wierszu dla każdej z 12 pozycji czujników.")
    if not frame[["has_w", "has_epsilon"]].isin([0, 1]).all().all():
        raise ValueError("Flagi dostępności muszą mieć wartość 0 lub 1.")
    mw, me = frame.has_w.to_numpy(bool), frame.has_epsilon.to_numpy(bool)
    if not (mw.any() or me.any()):
        raise ValueError("Potrzebny jest co najmniej jeden aktywny pomiar.")
    w, eps = units.mm_to_m(frame.w_mm), units.microstrain_to_strain(frame.epsilon_microstrain)
    if not np.isfinite(w[mw]).all() or not np.isfinite(eps[me]).all():
        raise ValueError("Wpisz skończoną wartość dla każdego aktywnego kanału.")
    layout = SensorLayout(np.asarray(expected_xi), mw, me, layout_id="CSV")
    return SensorObservation(layout=layout, w=w, eps=eps, mask_w=mw, mask_eps=me)
