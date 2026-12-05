"""Unit conversions used ONLY at the UI / report boundary (solver is pure SI)."""

from __future__ import annotations

import numpy as np

M_TO_MM = 1e3
PA_TO_MPA = 1e-6
STRAIN_TO_MICROSTRAIN = 1e6
PA_TO_GPA = 1e-9


def m_to_mm(v):
    return np.asarray(v, dtype=float) * M_TO_MM


def mm_to_m(v):
    return np.asarray(v, dtype=float) / M_TO_MM


def pa_to_mpa(v):
    return np.asarray(v, dtype=float) * PA_TO_MPA


def mpa_to_pa(v):
    return np.asarray(v, dtype=float) / PA_TO_MPA


def strain_to_microstrain(v):
    return np.asarray(v, dtype=float) * STRAIN_TO_MICROSTRAIN


def microstrain_to_strain(v):
    return np.asarray(v, dtype=float) / STRAIN_TO_MICROSTRAIN


def pa_to_gpa(v):
    return np.asarray(v, dtype=float) * PA_TO_GPA


def gpa_to_pa(v):
    return np.asarray(v, dtype=float) / PA_TO_GPA
