"""Figures for the dataset report and the web application."""

import numpy as np
from matplotlib.figure import Figure

from beam_project.units import m_to_mm, pa_to_mpa


def plot_dataset_distributions(frame):
    """Compare training and held-out geometry distributions."""
    fig = Figure(figsize=(11, 3.8), layout="constrained")
    axes = fig.subplots(1, 3)
    for ax, col, convert, label in zip(axes, ("h2", "w_max", "sigma_max"),
                                       (m_to_mm, m_to_mm, pa_to_mpa),
                                       ("Wysokość końca [mm]", "Maksymalne ugięcie [mm]", "Naprężenie nominalne [MPa]")):
        values = convert(frame[col])
        bins = np.histogram_bin_edges(values, bins=24)
        for name in ("train", "ood"):
            ax.hist(values[frame.split == name], bins=bins, density=True, histtype="step", label=name)
        ax.set_xlabel(label)
        ax.set_ylabel("Gęstość")
        ax.legend()
    return fig
