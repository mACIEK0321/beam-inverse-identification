"""Matplotlib drawings of the beam, its loads and the physical fields (stage 1).

Plots convert SI to engineering units (mm, MPa, microstrain) at this boundary only.
Shared by notebooks, reports and (later) the Streamlit app.
"""

from __future__ import annotations

from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Polygon, Rectangle

from beam_project import units
from beam_project.schemas import BeamCase, BeamResponse, SensorLayout

LOAD_COLOR = "#c0392b"
BEAM_COLOR = "#5d6d7e"
SENSOR_W_COLOR = "#1f77b4"
SENSOR_EPS_COLOR = "#2ca02c"


def plot_beam(
    case: BeamCase,
    ax: Axes | None = None,
    layout: SensorLayout | None = None,
    show_values: bool = True,
    load_color: str = LOAD_COLOR,
    extra_loads: Sequence[tuple[np.ndarray, np.ndarray, str, str]] = (),
) -> Axes:
    """Side view: height profile (to scale in mm), clamp, load arrows, optional sensors.

    ``extra_loads``: iterable of ``(F, xi, color, label)`` to overlay e.g. predicted loads.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 3))
    g = case.geometry
    x = np.linspace(0.0, g.L, 201)
    h_mm = units.m_to_mm(g.h(x))
    x_mm = units.m_to_mm(x)
    poly = np.column_stack((np.r_[x_mm, x_mm[::-1]], np.r_[h_mm / 2, -h_mm[::-1] / 2]))
    ax.add_patch(Polygon(poly, closed=True, facecolor=BEAM_COLOR, alpha=0.35, edgecolor=BEAM_COLOR, lw=1.5))
    ax.plot(x_mm, np.zeros_like(x_mm), color=BEAM_COLOR, lw=0.8, ls="--")

    # clamp
    hmax = units.m_to_mm(g.h_max)
    clamp_w = 0.03 * units.m_to_mm(g.L)
    ax.add_patch(Rectangle((-clamp_w, -0.9 * hmax), clamp_w, 1.8 * hmax, facecolor="0.3", hatch="///", edgecolor="0.1"))
    ax.text(-clamp_w / 2, 0.95 * hmax, "clamp", ha="center", va="bottom", fontsize=8)

    arrow_len = 1.6 * hmax

    def _arrows(F, xi, color, label):
        F = np.asarray(F, dtype=float)
        if F.size == 0:
            return
        Fmax = max(float(np.max(np.abs(F))), 1e-12)
        for k, (f, s) in enumerate(zip(F, xi)):
            xm = s * units.m_to_mm(g.L)
            top = units.m_to_mm(g.h(s * g.L)) / 2
            length = arrow_len * (0.4 + 0.6 * abs(f) / Fmax)
            ax.annotate(
                "", xy=(xm, top), xytext=(xm, top + length),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2),
            )
            if show_values:
                ax.text(xm, top + length, f"{f:.0f} N", color=color, ha="center", va="bottom", fontsize=8)
        ax.plot([], [], color=color, lw=2, label=label)

    _arrows(case.load_F, case.load_xi, load_color, "loads")
    for F, xi, color, label in extra_loads:
        _arrows(F, xi, color, label)

    if layout is not None:
        xs = layout.xi * units.m_to_mm(g.L)
        bottom = -units.m_to_mm(g.h(layout.xi * g.L)) / 2
        m = layout.has_w
        ax.scatter(xs[m], bottom[m] - 0.15 * hmax, marker="^", color=SENSOR_W_COLOR, zorder=5, label="w sensor")
        m = layout.has_eps
        top = units.m_to_mm(g.h(layout.xi * g.L)) / 2
        ax.scatter(xs[m], top[m], marker="s", s=18, color=SENSOR_EPS_COLOR, zorder=5, label="strain gauge")

    ax.set_xlim(-2 * clamp_w, units.m_to_mm(g.L) * 1.04)
    ax.set_ylim(-1.3 * hmax, 1.0 * hmax + 1.3 * arrow_len)
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("h [mm]")
    ax.set_title(
        f"L={units.m_to_mm(g.L):.0f} mm, b={units.m_to_mm(g.b):.1f} mm, "
        f"h=({units.m_to_mm(g.h0):.1f}, {units.m_to_mm(g.h1):.1f}, {units.m_to_mm(g.h2):.1f}) mm, "
        f"E={units.pa_to_gpa(case.material.E):.0f} GPa",
        fontsize=9,
    )
    ax.legend(loc="lower right", fontsize=7, ncol=2)
    return ax


def plot_response(
    response: BeamResponse,
    axes: Sequence[Axes] | None = None,
    fields: Sequence[str] = ("M", "sigma_top", "w"),
    label: str | None = None,
    mark_max: bool = True,
    **line_kw,
) -> Sequence[Axes]:
    """Plot selected fields (M [N m], sigma_top [MPa], w [mm], eps_top [microstrain],
    theta [mrad]) against x [mm]; marks max |sigma| and max |w| (exact locations)."""
    spec = {
        "M": (lambda r: r.M, "M [N·m]"),
        "V": (lambda r: r.V, "V [N]"),
        "sigma_top": (lambda r: units.pa_to_mpa(r.sigma_top), "σ_top (nominal) [MPa]"),
        "eps_top": (lambda r: units.strain_to_microstrain(r.eps_top), "ε_top [µε]"),
        "w": (lambda r: units.m_to_mm(r.w), "w (down +) [mm]"),
        "theta": (lambda r: 1e3 * r.theta, "θ [mrad]"),
    }
    if axes is None:
        _, axes = plt.subplots(len(fields), 1, figsize=(8, 2.3 * len(fields)), sharex=True)
        axes = np.atleast_1d(axes)
    x_mm = units.m_to_mm(response.x)
    for ax, name in zip(axes, fields):
        fn, ylabel = spec[name]
        ax.plot(x_mm, fn(response), label=label, **line_kw)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        if mark_max and name == "sigma_top" and np.isfinite(response.sigma_max):
            ax.plot(units.m_to_mm(response.sigma_max_x), units.pa_to_mpa(response.sigma_max), "kv", ms=7)
            ax.annotate(f"max {units.pa_to_mpa(response.sigma_max):.1f} MPa",
                        (units.m_to_mm(response.sigma_max_x), units.pa_to_mpa(response.sigma_max)),
                        textcoords="offset points", xytext=(6, -12), fontsize=8)
        if mark_max and name == "w" and np.isfinite(response.w_max):
            ax.plot(units.m_to_mm(response.w_max_x), units.m_to_mm(response.w_max), "kv", ms=7)
            ax.annotate(f"max {units.m_to_mm(response.w_max):.3f} mm",
                        (units.m_to_mm(response.w_max_x), units.m_to_mm(response.w_max)),
                        textcoords="offset points", xytext=(-90, -4), fontsize=8)
        if name == "w":
            ax.invert_yaxis()  # positive deflection is downward
    axes[-1].set_xlabel("x [mm]")
    return axes


def plot_case(case: BeamCase, response: BeamResponse, layout: SensorLayout | None = None) -> Figure:
    """Beam sketch + M, sigma, w in one figure."""
    fig, axes = plt.subplots(4, 1, figsize=(9, 10), gridspec_kw=dict(height_ratios=[1.3, 1, 1, 1]))
    plot_beam(case, ax=axes[0], layout=layout)
    plot_response(response, axes=axes[1:])
    for ax in axes[1:]:
        ax.set_xlim(axes[0].get_xlim())
    fig.tight_layout()
    return fig
