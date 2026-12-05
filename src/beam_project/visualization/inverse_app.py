"""Prediction and measurement overlays for the Inverse Analysis, Virtual Sensing and diagnostic views."""
import numpy as np
import plotly.graph_objects as go

from beam_project import units
from beam_project.visualization.forward_app import geometry_chart, response_chart
from beam_project.visualization.model_charts import GRID, TEXT, TRUTH, _layout, color

FIELD_CONVERT = {"w": units.m_to_mm, "sigma_top": units.pa_to_mpa, "M": np.asarray}
FIELD_LABELS = {"w": "Ugięcie [mm]", "sigma_top": "Naprężenie nominalne [MPa]", "M": "Moment zginający [N·m]"}


def reconstructed_field(response, field, obs, geometry, material, reference=None, comparisons=()):
    """Field reconstructed from the ANN loads, other methods, the reference and the active readings."""
    fig = response_chart(response, field)
    fig.data[0].name = "Rekonstrukcja ANN"
    fig.data[0].line.color = color(0)
    convert = FIELD_CONVERT[field]
    for i, (label, other) in enumerate(comparisons, 1):
        fig.add_scatter(x=units.m_to_mm(other.x), y=convert(getattr(other, field)), name=label, mode="lines",
                        line=dict(color=color(i), width=2))
    if reference is not None:
        fig.add_scatter(x=units.m_to_mm(reference.x), y=convert(getattr(reference, field)), mode="lines",
                        name="Referencja (prawda)", line=dict(dash="dash", color=TRUTH, width=1.5))
    if field != "M":
        mask = obs.mask_w if field == "w" else obs.mask_eps
        readings = obs.w if field == "w" else obs.eps*material.E
        fig.add_scatter(x=units.m_to_mm(obs.layout.xi[mask]*geometry.L), y=convert(readings[mask]),
                        mode="markers", marker=dict(color=TEXT, size=8, symbol="diamond"), name="Pomiary")
    fig.update_layout(height=360)
    return fig


def field_difference_chart(response, reference, field, obs, geometry):
    """Reconstruction minus reference along the beam; active sensor positions are marked."""
    convert = FIELD_CONVERT[field]
    diff = convert(getattr(response, field)) - convert(getattr(reference, field))
    x = units.m_to_mm(response.x)
    fig = go.Figure()
    fig.add_hline(y=0, line=dict(color=GRID, width=1))
    fig.add_scatter(x=x, y=diff, mode="lines", name="Błąd rekonstrukcji ANN", line=dict(color=color(0), width=2),
                    fill="tozeroy", fillcolor="rgba(37,125,224,0.12)")
    mask = obs.mask_w | obs.mask_eps
    sensor_x = units.m_to_mm(obs.layout.xi[mask] * geometry.L)
    fig.add_scatter(x=sensor_x, y=np.interp(sensor_x, x, diff), mode="markers", name="Aktywne czujniki",
                    marker=dict(color=color(1), size=9, symbol="triangle-up", line=dict(color="white", width=1)))
    return _layout(fig, height=260, x="Odległość od utwierdzenia [mm]",
                   y=f"Różnica: {FIELD_LABELS[field].split(' [')[0].lower()} [{FIELD_LABELS[field].split('[')[1]}")


def loads_comparison_chart(length, truth=None, predictions=()):
    """Lollipop chart of forces against positions: ground truth and every method on one axis."""
    fig = go.Figure()
    L = units.m_to_mm(length)
    fig.add_shape(type="rect", x0=.15*L, x1=.95*L, y0=0, y1=1, yref="paper", fillcolor="#f2f6fb", line_width=0,
                  layer="below")
    fig.add_annotation(x=.55*L, y=1, yref="paper", text="zakres położeń w treningu", showarrow=False,
                       font=dict(size=10, color="#666666"), yanchor="bottom")
    series = []
    if truth is not None:
        series.append(("Prawda", units.m_to_mm(truth.load_x), truth.load_F, TRUTH, "circle-open", 14))
    for i, (name, pred) in enumerate(predictions):
        series.append((name, units.m_to_mm(pred.xi * length), pred.F, color(i), "circle", 11))
    for j, (name, x, F, c, symbol, size) in enumerate(series):
        offset = (j - (len(series) - 1) / 2) * .006 * L
        stems_x = np.repeat(x + offset, 3)
        stems_y = np.column_stack([np.zeros_like(F), F, np.full_like(F, np.nan)]).ravel()
        fig.add_scatter(x=stems_x, y=stems_y, mode="lines", line=dict(color=c, width=1.5), hoverinfo="skip",
                        showlegend=False, legendgroup=name)
        fig.add_scatter(x=x + offset, y=F, mode="markers", name=name, legendgroup=name,
                        marker=dict(size=size, color=c, symbol=symbol, line=dict(width=2, color=c if "open" in symbol else "white")),
                        hovertemplate="x = %{x:.0f} mm<br>F = %{y:.1f} N<extra>" + name + "</extra>")
    fig = _layout(fig, height=330, x="Położenie siły od utwierdzenia [mm]", y="Wartość siły [N]")
    fig.update_xaxes(range=[0, L])
    fig.update_yaxes(rangemode="tozero")
    fig.update_layout(hovermode="closest")
    return fig


def zone_chart(case, zone, edges):
    fig = geometry_chart(case)
    if zone:
        left, right = units.m_to_mm(np.asarray(edges[zone-1:zone+1])*case.geometry.L)
        fig.add_vrect(x0=left, x1=right, fillcolor="#E56B32", opacity=.22, line_width=0,
                      annotation_text="Wskazanie AI", annotation_position="top left")
    return fig
