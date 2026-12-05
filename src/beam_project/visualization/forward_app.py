"""Interactive engineering-unit response curves for the forward analysis view."""

import numpy as np

from beam_project import units


def geometry_chart(case):
    """Responsive side view with the height profile, fixed support and applied loads."""
    import plotly.graph_objects as go

    beam = case.geometry
    x = units.m_to_mm(beam.control_x)
    top = units.m_to_mm(beam.heights) / 2
    h = max(top)
    fig = go.Figure()
    fig.add_scatter(x=np.r_[x, x[::-1], x[0]], y=np.r_[top, -top[::-1], top[0]], mode="lines",
                    fill="toself", fillcolor="#C6E2E1", line=dict(color="#156C75", width=2),
                    hoverinfo="skip", showlegend=False)
    fig.add_shape(type="rect", x0=-.025*x[-1], x1=0, y0=-1.55*h, y1=1.55*h,
                  line_width=0, fillcolor="#455A64")
    fig.add_annotation(text="Utwierdzenie", x=0, y=-1.7*h, xanchor="left", yanchor="top", showarrow=False)
    for i, load in enumerate(case.loads):
        fig.add_annotation(x=units.m_to_mm(load.x).item(), y=units.m_to_mm(beam.h(load.x)).item()/2,
                           text=f"{load.F:.4g} N", ax=0, ay=-40 - 16*(i % 2), arrowhead=2,
                           arrowwidth=2, arrowcolor="#B24920", font=dict(color="#B24920"))
    fig.update_layout(height=240, margin=dict(t=8, r=16, b=10, l=12), showlegend=False,
                      xaxis=dict(title="Położenie [mm]", range=[-.07*x[-1], 1.07*x[-1]], zeroline=False),
                      yaxis=dict(range=[-2.6*h, 4*h], visible=False), font=dict(family="Inter, sans-serif"))
    return fig


def response_chart(response, field):
    import plotly.graph_objects as go

    specs = {
        "w": ("Ugięcie [mm]", units.m_to_mm, response.w_max, response.w_max_x),
        "sigma_top": ("Naprężenie nominalne [MPa]", units.pa_to_mpa, response.sigma_max, response.sigma_max_x),
        "M": ("Moment zginający [N·m]", np.asarray, response.M_max, response.M_max_x),
    }
    label, convert, maximum, location = specs[field]
    fig = go.Figure()
    fig.add_scatter(x=units.m_to_mm(response.x), y=convert(getattr(response, field)), mode="lines",
                    line=dict(color="#156C75", width=3), name=label)
    fig.add_scatter(x=[units.m_to_mm(location).item()], y=[convert(maximum).item()], mode="markers",
                    marker=dict(size=10, color="#C4552A"), name="Maksimum")
    # legend above the plot: below it, it overlapped the x-axis title once more traces were added
    fig.update_layout(height=310, margin=dict(t=36, r=18, l=12, b=12), hovermode="x unified",
                      xaxis_title="Odległość od utwierdzenia [mm]", yaxis_title=label,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                      font=dict(family="Inter, sans-serif"))
    if field == "w":
        fig.update_yaxes(autorange="reversed")
    return fig
