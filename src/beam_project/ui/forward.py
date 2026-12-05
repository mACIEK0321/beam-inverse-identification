"""Forward Analysis page: the beam calculator used as a physics sandbox for the hidden loads."""
import streamlit as st

from beam_project import units
from beam_project.physics.forward import physical_limit_violations, solve_forward
from beam_project.physics.geometry import outside_training_domain
from beam_project.schemas import BeamCase
from beam_project.ui.common import beam_sidebar, config, loads_editor
from beam_project.visualization.forward_app import geometry_chart, response_chart

LIMIT_LABELS = {"slenderness": "smukłość belki", "taper_ratio": "stosunek wysokości przekroju",
                "deflection": "względne ugięcie", "stress": "naprężenie względem granicy plastyczności"}
DOMAIN_LABELS = {"L": "długość belki", "b": "szerokość", "h": "wysokość przekroju", "F": "wartość siły",
                 "load_xi": "położenie siły", "spacing": "odstęp sił",
                 "ood_h2": "wysokość końca belki w zakresie odłożonym do OOD", "K": "liczba sił"}
FIELDS = {"Ugięcie": "w", "Naprężenie": "sigma_top", "Moment": "M"}


def calculator_page():
    cfg = config()
    geometry, material = beam_sidebar(cfg)
    st.title("Kalkulator belki")
    st.caption("Forward Analysis · model Eulera–Bernoulliego · siły poprzeczne skierowane w dół. "
               "Te same siły są ukrytym scenariuszem na stronach Inverse Analysis i Virtual Sensing.")
    loads = loads_editor(cfg, geometry, "Obciążenia")
    if any(load.x > geometry.L for load in loads):
        st.error(f"Każda siła musi leżeć na belce. Podaj położenia od 0 do {units.m_to_mm(geometry.L):g} mm.")
        st.stop()
    case = BeamCase(geometry, material, tuple(loads))
    response = solve_forward(case)
    limits = physical_limit_violations(case, response, cfg["filters"])
    if limits:
        st.warning("Przekroczone filtry stosowalności modelu: " + ", ".join(LIMIT_LABELS[k] for k in limits) + ".")
    outside = outside_training_domain(case, cfg)
    if outside:
        st.warning("Poza domeną danych treningowych: " + ", ".join(DOMAIN_LABELS[k] for k in outside) + ".")
    first, second, third = st.columns(3)
    first.metric("Maksymalne ugięcie", f"{units.m_to_mm(response.w_max):.3f} mm")
    second.metric("Maks. naprężenie nominalne", f"{units.pa_to_mpa(response.sigma_max):.2f} MPa")
    third.metric("Maks. moment zginający", f"{response.M_max:.2f} N·m")
    st.subheader("Geometria i obciążenia")
    st.plotly_chart(geometry_chart(case))
    st.subheader("Rozkład na długości belki")
    selected = st.radio("Wielkość", list(FIELDS), horizontal=True, label_visibility="collapsed", key="w_calc_field")
    st.plotly_chart(response_chart(response, FIELDS[selected]))
    location = {"w": response.w_max_x, "sigma_top": response.sigma_max_x, "M": response.M_max_x}[FIELDS[selected]]
    st.caption(f"Maksimum w odległości {units.m_to_mm(location):.1f} mm od utwierdzenia.")
    st.page_link("app_pages/inverse.py", label="Sprawdź, czy model AI odtworzy te siły z pomiarów",
                 icon=":material/arrow_forward:")
