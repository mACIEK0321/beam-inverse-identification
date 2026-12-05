"""Beam laboratory: AI models (training, results), inverse analysis, virtual sensing and the calculator."""

import sys
from pathlib import Path

import streamlit as st

# Hosted deployments run without `pip install -e .`: make the src layout importable (D-028).
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from beam_project.ui import shared
from beam_project.ui.state import keep_widget_state

st.set_page_config(page_title="Laboratorium belki · AI", layout="wide")
keep_widget_state()
shared.setup()  # restore the team's models from the shared store (D-029)
pages = {
    "Sztuczna inteligencja": [
        st.Page("app_pages/models.py", title="Modele AI: trening i wyniki", icon=":material/model_training:",
                default=True),
    ],
    "Testowanie modelu": [
        st.Page("app_pages/inverse.py", title="Inverse Analysis", icon=":material/search:"),
        st.Page("app_pages/virtual_sensing.py", title="Virtual Sensing", icon=":material/sensors:"),
        st.Page("app_pages/diagnostics.py", title="Diagnostyka osłabienia", icon=":material/health_and_safety:"),
    ],
    "Fizyka": [st.Page("app_pages/calculator.py", title="Kalkulator belki", icon=":material/calculate:")],
}
page = st.navigation(pages)
shared.sidebar_status()
page.run()
