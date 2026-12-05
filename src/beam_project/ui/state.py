"""Session-state helpers: values of keyed widgets survive switching between pages."""
import streamlit as st

PREFIX = "w_"


def keep_widget_state():
    """Streamlit drops the state of widgets that are not rendered on the current page.
    Re-assigning the values at the top of every run keeps them (documented multipage pattern)."""
    for key in list(st.session_state):
        if isinstance(key, str) and key.startswith(PREFIX):
            st.session_state[key] = st.session_state[key]


def init(key, value):
    if key not in st.session_state:
        st.session_state[key] = value
    return st.session_state[key]


def clamp(key, low, high):
    if key in st.session_state:
        st.session_state[key] = min(max(st.session_state[key], low), high)
