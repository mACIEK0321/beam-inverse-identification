"""Inputs shared by the pages: beam, hidden loads, sensors, chosen model and the identification scenario.

All widgets use ``w_`` keys, so a scenario defined on one page is the same on the others.
Only the UI lives here; physics, models and metrics come from the other packages.
"""
import time
from dataclasses import dataclass

import numpy as np
import streamlit as st

from beam_project import units
from beam_project.config import load_config
from beam_project.data.noise import NoiseScales, make_observation
from beam_project.physics.geometry import materials_from_config
from beam_project.physics.sensors import CHANNEL_SETS, clean_all_candidates, layout_from_config
from beam_project.schemas import BeamCase, BeamGeometry, PointLoad
from beam_project.training import runs
from beam_project.ui.state import clamp, init

MATERIAL_LABELS = {"aluminium_ref": "Aluminium", "steel_ref": "Stal"}
CHANNEL_LABELS = {"both": "ugięcia + odkształcenia", "w": "tylko ugięcia", "eps": "tylko odkształcenia"}
DEFAULT_LOADS = ((120.0, .72), (80.0, .45), (60.0, .2))


@st.cache_resource
def config():
    return load_config()


@st.cache_resource(max_entries=8)
def _load(path, modified):
    from beam_project.models.load_identifier import load_model
    return load_model(path)


def load_run(run):
    return _load(str(run.checkpoint), run.checkpoint.stat().st_mtime_ns)


def threshold_input(run, model, container=st):
    """Activation threshold of one model; starts at the stored value and is shared by all pages."""
    key = f"w_threshold_{run.key}"
    init(key, model.activation_threshold)
    return container.number_input(
        "Próg aktywacji siły [N]", 0.0, float(model.domain["F"][1]), step=0.5, key=key,
        help="Wyjście sieci poniżej progu oznacza brak siły: jej wartość i położenie są zerowane. Liczba sił to liczba "
             f"wyjść, które osiągają próg. Wartość zapisana z modelem: {model.activation_threshold:g} N.")


def beam_sidebar(cfg):
    with st.sidebar:
        st.header("Belka")
        for key, value in (("w_L", 800.0), ("w_b", 40.0), ("w_h0", 40.0), ("w_h1", 32.0), ("w_h2", 26.0)):
            init(key, value)
        length = st.number_input("Długość L [mm]", min_value=100.0, max_value=3000.0, step=10.0, key="w_L")
        width = st.number_input("Szerokość b [mm]", min_value=1.0, max_value=500.0, key="w_b")
        st.markdown("**Wysokość przekroju [mm]**")
        heights = [col.number_input(label, min_value=1.0, max_value=500.0, key=key) for col, label, key in
                   zip(st.columns(3), ["Początek", "Środek", "Koniec"], ["w_h0", "w_h1", "w_h2"])]
        materials = {m.name: m for m in materials_from_config(cfg)}
        init("w_material", next(iter(materials)))
        selection = st.selectbox("Materiał referencyjny", list(materials), key="w_material",
                                 format_func=lambda key: MATERIAL_LABELS.get(key, key))
    return BeamGeometry(*units.mm_to_m([length, width, *heights])), materials[selection]


def _randomize(cfg, length_mm):
    rng = np.random.default_rng()
    domain = cfg["domain"]
    k = int(rng.integers(1, 4))
    lo, hi = domain["load_xi"]
    gap = domain["min_load_spacing_xi"]
    free = hi - lo - (k - 1) * gap
    xi = np.sort(rng.uniform(0, free, k)) + lo + gap * np.arange(k)
    st.session_state["w_K"] = k
    for i in range(k):
        st.session_state[f"w_F{i}"] = float(round(rng.uniform(*domain["F"])))
        st.session_state[f"w_x{i}"] = float(round(xi[i] * length_mm))


def loads_editor(cfg, geometry, title="Ukryte obciążenia"):
    """Sliders for 1-3 point loads; returns the list of PointLoad objects."""
    length_mm = float(units.m_to_mm(geometry.L))
    init("w_K", 2)
    with st.container(border=True):
        head = st.columns([3, 2, 2], vertical_alignment="center")
        head[0].markdown(f"**{title}**")
        count = head[1].radio("Liczba sił", [1, 2, 3], horizontal=True, key="w_K", label_visibility="collapsed")
        head[2].button("Losuj obciążenia z domeny", on_click=_randomize, args=(cfg, length_mm),
                       use_container_width=True, icon=":material/casino:")
        loads = []
        for i, col in enumerate(st.columns(3)):
            if i >= count:
                continue
            init(f"w_F{i}", DEFAULT_LOADS[i][0])
            init(f"w_x{i}", round(DEFAULT_LOADS[i][1] * length_mm))
            clamp(f"w_x{i}", 0.0, length_mm)
            clamp(f"w_F{i}", 1.0, 400.0)
            with col:
                force = st.slider(f"F{i+1} [N]", 1.0, 400.0, step=1.0, key=f"w_F{i}")
                x = st.slider(f"x{i+1} [mm od utwierdzenia]", 0.0, length_mm, step=1.0, key=f"w_x{i}")
            loads.append(PointLoad(force, units.mm_to_m(x)))
        lo, hi = cfg["domain"]["load_xi"]
        flo, fhi = cfg["domain"]["F"]
        st.caption(f"Domena treningu: siły {flo:g}–{fhi:g} N, położenia {lo:.2f}–{hi:.2f} L "
                   f"({lo*length_mm:.0f}–{hi*length_mm:.0f} mm), odstęp ≥ {cfg['domain']['min_load_spacing_xi']:.2f} L. "
                   "Wyjście poza nią pokazuje, jak model radzi sobie poza danymi treningowymi.")
    return loads


def sensors_sidebar(cfg):
    layouts = list(cfg["sensors"]["layouts"])
    levels = cfg["noise"]["levels"]
    with st.sidebar.expander("Czujniki i szum pomiaru", expanded=True):
        init("w_layout", "S8")
        name = st.selectbox("Układ czujników", layouts, key="w_layout",
                            format_func=lambda n: f"{n} · {len(cfg['sensors']['layouts'][n])} pozycji")
        init("w_channels", "both")
        channels = st.selectbox("Mierzone wielkości", list(CHANNEL_SETS), key="w_channels",
                                format_func=CHANNEL_LABELS.get)
        init("w_noise", .01)
        level = st.select_slider("Szum pomiaru", levels, key="w_noise", format_func=lambda r: f"{r:.0%}")
        init("w_fail", 0)
        failures = st.slider("Liczba uszkodzonych kanałów", 0, 2, key="w_fail")
        init("w_seed", 42)
        seed = st.number_input("Seed realizacji szumu", min_value=0, step=1, key="w_seed")
    return layout_from_config(cfg, name, channels), level, failures, int(seed)


def model_picker(kind, label="Model"):
    """Sidebar choice of a trained model; defaults to the active model chosen on the AI page."""
    available = runs.list_runs(kind)
    if not available:
        st.error("Brakuje wytrenowanych wag modelu. Wytrenuj model w sekcji „Modele AI” albo komendą z README.")
        st.stop()
    keys = [r.key for r in available]
    key = f"w_model_{kind}"
    active = runs.active_run(kind)
    if st.session_state.get(key) not in keys:
        st.session_state[key] = active.key if active else keys[0]
    chosen = st.sidebar.selectbox(label, keys, key=key, format_func=lambda k: next(r.label for r in available if r.key == k))
    return next(r for r in available if r.key == chosen)


@dataclass
class Scenario:
    cfg: dict
    geometry: BeamGeometry
    material: object
    truth: BeamCase | None
    obs: object
    run: object
    model: object
    prep: dict
    scales: NoiseScales
    prediction: object
    threshold: float
    inferred: BeamCase
    time_ms: float

    @property
    def template(self):
        return BeamCase(self.geometry, self.material)


def identification_scenario(title, caption):
    """Sidebar (model, beam, source, sensors), page heading and the hidden-load editor, then ANN inference."""
    from beam_project.data.measurement_csv import parse_observation
    from beam_project.models.load_identifier import identify

    cfg = config()
    with st.sidebar:
        st.header("Model AI")
    run = model_picker("loads", "Identyfikator obciążeń")
    model, prep = load_run(run)
    threshold = threshold_input(run, model, st.sidebar)
    geometry, material = beam_sidebar(cfg)
    init("w_source", "Symulacja")
    source = st.sidebar.radio("Źródło pomiarów", ["Symulacja", "Pomiary CSV"], key="w_source", horizontal=True)
    st.title(title)
    st.caption(caption)
    scales = NoiseScales(**prep["scales"])
    truth = None
    if source == "Symulacja":
        layout, level, failures, seed = sensors_sidebar(cfg)
        loads = loads_editor(cfg, geometry)
        if any(load.x > geometry.L for load in loads):
            st.error("Każda siła musi leżeć na belce.")
            st.stop()
        truth = BeamCase(geometry, material, tuple(loads))
        w, eps = clean_all_candidates(truth, prep["sensor_xi"])
        obs = make_observation(w, eps, layout, level, scales, np.random.default_rng(seed), n_fail=failures)
    else:
        st.caption("Wgraj 12 wierszy w pozycjach układu S12. Kolumny: sensor_xi, w_mm, epsilon_microstrain, "
                   "has_w, has_epsilon. Flagi 0/1 określają dostępność kanału.")
        uploaded = st.file_uploader("Plik z pomiarami", type="csv")
        pasted = st.text_area("Lub wklej CSV", height=100)
        text = uploaded.getvalue().decode("utf-8-sig") if uploaded else pasted.strip()
        if not text:
            st.info("Wprowadź pomiary, aby obliczyć wynik modelu.")
            st.stop()
        try:
            obs = parse_observation(text, cfg["sensors"]["candidate_xi"])
        except (ValueError, UnicodeError) as err:
            st.error(str(err))
            st.stop()
    started = time.perf_counter()
    prediction = identify(model, prep, geometry, material, obs, threshold)
    elapsed = 1000 * (time.perf_counter() - started)
    return Scenario(cfg, geometry, material, truth, obs, run, model, prep, scales, prediction, threshold,
                    prediction.to_case(BeamCase(geometry, material)), elapsed)
