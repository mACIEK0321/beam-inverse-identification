"""Inverse Analysis, Virtual Sensing and the controlled stiffness diagnosis pages."""
import numpy as np
import pandas as pd
import streamlit as st

from beam_project import units
from beam_project.data.measurement_csv import observation_frame
from beam_project.data.noise import NoiseScales
from beam_project.evaluation.diagnostics import hypotheses, residual_rms
from beam_project.evaluation.model_metrics import match_loads
from beam_project.physics.forward import physical_limit_violations, solve_forward
from beam_project.physics.geometry import outside_training_domain
from beam_project.physics.sensors import layout_from_config
from beam_project.schemas import BeamCase
from beam_project.ui.common import (beam_sidebar, config, identification_scenario, load_run, model_picker,
                                    sensors_sidebar)
from beam_project.ui.state import init
from beam_project.visualization.forward_app import geometry_chart
from beam_project.visualization.inverse_app import (field_difference_chart, loads_comparison_chart,
                                                    reconstructed_field, zone_chart)
from beam_project.visualization.model_charts import activation_chart, probability_chart, sweep_charts

FIELDS = {"Ugięcie": "w", "Naprężenie": "sigma_top", "Moment": "M"}


def reading_table(obs):
    with st.expander(f"Pomiary wejściowe modelu · {obs.n_active} aktywnych kanałów"):
        frame = observation_frame(obs)
        st.dataframe(frame, hide_index=True)
        st.download_button("Pobierz pomiary CSV", frame.to_csv(index=False), "pomiary.csv", "text/csv")


def force_table(pred, length):
    return pd.DataFrame({"Siła": np.arange(1, pred.K+1), "Wartość [N]": pred.F,
                         "Położenie [mm]": units.m_to_mm(pred.xi*length)})


def domain_warnings(s):
    response = solve_forward(s.inferred)
    if outside_training_domain(s.inferred, s.cfg) or physical_limit_violations(s.inferred, response, s.cfg["filters"]):
        st.warning("Parametry belki lub odtworzona odpowiedź wykraczają poza domenę treningową.")
    if s.truth is not None and set(outside_training_domain(s.truth, s.cfg)) - {"ood_h2"}:
        st.info("Zadane obciążenia lub belka leżą poza domeną danych treningowych — to test uogólniania modelu.")
    if s.obs.n_active < 2 * s.prediction.K:
        st.warning("Liczba pomiarów jest mniejsza niż liczba szukanych parametrów sił.")


def classical_methods(s, key):
    """Optional grid NNLS and continuous fits from the same observation (plan, stage 5)."""
    from beam_project.inverse.continuous_solver import continuous_fit
    from beam_project.inverse.grid_solver import grid_fit

    results = []
    if not st.toggle("Porównaj z klasyczną identyfikacją (siatka NNLS i dopasowanie ciągłe)", key=key):
        return results
    level = s.obs.noise_level if s.truth is not None else st.number_input(
        "Zakładany względny poziom szumu", min_value=0., max_value=1., value=.01)
    grid = None
    for method in ("Siatka NNLS", "Dopasowanie ciągłe"):
        try:
            with st.spinner(f"{method}…"):
                if method == "Siatka NNLS":
                    grid = other = grid_fit(s.geometry, s.material, s.obs, s.scales, s.cfg["domain"])
                else:
                    other = continuous_fit(s.geometry, s.material, s.obs, s.scales, s.cfg["domain"], level, grid)
            results.append((method, other))
        except (ValueError, RuntimeError) as err:
            st.warning(f"{method}: {err}")
    return results


def inverse_page():
    s = identification_scenario(
        "Inverse Analysis",
        "Identyfikacja nieznanych sił na podstawie pomiarów. Model widzi tylko geometrię, materiał oraz "
        "zaszumione ugięcia i odkształcenia z czujników — nie zna liczby, wartości ani położeń sił.")
    pred, truth, L = s.prediction, s.truth, s.geometry.L
    residual = residual_rms(s.template, pred, s.obs, s.scales)
    show_truth = truth is not None and st.toggle("Pokaż prawdę i błędy modelu", value=True, key="w_show_truth")

    st.subheader("Wynik modelu")
    cols = st.columns(4)
    cols[0].metric("Liczba sił według ANN", pred.K,
                   delta=("trafiona" if pred.K == truth.K else f"prawda: {truth.K}") if show_truth else None,
                   delta_color="normal" if show_truth and pred.K == truth.K else "inverse")
    cols[1].metric("Suma sił", f"{pred.F.sum():.1f} N",
                   delta=f"{pred.F.sum() - truth.load_F.sum():+.1f} N" if show_truth else None, delta_color="off")
    cols[2].metric("Residual RMS", f"{residual:.3f}", help="Niedopasowanie rekonstrukcji do aktywnych pomiarów "
                   "w jednostkach treningowego RMS kanałów. Szum 1% daje residual rzędu 0,01.")
    cols[3].metric("Czas inferencji", f"{s.time_ms:.1f} ms")
    domain_warnings(s)

    comparisons = classical_methods(s, "w_classic_inverse")
    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Siły: prawda vs predykcja**" if show_truth else "**Siły zidentyfikowane z pomiarów**")
        st.plotly_chart(loads_comparison_chart(L, truth if show_truth else None,
                                               [("ANN", pred), *comparisons]), key="loads_cmp")
    with right:
        st.markdown("**Pewność co do liczby sił**")
        st.plotly_chart(probability_chart(pred.prob_K, truth.K if show_truth else None), key="prob_k")
        st.caption("Softmax głowy klasyfikacyjnej. Nie jest pełną miarą niepewności — fizycznie różne "
                   "konfiguracje mogą dawać prawie te same pomiary (DECISIONS Q-001).")

    if show_truth:
        rows = []
        t_idx, p_idx = match_loads(truth.load_F, truth.load_xi, pred.F, pred.xi)
        for t, p in zip(t_idx, p_idx):
            rows.append({"Siła": f"F{t+1}", "Prawda [N]": truth.load_F[t], "ANN [N]": pred.F[p],
                         "Błąd siły [N]": pred.F[p] - truth.load_F[t],
                         "Prawda x [mm]": units.m_to_mm(truth.load_x[t]), "ANN x [mm]": units.m_to_mm(pred.xi[p]*L),
                         "Błąd położenia [mm]": units.m_to_mm(pred.xi[p]*L - truth.load_x[t])})
        st.markdown("**Dopasowanie sił (przypisanie węgierskie)**")
        st.dataframe(pd.DataFrame(rows).round(1), hide_index=True)
        if pred.K != truth.K:
            st.caption("Model wskazał inną liczbę sił — niedopasowane siły nie mają pary w tabeli.")
    else:
        st.dataframe(force_table(pred, L).round(1), hide_index=True)

    st.markdown("**Hipotezy wszystkich głów sieci**")
    st.dataframe(hypotheses(s.template, pred, s.obs, s.scales, L).round(3), hide_index=True)
    st.caption("Każda głowa proponuje rozwiązanie dla innego K. Podobny residual dla kilku hipotez oznacza "
               "niejednoznaczność pomiarów, a nie błąd sieci.")

    st.plotly_chart(geometry_chart(s.inferred), key="inverse_beam")
    if truth is not None:
        sensitivity_section(s)
    with st.expander("Co dzieje się wewnątrz sieci dla tego przypadku"):
        from beam_project.models.load_identifier import encode_observation, layer_activations
        x = encode_observation(s.prep, s.geometry, s.material, s.obs).unsqueeze(0)
        st.plotly_chart(activation_chart(layer_activations(s.model, x)), key="activations")
        st.caption("Wejście: 6 cech belki, 12 ugięć, 12 odkształceń i 24 maski dostępności (po normalizacji). "
                   "Kolejne paski pokazują aktywacje neuronów warstw ukrytych i logity klasyfikatora K "
                   "(niebieski — dodatnie, czerwony — ujemne, skala względem maksimum warstwy).")
    reading_table(s.obs)


def sensitivity_section(s):
    st.subheader("Jak model reaguje na zmianę siły?")
    st.caption("Przesuwamy lub skalujemy jedną z zadanych sił przy tej samej realizacji szumu i za każdym "
               "razem uruchamiamy identyfikację od nowa.")
    from beam_project.evaluation.sensitivity import sweep_load

    truth = s.truth
    cols = st.columns([1, 1, 1, 1], vertical_alignment="bottom")
    index = cols[0].selectbox("Zmieniana siła", range(truth.K), format_func=lambda i: f"F{i+1}", key="w_sweep_load")
    parameter = cols[1].radio("Parametr", ["x", "F"], horizontal=True, key="w_sweep_param",
                              format_func={"x": "położenie", "F": "wartość"}.get)
    points = cols[2].slider("Liczba punktów", 10, 80, 40, key="w_sweep_points")
    run = cols[3].button("Uruchom przegląd", icon=":material/play_arrow:", key="sweep_button")
    if not run:
        return
    L = s.geometry.L
    values = np.linspace(0.05*L, L, points) if parameter == "x" else np.linspace(5, 300, points)
    table = sweep_load(s.model, s.prep, truth, s.obs.layout, s.scales, s.obs.noise_level,
                       int(st.session_state.get("w_seed", 42)), index, parameter, values,
                       n_fail=int(st.session_state.get("w_fail", 0)))
    first, second = sweep_charts(table, parameter, "mm" if parameter == "x" else "N")
    lo, hi = s.cfg["domain"]["load_xi"] if parameter == "x" else s.cfg["domain"]["F"]
    scale = 1000 * L if parameter == "x" else 1
    for fig in (first, second):
        fig.add_vrect(x0=lo*scale, x1=hi*scale, fillcolor="#f2f6fb", line_width=0, layer="below")
    left, right = st.columns(2)
    left.plotly_chart(first, key="sweep_value")
    right.plotly_chart(second, key="sweep_prob")
    st.caption(f"Jasne tło: zakres z danych treningowych. Trafne K w {np.mean(table.pred_K == table.true_K):.0%} "
               "punktów przeglądu.")


def virtual_sensing_page():
    s = identification_scenario(
        "Virtual Sensing",
        "Rekonstrukcja pełnego rozkładu naprężeń i ugięć. Siły zidentyfikowane przez ANN trafiają do "
        "solvera belki, który odtwarza pola na całej długości — także tam, gdzie nie ma czujników.")
    response = solve_forward(s.inferred)
    reference = solve_forward(s.truth) if s.truth is not None else None
    show_truth = reference is not None and st.toggle("Pokaż rozkład referencyjny i błędy", value=True,
                                                     key="w_show_truth_vs")
    field = FIELDS[st.radio("Pole", list(FIELDS), horizontal=True, key="w_vs_field")]
    cols = st.columns(4)
    w_true = reference.w_max if show_truth else None
    s_true = reference.sigma_max if show_truth else None
    cols[0].metric("Maks. ugięcie", f"{units.m_to_mm(response.w_max):.3f} mm",
                   delta=f"{100*(response.w_max - w_true)/w_true:+.1f}% vs prawda" if show_truth else None,
                   delta_color="off")
    cols[1].metric("Maks. naprężenie", f"{units.pa_to_mpa(response.sigma_max):.2f} MPa",
                   delta=f"{100*(response.sigma_max - s_true)/s_true:+.1f}% vs prawda" if show_truth else None,
                   delta_color="off")
    cols[2].metric("Miejsce krytyczne", f"{units.m_to_mm(response.sigma_max_x):.0f} mm",
                   delta=f"prawda {units.m_to_mm(reference.sigma_max_x):.0f} mm" if show_truth else None,
                   delta_color="off")
    cols[3].metric("Residual RMS", f"{residual_rms(s.template, s.prediction, s.obs, s.scales):.3f}")
    comparisons = classical_methods(s, "w_classic_vs")
    fields = [(name, solve_forward(other.to_case(s.template))) for name, other in comparisons]
    st.plotly_chart(reconstructed_field(response, field, s.obs, s.geometry, s.material,
                                        reference if show_truth else None, fields), key="vs_field")
    if show_truth:
        st.markdown("**Błąd rekonstrukcji wzdłuż belki**")
        st.plotly_chart(field_difference_chart(response, reference, field, s.obs, s.geometry), key="vs_diff")
        convert = {"w": units.m_to_mm, "sigma_top": units.pa_to_mpa, "M": np.asarray}[field]
        diff = convert(getattr(response, field)) - convert(getattr(reference, field))
        peak = np.max(abs(convert(getattr(reference, field)))) or 1
        st.caption(f"RMS błędu: {np.sqrt(np.mean(diff**2)):.3g} ({100*np.sqrt(np.mean(diff**2))/peak:.1f}% maksimum "
                   f"pola). Liczba sił ANN: {s.prediction.K}, prawdziwa: {s.truth.K} — pole bywa dobrze odtworzone "
                   "nawet przy pomyłce co do liczby sił.")
    model_level_field_errors(s)
    frame = pd.DataFrame(dict(x_mm=units.m_to_mm(response.x), w_mm=units.m_to_mm(response.w),
                              sigma_MPa=units.pa_to_mpa(response.sigma_top), M_Nm=response.M))
    st.download_button("Eksportuj pola ANN do CSV", frame.to_csv(index=False), "pola_ann.csv", "text/csv")
    reading_table(s.obs)


def model_level_field_errors(s):
    from beam_project.ui.models import cached_load_evaluation
    from beam_project.visualization.model_charts import field_error_profile

    with st.expander("Jak dobrze model odtwarza pola na całym zbiorze walidacyjnym?"):
        if not st.toggle("Oblicz (kilka sekund, wynik zapisuje się przy modelu)", key="w_vs_global"):
            return
        result = cached_load_evaluation(str(s.run.checkpoint), str(s.run.source), "val", s.cfg["noise"]["base_level"])
        field = result["field"]
        cols = st.columns(4)
        cols[0].metric("RMSE ugięcia poza czujnikami", f"{field['w_rmse_unseen_mm']:.3f} mm")
        cols[1].metric("RMSE naprężenia poza czujnikami", f"{field['sigma_rmse_unseen_MPa']:.2f} MPa")
        cols[2].metric("Mediana błędu względnego w", f"{field['w_rel_error_median']:.1%}")
        cols[3].metric("Mediana błędu względnego σ", f"{field['sigma_rel_error_median']:.1%}")
        left, right = st.columns(2)
        left.plotly_chart(field_error_profile(result["field_profile"], "w"), key="vs_profile_w")
        right.plotly_chart(field_error_profile(result["field_profile"], "sigma"), key="vs_profile_s")
        st.caption(f"{field['n']} przypadków walidacyjnych, układ S8, szum 1%. Błąd względny odniesiony do "
                   "maksimum pola danego przypadku.")


def diagnostics_page():
    from beam_project.data.measurement_csv import parse_observation
    from beam_project.models.stiffness_detector import diagnose
    from beam_project.physics.stiffness import probe_signatures, weakened_readings

    cfg = config()
    with st.sidebar:
        st.header("Model AI")
    run = model_picker("detector", "Detektor osłabienia")
    geometry, material = beam_sidebar(cfg)
    init("w_source", "Symulacja")
    source = st.sidebar.radio("Źródło pomiarów", ["Symulacja", "Pomiary CSV"], key="w_source", horizontal=True)
    st.title("Diagnostyka osłabienia sztywności")
    model, bundle = load_run(run)
    settings = bundle["settings"]
    probe = BeamCase.from_xi(geometry, material, [settings["probe_force_N"]], [1.])
    healthy, signatures = probe_signatures(geometry, material, bundle["sensor_xi"], settings)
    scale = np.array(bundle["scale"])
    st.caption(f"Próba kontrolna: jedna znana siła {settings['probe_force_N']:g} N na wolnym końcu. "
               "Model porównuje ugięcia i odkształcenia z odpowiedzią zdrowej belki o tej geometrii.")
    names = ["Bez osłabienia", "Odcinek 1 · 0–25% L", "Odcinek 2 · 25–50% L",
             "Odcinek 3 · 50–75% L", "Odcinek 4 · 75–100% L"]
    truth = loss = None
    if source == "Pomiary CSV":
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
    else:
        with st.container(border=True):
            cols = st.columns(2)
            init("w_zone", 2)
            truth = cols[0].selectbox("Stan belki w symulatorze", list(range(5)), key="w_zone",
                                      format_func=names.__getitem__)
            init("w_loss", 35)
            loss = cols[1].slider("Symulowany spadek sztywności [%]", 5, 60, key="w_loss", disabled=truth == 0)
        layout, level, failures, seed = sensors_sidebar(cfg, ["S5", "S8", "S12"], [0., .01, .03, .05], "S12")
        from beam_project.data.noise import make_observation
        values = weakened_readings(healthy, signatures, truth, loss/100)
        w, eps = np.split(values, 2)
        obs = make_observation(w, eps, layout, level, NoiseScales(scale[0], scale[12]),
                               np.random.default_rng(seed), n_fail=failures)
    zone, prob = diagnose(model, bundle, healthy, obs)
    st.subheader("Wynik diagnostyki AI")
    cols = st.columns(3)
    cols[0].metric("Stan według modelu", "Wykryto osłabienie" if zone else "Bez osłabienia")
    cols[1].metric("Pewność wybranej klasy", f"{prob[zone]:.1%}")
    if truth is not None:
        cols[2].metric("Stan zadany", names[truth].split(" · ")[0],
                       delta="trafnie" if truth == zone else "pomyłka",
                       delta_color="normal" if truth == zone else "inverse")
    edges = settings["zone_edges"]
    if zone:
        a, b = units.m_to_mm(geometry.L*np.array(edges[zone-1:zone+1]))
        st.write(f"**Odcinek {zone}** · od {a:.0f} do {b:.0f} mm od utwierdzenia ({names[zone].split(' · ')[1]}).")
    st.plotly_chart(zone_chart(probe, zone, edges))
    st.dataframe(pd.DataFrame({"Hipoteza": names, "Wynik modelu [%]": np.round(100*prob, 1)}), hide_index=True)
    lo, hi = settings["stiffness_loss"]
    if loss is not None and truth and not 100*lo <= loss <= 100*hi:
        st.info(f"Spadek sztywności poza zakresem treningu detektora ({100*lo:.0f}–{100*hi:.0f}%).")
    allowed = [layout_from_config(cfg, name, "both") for name in ("S5", "S8", "S12")]
    in_layout = any(np.all(~obs.mask_w | lay.has_w) and np.all(~obs.mask_eps | lay.has_eps)
                    and lay.n_channels - obs.n_active in (0, 1, 2) for lay in allowed)
    if not in_layout or set(outside_training_domain(probe, cfg)) - {"load_xi"}:
        st.warning("Geometria lub wzór dostępności czujników wykracza poza warunki treningu detektora.")
    st.caption("Klasy obejmują zdrową belkę i pojedyncze osłabienie efektywnego EI na całej ćwiartce długości. "
               "Walidacja dotyczy danych syntetycznych.")
    reading_table(obs)
