"""AI models page: hyperparameters and training, learning curves, effectiveness, comparison and the library."""
from pathlib import Path

import pandas as pd
import streamlit as st

from beam_project.evaluation.model_metrics import SPLITS, evaluate_load_model
from beam_project.models.layers import n_parameters
from beam_project.training import runs
from beam_project.training.hyperparams import SCHEDULERS, load_hyperparameters
from beam_project.training.jobs import TrainingJob
from beam_project.ui.common import config, load_run, threshold_input
from beam_project.ui.state import init
from beam_project.visualization import model_charts as charts
from beam_project.visualization.model_report import HYPER_LABELS, library_files

PROJECT = Path(__file__).resolve().parents[3]
KIND = "loads"  # the only model in the registry (D-030)
LR_CHOICES = [1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2]
WD_CHOICES = [0.0, 1e-4, 1e-3, 1e-2, 5e-2, 1e-1]
STOP_LABELS = {"max_epochs": "limit epok", "early_stopping": "early stopping", "user": "ręcznie"}

BASIC_COLUMNS = ["Model", "Warstwy", "Parametry", "Czas treningu [min]", "Trafność liczby sił", "F1 wykrywania",
                 "MAE sił, 3 wyjścia [N]", "Błąd σ (mediana)"]


@st.cache_resource
def jobs():
    return {}


def running_job():
    return next((job for job in jobs().values() if job.running), None)


def dataset_options():
    data = PROJECT / "data"
    found = [p for p in sorted(data.iterdir()) if (p / "prepared/normalization.json").is_file()] if data.is_dir() else []
    return [str(p.relative_to(PROJECT)) for p in found]


@st.cache_data(show_spinner="Ewaluacja modelu na zamrożonych pomiarach…", max_entries=32)
def _load_evaluation(path, source, split, level, threshold, modified):
    return evaluate_load_model(path, config(), PROJECT / source, split, level, threshold=threshold)


def cached_load_evaluation(path, source, split, level, threshold=None):
    return _load_evaluation(path, str(source), split, level, threshold, Path(path).stat().st_mtime_ns)


def evaluation(run, split="val", level=None, threshold=None):
    """Evaluation bundle of a model, or None (with a message) when the dataset is missing.
    Without ``threshold`` the activation threshold stored with the model is used."""
    if not (PROJECT / run.source / "prepared").is_dir():
        st.warning(f"Brak zbioru danych `{run.source}` użytego do treningu — ewaluacja niedostępna.")
        return None
    return cached_load_evaluation(str(run.checkpoint), run.source, split,
                                  config()["noise"]["base_level"] if level is None else level, threshold)


def hyper_table(hp):
    return pd.DataFrame({"Hiperparametr": [HYPER_LABELS.get(k, k) for k in hp],
                         "Wartość": [", ".join(map(str, v)) if isinstance(v, list) else str(v) for v in hp.values()]})


# ----------------------------------------------------------------------------------------------- page

def models_page():
    cfg = config()
    st.title("Modele AI")
    st.caption("Sieć neuronowa regresyjna identyfikująca siły na belce: zmiana hiperparametrów i trening, przebieg uczenia, "
               "skuteczność na zamrożonych pomiarach, porównanie wariantów i biblioteka zapisanych modeli.")
    kind = KIND
    available = runs.list_runs(kind)
    selected = selection_bar(kind, available)
    tabs = st.tabs(["Trening i hiperparametry", "Krzywe uczenia", "Skuteczność", "Porównanie modeli",
                    "Biblioteka modeli", "Architektura"])
    with tabs[0]:
        training_tab(cfg, kind)
    if selected is None:
        for tab in tabs[1:]:
            tab.info("Brak wytrenowanego modelu. Uruchom trening w pierwszej zakładce.")
        return
    with tabs[1]:
        curves_tab(selected)
    with tabs[2]:
        effectiveness_tab(selected)
    with tabs[3]:
        comparison_tab(kind, available, selected)
    with tabs[4]:
        library_tab(kind, available)
    with tabs[5]:
        architecture_tab(selected)


def _select(kind, key):
    st.session_state[f"w_selected_{kind}"] = key


def _request_selection(kind, key):
    """Select a model on the next run; outside callbacks the selector widget may already exist in this run."""
    st.session_state[f"pending_selected_{kind}"] = key


def _activate(run):
    runs.set_active(run)
    st.session_state[f"w_model_{run.kind}"] = run.key


def selection_bar(kind, available):
    if not available:
        return None
    keys = [r.key for r in available]
    active = runs.active_run(kind)
    state = f"w_selected_{kind}"
    pending = st.session_state.pop(f"pending_selected_{kind}", None)
    if pending in keys:
        st.session_state[state] = pending
    if st.session_state.get(state) not in keys:
        st.session_state[state] = active.key
    with st.container(border=True):
        cols = st.columns([4, 2, 2], vertical_alignment="bottom")
        key = cols[0].selectbox("Analizowany model", keys, key=state,
                                format_func=lambda k: next(r.label for r in available if r.key == k)
                                + ("  ✓ aktywny" if k == active.key else ""))
        run = next(r for r in available if r.key == key)
        cols[1].button("Ustaw jako aktywny", on_click=_activate, args=(run,), disabled=run.key == active.key,
                       width="stretch", icon=":material/check_circle:",
                       help="Aktywny model jest używany na stronach Inverse Analysis i Virtual Sensing.")
        with cols[2].popover("Zapisz w bibliotece", icon=":material/bookmark_add:", width="stretch",
                             disabled=run.origin == "library"):
            save_form(run)
        hp = run.hyperparameters
        best = run.best_epoch
        parts = [f"aktywny w aplikacji: **{active.name}**"]
        if hp.get("hidden"):
            parts.append(f"warstwy {'-'.join(map(str, hp['hidden']))}")
        if best:
            parts.append(f"najlepsza epoka {best}")
        if run.card.get("note"):
            parts.append(run.card["note"])
        st.caption(" · ".join(parts))
    return run


def save_form(run):
    with st.form(f"save_{run.key}"):
        title = st.text_input("Nazwa modelu", placeholder="np. szeroka sieć 256×3, dropout 0.1")
        note = st.text_area("Notatka", placeholder="Co zmieniono i dlaczego warto do niego wrócić")
        if not st.form_submit_button("Zapisz", type="primary"):
            return
    try:
        with st.spinner("Ewaluacja i zapis wykresów…"):
            files = library_files(run, title, note, evaluation(run))
            saved = runs.save_to_library(run, title, note, files)
    except (ValueError, FileExistsError) as err:
        st.error(str(err))
        return
    _request_selection(run.kind, saved.key)
    st.success(f"Zapisano „{title}” w bibliotece.")
    st.rerun()


# ------------------------------------------------------------------------------------------- training

def _hidden(text):
    try:
        widths = [int(v) for v in str(text).replace(";", ",").replace("x", ",").split(",") if v.strip()]
    except ValueError:
        raise ValueError("Warstwy ukryte podaj jako liczby całkowite oddzielone przecinkami, np. 128, 256, 128.")
    if not widths or min(widths) < 1 or max(widths) > 2048 or len(widths) > 8:
        raise ValueError("Podaj od 1 do 8 warstw o szerokości 1–2048.")
    return widths


def training_tab(cfg, kind):
    job = jobs().get(kind)
    live_progress(kind)
    other = running_job()
    if job is not None and job.running:
        return
    st.markdown("Ustaw hiperparametry i uruchom trening. Trening działa w tle — możesz w tym czasie przeglądać "
                "inne zakładki i strony. Każdy przebieg zapisuje się w `artifacts/runs/`; najlepsze modele "
                "zapisz w bibliotece przyciskiem nad zakładkami.")
    hyper, source, label, submitted = load_form(cfg)
    if not submitted:
        return
    if other is not None:
        st.error("Trwa już inny trening. Poczekaj na jego koniec albo go zatrzymaj.")
        return
    try:
        from beam_project.training.train_loads import fit
        hp = load_hyperparameters(cfg, hyper)
        out = runs.new_run_path(kind, label)
        jobs()[kind] = TrainingJob(kind, fit, hp["max_epochs"], hp, cfg=cfg, source=PROJECT / source,
                                   out=out, hyper=hyper)
    except ValueError as err:
        st.error(str(err))
        return
    st.rerun()


def _common_fields(prefix, defaults):
    """Architecture and optimiser widgets; returns the overrides."""
    st.markdown("##### Architektura sieci")
    c = st.columns(3)
    init(f"{prefix}hidden", ", ".join(map(str, defaults["hidden"])))
    hidden = c[0].text_input("Warstwy ukryte (szerokości)", key=f"{prefix}hidden",
                             help="Liczba neuronów w kolejnych warstwach, np. 128, 256, 128.")
    init(f"{prefix}activation", defaults["activation"])
    activation = c[1].selectbox("Funkcja aktywacji", ["relu", "gelu", "silu", "tanh"], key=f"{prefix}activation")
    init(f"{prefix}dropout", defaults["dropout"])
    dropout = c[2].slider("Dropout", 0.0, 0.5, step=0.05, key=f"{prefix}dropout")
    st.markdown("##### Optymalizacja (AdamW)")
    c = st.columns(3)
    init(f"{prefix}lr", defaults["lr"])
    lr = c[0].select_slider("Learning rate", LR_CHOICES, key=f"{prefix}lr", format_func=lambda v: f"{v:g}")
    init(f"{prefix}wd", defaults["weight_decay"])
    weight_decay = c[1].select_slider("Weight decay", WD_CHOICES, key=f"{prefix}wd", format_func=lambda v: f"{v:g}")
    init(f"{prefix}batch", defaults["batch_size"])
    batch = c[2].select_slider("Batch size", [32, 64, 128, 256, 512, 1024], key=f"{prefix}batch")
    c = st.columns(3)
    init(f"{prefix}epochs", defaults["max_epochs"])
    epochs = c[0].slider("Maksymalna liczba epok", 5, 400, step=5, key=f"{prefix}epochs")
    init(f"{prefix}patience", defaults["patience"])
    patience = c[1].slider("Early stopping: epoki bez poprawy", 3, 60, key=f"{prefix}patience")
    init(f"{prefix}scheduler", defaults["scheduler"])
    scheduler = c[2].selectbox("Harmonogram learning rate", SCHEDULERS, key=f"{prefix}scheduler",
                               format_func={"none": "stały", "cosine": "cosinusowy",
                                            "plateau": "redukcja przy plateau"}.get)
    return dict(hidden=hidden, activation=activation, dropout=dropout, lr=lr, weight_decay=weight_decay,
                batch_size=batch, max_epochs=epochs, patience=patience, scheduler=scheduler)


def _dataset_field(key):
    options = dataset_options()
    if not options:
        st.error("Brak przygotowanego zbioru danych w `data/`. Komendy generacji podaje README.")
        st.stop()
    init(key, "data/target" if "data/target" in options else options[-1])
    if st.session_state[key] not in options:
        st.session_state[key] = options[-1]
    return st.selectbox("Zbiór danych", options, key=key,
                        help="data/target: 28 000 przypadków treningowych; data/pilot i data/sample są małe "
                             "i służą do szybkich prób.")


def load_form(cfg):
    defaults = load_hyperparameters(cfg)
    with st.form("train_loads_form"):
        overrides = _common_fields("w_hpl_", defaults)
        st.markdown("##### Funkcja straty: α·SmoothL1(F/F_ref) + β·SmoothL1(ξ)")
        c = st.columns(5)
        init("w_hpl_alpha", defaults["loss_alpha"])
        alpha = c[0].number_input("α — waga błędu sił", 0.0, 20.0, step=0.25, key="w_hpl_alpha",
                                  help="Błąd wszystkich trzech wyjść; nieistniejąca siła ma cel 0 N.")
        init("w_hpl_beta", defaults["loss_beta"])
        beta = c[1].number_input("β — waga błędu położeń", 0.0, 20.0, step=0.25, key="w_hpl_beta",
                                 help="Błąd położeń liczony tylko dla sił, które naprawdę istnieją.")
        init("w_hpl_fref", defaults["F_ref"])
        fref = c[2].number_input("F_ref [N]", 10.0, 1000.0, step=10.0, key="w_hpl_fref")
        init("w_hpl_delta", defaults["smooth_l1_delta"])
        delta = c[3].number_input("δ — przejście Smooth L1", 0.001, 1.0, step=0.01, format="%.3f", key="w_hpl_delta",
                                  help="Poniżej δ błąd jest kwadratowy, powyżej liniowy (0,02 odpowiada 5 N i 0,02 L). "
                                       "Duże δ działa jak MSE i tworzy małe, nieistniejące siły.")
        init("w_hpl_threshold", defaults["activation_threshold"])
        threshold = c[4].number_input("Próg aktywacji siły [N]", 0.5, 100.0, step=0.5, key="w_hpl_threshold",
                                      help="Wyjścia poniżej progu oznaczają brak siły. Próg nie wpływa na uczenie wag; "
                                           "zapisuje się z modelem i można go zmienić później.")
        st.markdown("##### Dane i augmentacja pomiarów")
        c = st.columns(3)
        with c[0]:
            source = _dataset_field("w_hpl_source")
        init("w_hpl_fraction", 1.0)
        fraction = c[1].slider("Część zbioru treningowego", 0.05, 1.0, step=0.05, key="w_hpl_fraction",
                               help="Mniejsza część skraca trening i pozwala zbadać wpływ liczby danych.")
        init("w_hpl_seed", defaults["seed"])
        seed = c[2].number_input("Seed treningu", 0, 10**6, key="w_hpl_seed")
        c = st.columns(3)
        init("w_hpl_noise", defaults["noise_levels"])
        noise = c[0].multiselect("Poziomy szumu w treningu", cfg["noise"]["levels"], key="w_hpl_noise",
                                 format_func=lambda r: f"{r:.0%}")
        init("w_hpl_layouts", defaults["layouts"])
        layouts = c[1].multiselect("Układy czujników w treningu", list(cfg["sensors"]["layouts"]), key="w_hpl_layouts")
        init("w_hpl_fail", defaults["max_failures"])
        failures = c[2].slider("Maks. utraconych kanałów", 0, 3, key="w_hpl_fail")
        label = st.text_input("Nazwa przebiegu (opcjonalnie)", key="w_hpl_label", placeholder="np. dropout-0.1")
        st.caption("Jedna epoka na pełnym zbiorze docelowym trwa około 1 s na CPU. Walidacja w trakcie treningu "
                   "używa zamrożonych pomiarów S8 z szumem 1%.")
        submitted = st.form_submit_button("Rozpocznij trening", type="primary", icon=":material/play_arrow:")
    if not submitted:
        return None, source, label, False
    try:
        overrides["hidden"] = _hidden(overrides["hidden"])
    except ValueError as err:
        st.error(str(err))
        return None, source, label, False
    overrides.update(loss_alpha=alpha, loss_beta=beta, F_ref=fref, smooth_l1_delta=delta,
                     activation_threshold=threshold, train_fraction=fraction, seed=int(seed), noise_levels=sorted(noise),
                     layouts=layouts, max_failures=failures)
    return overrides, source, label, True


def _finish(kind, open_run):
    job = jobs().pop(kind, None)
    if open_run and job is not None:
        _request_selection(kind, f"run:{Path(job.out).name}")


@st.fragment(run_every=1.0)
def live_progress(kind):
    job = jobs().get(kind)
    if job is None:
        return
    history = list(job.history)
    with st.container(border=True):
        if job.running:
            st.markdown(f"**Trening w toku** · `{Path(job.out).name}`")
        elif job.status == "failed":
            st.error(f"Trening przerwany błędem: {job.error}")
        else:
            st.success(f"Trening zakończony ({'zatrzymany ręcznie' if job.status == 'stopped' else 'ukończony'}) · "
                       f"`{Path(job.out).name}`")
        epoch = history[-1]["epoch"] if history else 0
        st.progress(min(epoch / job.max_epochs, 1.0),
                    text=f"Epoka {epoch} / {job.max_epochs} · {job.elapsed:.0f} s")
        if history:
            best = min(history, key=lambda r: r["val_loss"])
            cols = st.columns(4)
            cols[0].metric("Strata walidacyjna", f"{history[-1]['val_loss']:.4f}")
            cols[1].metric("Najlepsza (epoka)", f"{best['val_loss']:.4f} ({best['epoch']})")
            cols[2].metric("Trafność liczby sił", f"{history[-1]['val_accuracy']:.1%}")
            cols[3].metric("MAE wartości sił", f"{history[-1]['val_force_mae_N']:.1f} N")
            left, right = st.columns(2)
            left.plotly_chart(charts.loss_curves(history, best["epoch"]), key=f"live_loss_{kind}")
            right.plotly_chart(charts.metric_curves({"walidacja": history}, "val_accuracy"),
                               key=f"live_acc_{kind}")
        elif job.running:
            st.caption("Przygotowanie danych i test przeuczenia na małej próbce…")
        if job.running:
            st.button("Zatrzymaj trening (zachowa najlepszy checkpoint)", on_click=job.stop, icon=":material/stop:",
                      key=f"stop_{kind}")
            return
        # Buttons inside a fragment rerun only the fragment; the model selector above the tabs must be redrawn,
        # otherwise "Analizuj nowy model" would leave the previous model selected (and saved to the library).
        cols = st.columns(4)
        if job.status != "failed" and cols[0].button("Analizuj nowy model", type="primary", key=f"open_{kind}"):
            _finish(kind, True)
            st.rerun(scope="app")
        if cols[1].button("Zamknij panel", key=f"close_{kind}"):
            _finish(kind, False)
            st.rerun(scope="app")
    if not getattr(job, "announced", False):
        job.announced = True
        st.rerun()


# ------------------------------------------------------------------------------------------ curves

def curves_tab(run):
    history = run.history
    if not history:
        st.info("Ten model nie ma zapisanej historii treningu.")
        return
    summary = run.summary
    cols = st.columns(5)
    best = run.best_epoch
    cols[0].metric("Najlepsza epoka", best or "—")
    cols[1].metric("Przebytych epok", len(history))
    val = [r["val_loss"] for r in history if "val_loss" in r]
    cols[2].metric("Min. strata walidacyjna", f"{min(val):.4f}" if val else "—")
    time_s = summary.get("train_time_s") or (history[-1].get("time_s") if history else None)
    cols[3].metric("Czas treningu", f"{time_s/60:.1f} min" if time_s else "—")
    stopped = summary.get("stopped_by")
    cols[4].metric("Zakończenie", STOP_LABELS.get(stopped, "—"))
    left, right = st.columns(2)
    with left:
        log = st.toggle("Skala logarytmiczna straty", key="w_curves_log")
        st.plotly_chart(charts.loss_curves(history, best, log), key="curves_loss")
    with right:
        metrics = [m for m in ("val_accuracy", "val_force_mae_N", "val_position_mae_xi", "lr")
                   if any(m in r for r in history)]
        if metrics:
            metric = st.selectbox("Metryka w kolejnych epokach", metrics, format_func=charts.METRIC_LABELS.get,
                                  key="w_curves_metric")
            st.plotly_chart(charts.metric_curves({run.name: history}, metric, {run.name: best}),
                            key="curves_metric")
    st.caption("Strata walidacyjna bywa niższa od treningowej: trening losuje trudniejsze pomiary (szum do 10%, "
               "utrata kanałów, układy S3–S12), a walidacja ma stały szum 1% i układ S8. Zapisany checkpoint "
               "to epoka z najniższą stratą walidacyjną.")
    with st.expander("Hiperparametry i metadane przebiegu"):
        left, right = st.columns(2)
        left.dataframe(hyper_table(run.hyperparameters), hide_index=True)
        pilot = summary.get("pilot")
        info = {"Folder": str(run.path.relative_to(PROJECT)) if PROJECT in run.path.parents else str(run.path),
                "Zbiór danych": str(run.source), "Utworzono (UTC)": run.created,
                "Przypadki treningowe": summary.get("n_train"), "Parametry sieci": summary.get("n_parameters")}
        if pilot:
            info["Test przeuczenia: trafność liczby sił"] = f"{pilot['count_accuracy']:.0%}"
            info["Test przeuczenia: strata start → koniec"] = f"{pilot['loss_start']:.3f} → {pilot['loss_end']:.3f}"
        right.dataframe(pd.DataFrame({"Pole": list(info), "Wartość": [str(v) for v in info.values()]}),
                        hide_index=True)
        st.download_button("Pobierz historię (CSV)", pd.DataFrame(history).to_csv(index=False),
                           f"{run.path.name}_history.csv", "text/csv")


# ----------------------------------------------------------------------------------- effectiveness

def _split_choice(key):
    init(key, "val")
    split = st.radio("Zbiór", list(SPLITS), key=key, horizontal=True, format_func=SPLITS.get)
    if split != "val":
        st.caption("Zbiór testowy i OOD służą do końcowego porównania zamrożonych modeli. "
                   "Hiperparametry dobieraj na walidacji, aby nie dopasować ich do testu.")
    return split


def main_scores(s, detection, field):
    """The four scores that answer what a user wants to know about a model."""
    cols = st.columns(4)
    cols[0].metric("Ile sił? Trafność", f"{s['accuracy']:.1%}", help="Udział przypadków z poprawną liczbą sił, czyli "
                   "liczbą wyjść sieci, które osiągają próg aktywacji. Więcej = lepiej.")
    cols[1].metric("Gdzie? F1 wykrywania", f"{detection['f1']:.1%}", help="Siła jest wykryta, gdy predykcja leży do 0,05 L od "
                   "prawdziwej. F1 łączy siły pominięte i nadmiarowe. Więcej = lepiej.")
    cols[2].metric("Jak duże? Średni błąd siły", f"{s['force_mae_all_N']:.1f} N", help="Średnia po wszystkich trzech "
                   "wyjściach; nieistniejąca siła ma wartość 0 N. Mniej = lepiej.")
    cols[3].metric("Naprężenia: typowy błąd", f"{field['sigma_rel_error_median']:.1%}", help="Virtual Sensing: RMS błędu naprężenia "
                   "względem maksimum pola, mediana po przypadkach. Mniej = lepiej.")


def effectiveness_tab(run):
    cfg = config()
    c = st.columns([3, 2, 2])
    with c[0]:
        split = _split_choice("w_eff_split")
    init("w_eff_level", cfg["noise"]["base_level"])
    level = c[1].select_slider("Szum pomiarów", cfg["noise"]["levels"], key="w_eff_level",
                               format_func=lambda r: f"{r:.0%}")
    threshold = threshold_input(run, load_run(run)[0], c[2])
    result = evaluation(run, split, level, threshold)
    if result is None:
        return
    s, field, frame, detection = result["summary"], result["field"], result["predictions"], result["detection"]
    st.markdown(f"**{s['n']} przypadków, {s['geometries']} geometrii niewidzianych w treningu, układ S8 "
                f"(ugięcia + odkształcenia), szum {level:.0%}, próg aktywacji {threshold:g} N.**")
    main_scores(s, detection, field)
    if not st.toggle("Pokaż szczegółową analizę", key="w_eff_details",
                     help="Macierz pomyłek, wpływ progu i szumu, rozkłady błędów oraz rekonstrukcja pól."):
        return
    cols = st.columns(4)
    cols[0].metric("MAE sumy sił", f"{s['sum_force_mae_N']:.1f} N", help="Suma sił jest dobrze identyfikowalna "
                   "nawet przy niejednoznacznej liczbie sił.")
    cols[1].metric("MAE momentu utwierdzenia", f"{s['moment_mae_Nm']:.2f} N·m")
    cols[2].metric("Precyzja / czułość wykrywania", f"{detection['precision']:.0%} / {detection['recall']:.0%}")
    cols[3].metric("Macro F1 liczby sił", f"{s['macro_f1']:.3f}")

    st.markdown("#### Liczba sił wyznaczona progiem aktywacji")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(charts.confusion_chart(s["confusion"]), key="eff_confusion")
    with right:
        st.plotly_chart(charts.threshold_chart(result["threshold_sweep"], threshold), key="eff_threshold")
    sweep = result["threshold_sweep"]
    best = sweep.loc[sweep.accuracy.idxmax()]
    st.caption(f"Za mało sił: {s['missing_share']:.1%} przypadków, za dużo: {s['extra_share']:.1%}. Najwyższą trafność "
               f"na tym zbiorze ({best.accuracy:.1%}) daje próg {best.threshold_N:g} N; wybieraj go na walidacji. "
               "Pomyłki między K=2 i K=3 wynikają w dużej mierze z fizyki: rozbicie siły na dwie bliskie daje prawie "
               "te same pomiary (raport identyfikowalności, DECISIONS Q-001).")

    st.markdown("#### Wartości i położenia sił (przypadki z trafną liczbą sił)")
    left, right = st.columns(2)
    left.plotly_chart(charts.parity_chart(frame, "F"), key="eff_parity_F")
    right.plotly_chart(charts.parity_chart(frame, "xi"), key="eff_parity_x")
    left, right = st.columns(2)
    with left:
        errors = {"force_mae_all_N": "MAE wartości sił, 3 wyjścia [N]", "sum_force_error_N": "Błąd sumy sił [N]",
                  "force_mae_N": "MAE sił przy trafnej liczbie sił [N]",
                  "position_mae_mm": "MAE położeń przy trafnej liczbie sił [mm]", "moment_error_Nm": "Błąd momentu [N·m]"}
        which = st.selectbox("Rozkład błędu", list(errors), format_func=errors.get, key="w_eff_hist")
        st.plotly_chart(charts.histogram(frame[which], errors[which]), key="eff_hist")
    with right:
        st.dataframe(result["per_k"].rename(columns={
            "accuracy": "trafność liczby sił", "force_mae_all_N": "MAE sił, 3 wyjścia [N]",
            "force_mae_N": "MAE sił* [N]", "position_mae_mm": "MAE położeń* [mm]",
            "sum_force_mae_N": "MAE sumy [N]"}).round(3), hide_index=True)
        st.caption("\\* tylko przypadki z trafną liczbą sił.")

    st.markdown("#### Odporność na szum")
    left, right = st.columns(2)
    with left:
        metric = st.selectbox("Metryka", ["accuracy", "macro_f1", "detection_f1", "force_mae_all_N", "sum_force_mae_N",
                                          "force_mae_N", "position_mae_mm", "moment_mae_Nm"], format_func=charts.METRIC_LABELS.get,
                              key="w_eff_noise_metric")
        st.plotly_chart(charts.noise_chart({run.name: result["noise_sweep"]}, metric), key="eff_noise")
    with right:
        st.markdown("**Trafność według prawdziwej liczby sił**")
        st.plotly_chart(charts.per_k_chart(result["per_k"], "accuracy"), key="eff_perk")

    st.markdown("#### Virtual Sensing — rekonstrukcja pól z przewidzianych sił")
    cols = st.columns(4)
    cols[0].metric("RMSE ugięcia poza czujnikami", f"{field['w_rmse_unseen_mm']:.3f} mm")
    cols[1].metric("RMSE naprężenia poza czujnikami", f"{field['sigma_rmse_unseen_MPa']:.2f} MPa")
    cols[2].metric("Błąd maks. ugięcia (mediana)", f"{field['w_max_abs_error_pct_median']:.1f}%")
    cols[3].metric("Błąd maks. naprężenia (mediana)", f"{field['sigma_max_abs_error_pct_median']:.1f}%")
    left, right = st.columns(2)
    left.plotly_chart(charts.field_error_profile(result["field_profile"], "w"), key="eff_profile_w")
    right.plotly_chart(charts.field_error_profile(result["field_profile"], "sigma"), key="eff_profile_s")
    st.caption(f"Pola na siatce 101 punktów dla {field['n']} losowych przypadków zbioru. Typowy błąd względny "
               f"(mediana): ugięcie {field['w_rel_error_median']:.1%}, naprężenie {field['sigma_rel_error_median']:.1%} "
               "maksimum pola.")
    loads = [c for c in frame if c[:-1] in ("true_F", "true_xi", "pred_F", "pred_xi")]
    st.download_button("Pobierz predykcje (CSV)", frame.fillna(dict.fromkeys(loads, 0.0)).to_csv(index=False),
                       f"predykcje_{split}.csv", "text/csv", help="Nieaktywne siły mają wartość i położenie 0.")


# ------------------------------------------------------------------------------------- comparison

def comparison_tab(kind, available, selected):
    labels = {r.key: r.label for r in available}
    active = runs.active_run(kind)
    defaults = list(dict.fromkeys([selected.key, active.key] + [r.key for r in available if r.origin == "library"]))[:8]
    state = f"w_compare_{kind}"
    if state in st.session_state:
        st.session_state[state] = [k for k in st.session_state[state] if k in labels]
    else:
        st.session_state[state] = defaults
    keys = st.multiselect("Porównywane modele (do 8)", list(labels), key=state, format_func=labels.get,
                          max_selections=8)
    chosen = sorted((r for r in available if r.key in keys), key=lambda r: r.summary.get("n_parameters") or 0)
    if not chosen:
        st.info("Wybierz co najmniej jeden model.")
        return
    histories = {r.name: r.history for r in chosen}
    best = {r.name: r.best_epoch for r in chosen}
    metrics = [m for m in ("val_loss", "train_loss", "val_accuracy", "val_force_mae_N", "val_position_mae_xi")
               if any(m in rec for h in histories.values() for rec in h)]
    left, right = st.columns(2)
    with left:
        metric = st.selectbox("Krzywa uczenia", metrics, format_func=charts.METRIC_LABELS.get, key="w_cmp_curve")
        st.plotly_chart(charts.metric_curves(histories, metric, best), key="cmp_curves")
    evaluate = st.toggle("Oblicz metryki skuteczności dla wybranych modeli (walidacja)", value=True, key="w_cmp_eval")
    rows, sizes, sweeps = [], [], {}
    for r in chosen:
        hp = r.hyperparameters
        time_s = r.summary.get("train_time_s")
        row = {"Model": r.name, "Źródło": runs.ORIGIN_LABELS[r.origin],
               "Warstwy": "-".join(map(str, hp.get("hidden", []))),
               "Parametry": r.summary.get("n_parameters"), "Aktywacja": hp.get("activation"),
               "Dropout": hp.get("dropout"), "LR": hp.get("lr"), "Batch": hp.get("batch_size"),
               "δ": hp.get("smooth_l1_delta"), "Próg [N]": hp.get("activation_threshold"),
               "Najlepsza epoka": r.best_epoch, "Czas treningu [min]": round(time_s / 60, 1) if time_s else None,
               "Min. strata wal.": min((h["val_loss"] for h in r.history if "val_loss" in h), default=None)}
        if evaluate:
            result = evaluation(r)
            if result is not None:
                s = result["summary"]
                row.update({"Trafność liczby sił": s["accuracy"], "Macro F1": s["macro_f1"],
                            "F1 wykrywania": result["detection"]["f1"], "MAE sił, 3 wyjścia [N]": s["force_mae_all_N"],
                            "MAE sumy sił [N]": s["sum_force_mae_N"],
                            "MAE położeń przy trafnej liczbie [mm]": s["position_mae_correct_K_mm"],
                            "Błąd σ (mediana)": result["field"]["sigma_rel_error_median"]})
                sweeps[r.name] = result["noise_sweep"]
                sizes.append(dict(model=r.name, layers=row["Warstwy"], parameters=row["Parametry"],
                                  accuracy=s["accuracy"], detection_f1=result["detection"]["f1"],
                                  force_mae_all_N=s["force_mae_all_N"], sum_force_mae_N=s["sum_force_mae_N"],
                                  moment_mae_Nm=s["moment_mae_Nm"],
                                  sigma_rel_error=result["field"]["sigma_rel_error_median"]))
        rows.append(row)
    table = pd.DataFrame(rows)
    if not st.toggle("Pokaż wszystkie hiperparametry i miary", key="w_cmp_all"):
        table = table[[c for c in BASIC_COLUMNS if c in table]]
    percent = ("Trafność liczby sił", "Macro F1", "F1 wykrywania", "Błąd σ (mediana)")
    columns = {c: st.column_config.NumberColumn(format="percent") for c in percent}
    columns.update({c: st.column_config.NumberColumn(format="%.1f") for c in table if c.startswith("MAE")})
    st.dataframe(table, hide_index=True, column_config=columns)
    if sweeps:
        with right:
            options = ["accuracy", "detection_f1", "force_mae_all_N", "sum_force_mae_N", "position_mae_mm"]
            metric = st.selectbox("Odporność na szum", options, format_func=charts.METRIC_LABELS.get,
                                  key="w_cmp_noise")
            st.plotly_chart(charts.noise_chart(sweeps, metric), key="cmp_noise")
        st.markdown("#### Wielkość sieci a skuteczność")
        options = ["accuracy", "detection_f1", "force_mae_all_N", "sum_force_mae_N", "moment_mae_Nm", "sigma_rel_error"]
        metric = st.selectbox("Metryka", options, format_func=charts.METRIC_LABELS.get, key="w_cmp_size")
        st.plotly_chart(charts.size_chart(pd.DataFrame(sizes), metric), key="cmp_size")
        st.caption("Każdy punkt to jeden trening. Małe różnice mogą wynikać z samego seedu; rozrzut między seedami "
                   "podaje raport `reports/architecture_study/report.md`.")


# ----------------------------------------------------------------------------------------- library

def _delete(run):
    runs.delete_run(run)
    st.session_state.pop(f"w_selected_{run.kind}", None)


def library_tab(kind, available):
    active = runs.active_run(kind)
    library = [r for r in available if r.origin == "library"]
    st.markdown("Zapisane modele mają kopię wag, hiperparametry, historię treningu, wyniki ewaluacji oraz "
                "wykresy PNG i kartę `README.md` w folderze `artifacts/library/`. Przełącz model aktywny, "
                "aby używać go na stronach testowania.")
    baseline = [r for r in available if r.origin == "baseline"]
    for run in baseline + library:
        with st.container(border=True):
            left, middle, right = st.columns([3, 4, 2])
            with left:
                st.markdown(f"**{run.name}**" + ("  · ✓ aktywny" if run.key == active.key else ""))
                if run.card.get("note"):
                    st.caption(run.card["note"])
                hp = run.hyperparameters
                details = [f"warstwy {'-'.join(map(str, hp.get('hidden', [])))}", f"{hp.get('activation')}",
                           f"lr {hp.get('lr'):g}" if hp.get("lr") else "", f"batch {hp.get('batch_size')}",
                           f"najlepsza epoka {run.best_epoch}"]
                st.caption(" · ".join(d for d in details if d))
                if run.card.get("saved_at"):
                    st.caption(f"Zapisano {run.card['saved_at'].replace('T', ' ')}")
            with middle:
                image = run.path / "training_curves.png"
                if image.is_file():
                    st.image(str(image))
                elif run.history:
                    st.plotly_chart(charts.loss_curves(run.history, run.best_epoch), key=f"lib_{run.key}")
            with right:
                st.button("Ustaw jako aktywny", key=f"act_{run.key}", on_click=_activate, args=(run,),
                          disabled=run.key == active.key, width="stretch")
                st.button("Analizuj", key=f"sel_{run.key}", on_click=_select, args=(kind, run.key), width="stretch")
                if run.origin == "library":
                    with st.popover("Usuń", width="stretch"):
                        st.write("Usunąć model z biblioteki? Tej operacji nie można cofnąć.")
                        st.button("Usuń na stałe", key=f"del_{run.key}", type="primary", on_click=_delete, args=(run,))
    if not library:
        st.info("Biblioteka jest pusta. Wytrenuj model, a następnie zapisz go przyciskiem „Zapisz w bibliotece”.")
    scratch = [r for r in available if r.origin == "run"]
    with st.expander(f"Przebiegi robocze ({len(scratch)})"):
        for run in scratch:
            cols = st.columns([5, 2, 1], vertical_alignment="center")
            val = min((h["val_loss"] for h in run.history if "val_loss" in h), default=float("nan"))
            cols[0].markdown(f"`{run.path.name}` · min. strata wal. {val:.4f} · epok {len(run.history)}")
            cols[1].button("Analizuj", key=f"rsel_{run.key}", on_click=_select, args=(kind, run.key))
            cols[2].button("Usuń", key=f"rdel_{run.key}", on_click=_delete, args=(run,),
                           disabled=run.key == active.key)
    legacy = runs.legacy_runs(kind)
    if legacy:
        with st.expander(f"Modele poprzedniej architektury ({len(legacy)})"):
            st.caption("Te modele mają klasyfikator liczby sił i nie działają z obecną siecią regresyjną (D-031). "
                       "Wytrenuj je ponownie z tymi samymi hiperparametrami albo usuń.")
            for run in legacy:
                cols = st.columns([7, 1], vertical_alignment="center")
                cols[0].markdown(f"{run.label} · `{run.path.name}`")
                if run.origin != "baseline":
                    with cols[1].popover("Usuń"):
                        st.write("Usunąć model także ze wspólnego magazynu zespołu? Tej operacji nie można cofnąć.")
                        st.button("Usuń na stałe", key=f"legdel_{run.key}", type="primary", on_click=_delete, args=(run,))


# ------------------------------------------------------------------------------------ architecture

def architecture_tab(run):
    model, _ = load_run(run)
    arch = model.architecture
    names = ["wejście", *[f"ukryta {i}" for i in range(1, len(arch["hidden"]) + 1)]]
    widths = [54, *arch["hidden"]]
    outputs = [("głowa wartości sił", ["F1", "F2", "F3"]), ("głowa położeń", ["ξ1", "ξ2", "ξ3"])]
    left, right = st.columns([3, 2])
    left.plotly_chart(charts.architecture_chart(widths, names, outputs), key="arch_chart")
    with right:
        st.metric("Liczba parametrów", f"{n_parameters(model):,}".replace(",", " "))
        rows = [(name, f"Linear {model_in}→{model_out} + {arch['activation']}"
                 + (f" + dropout {arch['dropout']:g}" if arch["dropout"] else ""), model_in*model_out + model_out)
                for name, model_in, model_out in zip(names[1:], widths[:-1], widths[1:])]
        rows += [(name, f"Linear {arch['hidden'][-1]}→3 + {activation}", arch["hidden"][-1]*3 + 3)
                 for name, activation in (("głowa wartości sił", "sigmoid"), ("głowa położeń", "stick-breaking"))]
        st.dataframe(pd.DataFrame(rows, columns=["Warstwa", "Operacja", "Parametry"]), hide_index=True)
    domain = model.domain
    lo, hi = domain["load_xi"]
    st.markdown(f"""
**Jak działa identyfikator.** Wejście ma 54 cechy: 6 parametrów belki (L, b, h0, h1, h2, E) znormalizowanych
statystykami treningu, 12 ugięć i 12 odkształceń (podzielonych przez globalne RMS kanału) oraz 24 maski
dostępności — brakujący pomiar to zero i maska 0. Wspólny enkoder MLP zasila dwie głowy regresyjne:

* **głowa wartości sił** `[F1, F2, F3]` — przeskalowany sigmoid w zakresie 0–{domain["F"][1]:g} N; siła, której nie ma,
  ma cel 0 N,
* **głowa położeń** `[ξ1, ξ2, ξ3]` — położenia rosną wzdłuż belki, leżą w [{lo:g}; {hi:g}] L i zachowują odstęp co najmniej
  {domain["min_load_spacing_xi"]:g} L.

**Liczba sił** to liczba wyjść o wartości co najmniej równej progowi aktywacji (w tym modelu {model.activation_threshold:g} N).
Wartości i położenia pozostałych sił są zerowane. Sieć nie ma klasyfikatora.

**Strata:** `α·SmoothL1(F/F_ref) + β·SmoothL1(ξ)`. Błąd wartości obejmuje wszystkie trzy wyjścia, a błąd położeń tylko siły,
które naprawdę istnieją.
""")
