"""AI models page: hyperparameters and training, learning curves, effectiveness, comparison and the library."""
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from beam_project.evaluation.model_metrics import SPLITS, evaluate_detector, evaluate_load_model
from beam_project.models.layers import n_parameters
from beam_project.training import runs
from beam_project.training.hyperparams import SCHEDULERS, detector_hyperparameters, load_hyperparameters
from beam_project.training.jobs import TrainingJob
from beam_project.ui.common import config, load_run
from beam_project.ui.state import init
from beam_project.visualization import model_charts as charts
from beam_project.visualization.model_report import HYPER_LABELS, confusion_png, model_card, training_png

PROJECT = Path(__file__).resolve().parents[3]
DAMAGE_CONFIG = PROJECT / "configs/damage.yaml"
ZONE_LABELS = ["zdrowa", "strefa 1", "strefa 2", "strefa 3", "strefa 4"]
LR_CHOICES = [1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2]
WD_CHOICES = [0.0, 1e-4, 1e-3, 1e-2, 5e-2, 1e-1]
STOP_LABELS = {"max_epochs": "limit epok", "early_stopping": "early stopping", "user": "ręcznie"}


@st.cache_resource
def jobs():
    return {}


def metric_labels(kind):
    return charts.METRIC_LABELS if kind == "loads" else charts.DETECTOR_LABELS


def running_job():
    return next((job for job in jobs().values() if job.running), None)


def damage_settings():
    return yaml.safe_load(DAMAGE_CONFIG.read_text("utf8"))


def dataset_options():
    data = PROJECT / "data"
    found = [p for p in sorted(data.iterdir()) if (p / "prepared/normalization.json").is_file()] if data.is_dir() else []
    return [str(p.relative_to(PROJECT)) for p in found]


@st.cache_data(show_spinner="Ewaluacja modelu na zamrożonych pomiarach…", max_entries=32)
def _load_evaluation(path, source, split, level, modified):
    return evaluate_load_model(path, config(), PROJECT / source, split, level)


def cached_load_evaluation(path, source, split, level):
    return _load_evaluation(path, str(source), split, level, Path(path).stat().st_mtime_ns)


@st.cache_data(show_spinner="Ewaluacja detektora na nowych geometriach…", max_entries=16)
def _detector_evaluation(path, source, split, modified):
    return evaluate_detector(path, config(), PROJECT / source, split)


def cached_detector_evaluation(run, split):
    return _detector_evaluation(str(run.checkpoint), str(run.source), split, run.checkpoint.stat().st_mtime_ns)


def evaluation(run, split="val", level=None):
    """Evaluation bundle for any model kind, or None (with a message) when the dataset is missing."""
    if not (PROJECT / run.source / "prepared").is_dir():
        st.warning(f"Brak zbioru danych `{run.source}` użytego do treningu — ewaluacja niedostępna.")
        return None
    if run.kind == "loads":
        return cached_load_evaluation(str(run.checkpoint), run.source, split,
                                      config()["noise"]["base_level"] if level is None else level)
    return cached_detector_evaluation(run, split)


def hyper_table(hp):
    return pd.DataFrame({"Hiperparametr": [HYPER_LABELS.get(k, k) for k in hp],
                         "Wartość": [", ".join(map(str, v)) if isinstance(v, list) else str(v) for v in hp.values()]})


# ----------------------------------------------------------------------------------------------- page

def models_page():
    cfg = config()
    st.title("Modele AI")
    st.caption("Sieci neuronowe projektu: zmiana hiperparametrów i trening, przebieg uczenia, skuteczność "
               "na zamrożonych pomiarach, porównanie wariantów i biblioteka zapisanych modeli.")
    init("w_kind", "loads")
    kind = st.radio("Model", list(runs.KINDS), key="w_kind", horizontal=True,
                    format_func=lambda k: runs.KINDS[k].label, label_visibility="collapsed")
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
        effectiveness_tab(selected) if kind == "loads" else detector_effectiveness_tab(selected)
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
                       help="Aktywny model jest używany na stronach Inverse Analysis, Virtual Sensing i Diagnostyka.")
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
            result = evaluation(run)
            files = {"training_curves.png": training_png(run.history, run.best_epoch)}
            metrics = {}
            if result is not None:
                summary = result["summary"]
                labels = charts.K_LABELS if run.kind == "loads" else ZONE_LABELS
                files["confusion.png"] = confusion_png(summary["confusion"], labels, "Macierz pomyłek (walidacja)")
                metrics = {k: v for k, v in summary.items() if isinstance(v, (int, float))}
                if run.kind == "loads":
                    metrics.update({f"pole_{k}": v for k, v in result["field"].items()})
            files["README.md"] = model_card(title, note, runs.KINDS[run.kind].label, run.hyperparameters, metrics)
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
    hyper, source, label, submitted = (load_form(cfg) if kind == "loads" else detector_form())
    if not submitted:
        return
    if other is not None:
        st.error("Trwa już inny trening. Poczekaj na jego koniec albo go zatrzymaj.")
        return
    try:
        if kind == "loads":
            from beam_project.training.train_loads import fit
            hp = load_hyperparameters(cfg, hyper)
            out = runs.new_run_path(kind, label)
            jobs()[kind] = TrainingJob(kind, fit, hp["max_epochs"], hp, cfg=cfg, source=PROJECT / source,
                                       out=out, hyper=hyper)
        else:
            from beam_project.training.train_stiffness import fit
            settings = damage_settings()
            hp = detector_hyperparameters(settings, hyper)
            out = runs.new_run_path(kind, label)
            jobs()[kind] = TrainingJob(kind, fit, hp["max_epochs"], hp, cfg=cfg, settings=settings,
                                       source=PROJECT / source, out=out, hyper=hyper)
    except ValueError as err:
        st.error(str(err))
        return
    st.rerun()


def _common_fields(prefix, defaults):
    """Architecture and optimiser widgets shared by both forms; returns the overrides."""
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
        st.markdown("##### Funkcja straty: CE(K) + α·Huber(F/F_ref) + β·Huber(ξ)")
        c = st.columns(3)
        init("w_hpl_alpha", defaults["loss_alpha"])
        alpha = c[0].number_input("α — waga błędu sił", 0.0, 20.0, step=0.25, key="w_hpl_alpha")
        init("w_hpl_beta", defaults["loss_beta"])
        beta = c[1].number_input("β — waga błędu położeń", 0.0, 20.0, step=0.25, key="w_hpl_beta")
        init("w_hpl_fref", defaults["F_ref"])
        fref = c[2].number_input("F_ref [N]", 10.0, 1000.0, step=10.0, key="w_hpl_fref")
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
    overrides.update(loss_alpha=alpha, loss_beta=beta, F_ref=fref, train_fraction=fraction, seed=int(seed),
                     noise_levels=sorted(noise), layouts=layouts, max_failures=failures)
    return overrides, source, label, True


def detector_form():
    settings = damage_settings()
    defaults = detector_hyperparameters(settings)
    with st.form("train_detector_form"):
        overrides = _common_fields("w_hpd_", defaults)
        st.markdown("##### Eksperyment diagnostyczny")
        c = st.columns(3)
        init("w_hpd_loss", tuple(defaults["stiffness_loss"]))
        loss = c[0].slider("Zakres spadku sztywności w treningu", 0.05, 0.8, step=0.05, key="w_hpd_loss")
        init("w_hpd_noise", defaults["noise_levels"])
        noise = c[1].multiselect("Poziomy szumu w treningu", [0.0, 0.01, 0.03, 0.05], key="w_hpd_noise",
                                 format_func=lambda r: f"{r:.0%}")
        init("w_hpd_seed", defaults["seed"])
        seed = c[2].number_input("Seed treningu", 0, 10**6, key="w_hpd_seed")
        source = _dataset_field("w_hpd_source")
        label = st.text_input("Nazwa przebiegu (opcjonalnie)", key="w_hpd_label")
        st.caption("Przygotowanie sygnatur dla wszystkich geometrii trwa kilka sekund, epoka — ułamek sekundy.")
        submitted = st.form_submit_button("Rozpocznij trening", type="primary", icon=":material/play_arrow:")
    if not submitted:
        return None, source, label, False
    try:
        overrides["hidden"] = _hidden(overrides["hidden"])
    except ValueError as err:
        st.error(str(err))
        return None, source, label, False
    overrides.update(stiffness_loss=list(loss), noise_levels=sorted(noise), seed=int(seed))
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
            cols[2].metric("Trafność walidacyjna", f"{history[-1]['val_accuracy']:.1%}")
            if "val_force_mae_N" in history[-1]:
                cols[3].metric("MAE siły przy trafnym K", f"{history[-1]['val_force_mae_N']:.1f} N")
            else:
                cols[3].metric("Learning rate", f"{history[-1]['lr']:.2g}")
            left, right = st.columns(2)
            left.plotly_chart(charts.loss_curves(history, best["epoch"]), key=f"live_loss_{kind}")
            right.plotly_chart(charts.metric_curves({"walidacja": history}, "val_accuracy", labels=metric_labels(kind)),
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
            metric = st.selectbox("Metryka w kolejnych epokach", metrics, format_func=metric_labels(run.kind).get,
                                  key="w_curves_metric")
            st.plotly_chart(charts.metric_curves({run.name: history}, metric, {run.name: best}, metric_labels(run.kind)),
                            key="curves_metric")
    if run.kind == "loads":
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
            info["Test przeuczenia: trafność K"] = f"{pilot['count_accuracy']:.0%}"
            info["Test przeuczenia: strata start → koniec"] = f"{pilot['loss_start']:.3f} → {pilot['loss_end']:.3f}"
        right.dataframe(pd.DataFrame({"Pole": list(info), "Wartość": [str(v) for v in info.values()]}),
                        hide_index=True)
        st.download_button("Pobierz historię (CSV)", pd.DataFrame(history).to_csv(index=False),
                           f"{run.path.name}_history.csv", "text/csv")


# ----------------------------------------------------------------------------------- effectiveness

def _split_choice(key, options=("val", "test", "ood")):
    init(key, "val")
    split = st.radio("Zbiór", options, key=key, horizontal=True, format_func=SPLITS.get)
    if split != "val":
        st.caption("Zbiór testowy i OOD służą do końcowego porównania zamrożonych modeli. "
                   "Hiperparametry dobieraj na walidacji, aby nie dopasować ich do testu.")
    return split


def effectiveness_tab(run):
    cfg = config()
    c = st.columns([3, 2])
    with c[0]:
        split = _split_choice("w_eff_split")
    init("w_eff_level", cfg["noise"]["base_level"])
    level = c[1].select_slider("Szum pomiarów", cfg["noise"]["levels"], key="w_eff_level",
                               format_func=lambda r: f"{r:.0%}")
    result = evaluation(run, split, level)
    if result is None:
        return
    s, field, frame = result["summary"], result["field"], result["predictions"]
    st.markdown(f"**{s['n']} przypadków, {s['geometries']} geometrii niewidzianych w treningu, układ S8 "
                f"(ugięcia + odkształcenia), szum {level:.0%}.**")
    cols = st.columns(6)
    cols[0].metric("Trafność K", f"{s['accuracy']:.1%}")
    cols[1].metric("Macro F1 (K)", f"{s['macro_f1']:.3f}")
    cols[2].metric("MAE sumy sił", f"{s['sum_force_mae_N']:.1f} N", help="Suma sił jest dobrze identyfikowalna "
                   "nawet przy niejednoznacznym K.")
    cols[3].metric("MAE momentu utwierdzenia", f"{s['moment_mae_Nm']:.2f} N·m")
    cols[4].metric("Błąd pola σ (mediana)", f"{field['sigma_rel_error_median']:.1%}",
                   help="Virtual Sensing A: RMS błędu naprężenia względem maksimum pola, mediana po przypadkach.")
    cols[5].metric("Kalibracja ECE", f"{s['ece']:.3f}", help="Expected Calibration Error pewności K (0 = idealnie).")

    st.markdown("#### Liczba sił")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(charts.confusion_chart(s["confusion"], charts.K_LABELS), key="eff_confusion")
    with right:
        st.plotly_chart(charts.per_k_chart(result["per_k"], "accuracy"), key="eff_perk")
    st.caption("Pomyłki między K=2 i K=3 wynikają w dużej mierze z fizyki: rozbicie siły na dwie bliskie daje "
               "prawie te same pomiary (raport identyfikowalności, DECISIONS Q-001).")

    st.markdown("#### Wartości i położenia sił (przypadki z trafnym K)")
    left, right = st.columns(2)
    left.plotly_chart(charts.parity_chart(frame, "F"), key="eff_parity_F")
    right.plotly_chart(charts.parity_chart(frame, "xi"), key="eff_parity_x")
    left, right = st.columns(2)
    with left:
        errors = {"sum_force_error_N": "Błąd sumy sił [N]", "force_mae_N": "MAE sił przy trafnym K [N]",
                  "position_mae_mm": "MAE położeń przy trafnym K [mm]", "moment_error_Nm": "Błąd momentu [N·m]"}
        which = st.selectbox("Rozkład błędu", list(errors), format_func=errors.get, key="w_eff_hist")
        st.plotly_chart(charts.histogram(frame[which], errors[which]), key="eff_hist")
    with right:
        st.dataframe(result["per_k"].rename(columns={"K": "K", "n": "n", "accuracy": "trafność K",
                                                      "force_mae_N": "MAE sił [N]", "position_mae_mm": "MAE położeń [mm]",
                                                      "sum_force_mae_N": "MAE sumy [N]"}).round(3), hide_index=True)

    st.markdown("#### Odporność na szum i wiarygodność")
    left, right = st.columns(2)
    with left:
        metric = st.selectbox("Metryka", ["accuracy", "macro_f1", "sum_force_mae_N", "force_mae_N",
                                          "position_mae_mm", "moment_mae_Nm"], format_func=charts.METRIC_LABELS.get,
                              key="w_eff_noise_metric")
        st.plotly_chart(charts.noise_chart({run.name: result["noise_sweep"]}, metric), key="eff_noise")
    with right:
        st.plotly_chart(charts.calibration_chart(result["calibration"], s["ece"]), key="eff_calibration")

    st.markdown("#### Virtual Sensing — rekonstrukcja pól z przewidzianych sił")
    cols = st.columns(4)
    cols[0].metric("RMSE ugięcia poza czujnikami", f"{field['w_rmse_unseen_mm']:.3f} mm")
    cols[1].metric("RMSE naprężenia poza czujnikami", f"{field['sigma_rmse_unseen_MPa']:.2f} MPa")
    cols[2].metric("Błąd maks. ugięcia (mediana)", f"{field['w_max_abs_error_pct_median']:.1f}%")
    cols[3].metric("Błąd maks. naprężenia (mediana)", f"{field['sigma_max_abs_error_pct_median']:.1f}%")
    left, right = st.columns(2)
    left.plotly_chart(charts.field_error_profile(result["field_profile"], "w"), key="eff_profile_w")
    right.plotly_chart(charts.field_error_profile(result["field_profile"], "sigma"), key="eff_profile_s")
    st.caption(f"Pola na siatce 101 punktów dla {field['n']} losowych przypadków zbioru. Mimo trafności K "
               f"{s['accuracy']:.0%} pola odtwarzane są z małym błędem — to główna wartość Virtual Sensing.")
    st.download_button("Pobierz predykcje (CSV)", frame.to_csv(index=False), f"predykcje_{split}.csv", "text/csv")


def detector_effectiveness_tab(run):
    split = _split_choice("w_deff_split", ("val", "test"))
    result = evaluation(run, split)
    if result is None:
        return
    s = result["summary"]
    st.markdown(f"**{s['n_test']} prób kontrolnych na geometriach niewidzianych w treningu, pełny układ S12, szum 1%.**")
    cols = st.columns(4)
    cols[0].metric("Trafność", f"{s['accuracy']:.1%}")
    cols[1].metric("Macro F1", f"{s['macro_f1']:.3f}")
    cols[2].metric("Czułość (wykrycie)", f"{s['sensitivity']:.1%}")
    cols[3].metric("Swoistość", f"{s['specificity']:.1%}")
    left, right = st.columns(2)
    left.plotly_chart(charts.confusion_chart(s["confusion"], ZONE_LABELS), key="deff_confusion")
    right.plotly_chart(charts.severity_chart(result["severity"]), key="deff_severity")
    metric = st.selectbox("Metryka w funkcji szumu", ["accuracy", "sensitivity", "specificity",
                                                      "correct_zone_all_weakened"],
                          format_func=charts.DETECTOR_LABELS.get, key="w_deff_metric")
    st.plotly_chart(charts.noise_chart({run.name: result["noise_sweep"]}, metric, charts.DETECTOR_LABELS),
                    key="deff_noise")
    st.caption("Słabe osłabienia (15–22%) i szum powyżej poziomów z treningu są najtrudniejsze.")


# ------------------------------------------------------------------------------------- comparison

def comparison_tab(kind, available, selected):
    labels = {r.key: r.label for r in available}
    active = runs.active_run(kind)
    defaults = list(dict.fromkeys([selected.key, active.key] + [r.key for r in available if r.origin == "library"]))[:4]
    state = f"w_compare_{kind}"
    if state in st.session_state:
        st.session_state[state] = [k for k in st.session_state[state] if k in labels]
    else:
        st.session_state[state] = defaults
    keys = st.multiselect("Porównywane modele (do 8)", list(labels), key=state, format_func=labels.get,
                          max_selections=8)
    chosen = [r for r in available if r.key in keys]
    if not chosen:
        st.info("Wybierz co najmniej jeden model.")
        return
    histories = {r.name: r.history for r in chosen}
    best = {r.name: r.best_epoch for r in chosen}
    metrics = [m for m in ("val_loss", "train_loss", "val_accuracy", "val_force_mae_N")
               if any(m in rec for h in histories.values() for rec in h)]
    left, right = st.columns(2)
    with left:
        metric = st.selectbox("Krzywa uczenia", metrics, format_func=metric_labels(kind).get, key="w_cmp_curve")
        st.plotly_chart(charts.metric_curves(histories, metric, best, metric_labels(kind)), key="cmp_curves")
    evaluate = st.toggle("Oblicz metryki skuteczności dla wybranych modeli (walidacja)", value=True, key="w_cmp_eval")
    rows, sweeps = [], {}
    for r in chosen:
        hp = r.hyperparameters
        row = {"Model": r.name, "Źródło": runs.ORIGIN_LABELS[r.origin],
               "Warstwy": "-".join(map(str, hp.get("hidden", []))), "Aktywacja": hp.get("activation"),
               "Dropout": hp.get("dropout"), "LR": hp.get("lr"), "Batch": hp.get("batch_size"),
               "Najlepsza epoka": r.best_epoch,
               "Min. strata wal.": min((h["val_loss"] for h in r.history if "val_loss" in h), default=None)}
        if evaluate:
            result = evaluation(r)
            if result is not None:
                s = result["summary"]
                if kind == "loads":
                    row.update({"Trafność K": s["accuracy"], "Macro F1": s["macro_f1"],
                                "MAE sumy sił [N]": s["sum_force_mae_N"], "MAE sił [N]": s["force_mae_correct_K_N"],
                                "MAE położeń [mm]": s["position_mae_correct_K_mm"],
                                "Błąd σ (mediana)": result["field"]["sigma_rel_error_median"]})
                else:
                    row.update({"Trafność": s["accuracy"], "Czułość": s["sensitivity"],
                                "Swoistość": s["specificity"]})
                sweeps[r.name] = result["noise_sweep"]
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    if sweeps:
        with right:
            options = ["accuracy", "sum_force_mae_N", "force_mae_N", "position_mae_mm"] if kind == "loads" \
                else ["accuracy", "sensitivity", "specificity"]
            metric = st.selectbox("Odporność na szum", options, format_func=metric_labels(kind).get,
                                  key="w_cmp_noise")
            st.plotly_chart(charts.noise_chart(sweeps, metric, metric_labels(kind)), key="cmp_noise")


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


# ------------------------------------------------------------------------------------ architecture

def architecture_tab(run):
    model, _ = load_run(run)
    arch = model.architecture
    if run.kind == "loads":
        names = ["wejście", *[f"ukryta {i}" for i in range(1, len(arch["hidden"]) + 1)]]
        widths = [54, *arch["hidden"]]
        outputs = [("klasyfikator K", 3), ("głowa K=1", 2), ("głowa K=2", 4), ("głowa K=3", 6)]
    else:
        names = ["wejście", *[f"ukryta {i}" for i in range(1, len(arch["hidden"]) + 1)]]
        widths = [72, *arch["hidden"]]
        outputs = [("klasy stanu belki", 5)]
    left, right = st.columns([3, 2])
    left.plotly_chart(charts.architecture_chart(widths, names, outputs), key="arch_chart")
    with right:
        st.metric("Liczba parametrów", f"{n_parameters(model):,}".replace(",", " "))
        rows = [(name, f"Linear {model_in}→{model_out} + {arch['activation']}"
                 + (f" + dropout {arch['dropout']:g}" if arch["dropout"] else ""), model_in*model_out + model_out)
                for name, model_in, model_out in zip(names[1:], widths[:-1], widths[1:])]
        st.dataframe(pd.DataFrame(rows, columns=["Warstwa", "Operacja", "Parametry"]), hide_index=True)
    if run.kind == "loads":
        st.markdown("""
**Jak działa identyfikator.** Wejście ma 54 cechy: 6 parametrów belki (L, b, h0, h1, h2, E) znormalizowanych
statystykami treningu, 12 ugięć i 12 odkształceń (podzielonych przez globalne RMS kanału) oraz 24 maski
dostępności — brakujący pomiar to zero i maska 0. Wspólny enkoder MLP zasila cztery głowy:

* **klasyfikator K** — softmax nad K = 1, 2, 3 (Cross-Entropy),
* **głowy regresji K = 1, 2, 3** — siły jako przeskalowany sigmoid w [10, 250] N, położenia z K+1 udziałów
  softmax, sumowanych kumulacyjnie, dzięki czemu są uporządkowane, leżą w [0,15; 0,95] L i zachowują odstęp 0,12 L.

Strata: `CE(K) + α·Huber(F/F_ref) + β·Huber(ξ)` — regresja liczona tylko w głowie prawdziwego K. W inferencji
wybierana jest głowa o największym prawdopodobieństwie, a pozostałe głowy są alternatywnymi hipotezami.
""")
    else:
        st.markdown("""
**Jak działa detektor.** Znana siła próbna działa na końcu belki. Wejście: 24 odczyty zdrowej belki tej samej
geometrii, 24 różnice pomiar − stan zdrowy (zero dla brakujących kanałów) i 24 maski — razem 72 cechy, skalowane
RMS kanałów. Wyjście: softmax nad pięcioma klasami (belka zdrowa albo osłabienie EI w jednej z czterech ćwiartek).
""")
