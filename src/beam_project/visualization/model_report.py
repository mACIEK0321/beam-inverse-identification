"""Static PNG charts and a markdown model card stored with every model saved in the library."""
import io

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from beam_project.training.runs import KINDS
from beam_project.visualization.model_charts import K_LABELS, METRIC_LABELS, PRED_K_LABELS, SERIES

HYPER_LABELS = {
    "hidden": "Warstwy ukryte", "activation": "Aktywacja", "dropout": "Dropout", "lr": "Learning rate",
    "weight_decay": "Weight decay", "batch_size": "Batch size", "max_epochs": "Maks. epok",
    "patience": "Early stopping (epoki)", "scheduler": "Harmonogram LR", "loss_alpha": "Waga straty sił α",
    "loss_beta": "Waga straty położeń β", "F_ref": "F_ref [N]",
    "smooth_l1_delta": "Punkt przejścia Smooth L1 δ", "activation_threshold": "Próg aktywacji siły [N]",
    "seed": "Seed", "train_fraction": "Część treningu",
    "noise_levels": "Szum w augmentacji", "max_failures": "Maks. utraconych kanałów",
    "layouts": "Układy czujników w augmentacji",
}


def _png(fig):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=130)
    return buffer.getvalue()


def training_png(history, best_epoch=None):
    fig = Figure(figsize=(10, 3.6), layout="constrained")
    left, right = fig.subplots(1, 2)
    epochs = [r["epoch"] for r in history]
    for i, key in enumerate(("train_loss", "val_loss")):
        if any(key in r for r in history):
            left.plot(epochs, [r.get(key, np.nan) for r in history], color=SERIES[i], lw=2, label=METRIC_LABELS[key])
    if best_epoch:
        left.axvline(best_epoch, color="#666666", lw=1)
    left.set(xlabel="Epoka", ylabel="Strata", title="Krzywe uczenia")
    left.legend(frameon=False)
    if any("val_accuracy" in r for r in history):
        right.plot(epochs, [r.get("val_accuracy", np.nan) for r in history], color=SERIES[0], lw=2)
        right.set(xlabel="Epoka", ylabel="Trafność (walidacja)", title="Trafność liczby sił (próg aktywacji)")
    else:
        right.axis("off")
    for ax in (left, right):
        ax.grid(color="#e6e6e6", lw=.8)
        ax.spines[["top", "right"]].set_visible(False)
    return _png(fig)


def confusion_png(matrix, title):
    """``matrix``: true counts 1..3 in rows, counts from the activation threshold 0..3 in columns."""
    matrix = np.asarray(matrix, dtype=float)
    share = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
    fig = Figure(figsize=(5.4, 3.9), layout="constrained")
    ax = fig.subplots()
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(K_LABELS)):
        for j in range(len(PRED_K_LABELS)):
            ax.text(j, i, f"{share[i, j]:.0%}\n{int(matrix[i, j])}", ha="center", va="center", fontsize=9,
                    color="white" if share[i, j] > .55 else "#191919")
    ax.set(xticks=range(len(PRED_K_LABELS)), yticks=range(len(K_LABELS)), xticklabels=PRED_K_LABELS,
           yticklabels=K_LABELS,
           xlabel="Predykcja", ylabel="Prawda", title=title)
    return _png(fig)


def architectures_png(table, panels, baseline):
    """Dot plot of the architecture study: one row per network, one panel per metric.

    ``table`` has one row per run (``variant, title, group, n_parameters`` and the metric columns); ``panels``
    maps a column to ``(label, factor, higher_is_better)``. Small dots are seeds, large dots their mean and the
    vertical line is the mean of the ``baseline`` network.
    """
    names = list(dict.fromkeys(table.variant))
    fig = Figure(figsize=(13, 1.4 + .42 * len(names)), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, len(panels), sharey=True))
    colors = {"size": SERIES[0], "shape": SERIES[1]}
    for ax, (column, (label, factor, higher)) in zip(axes, panels.items()):
        for y, name in enumerate(names):
            rows = table[table.variant == name]
            values, color = rows[column].to_numpy() * factor, colors[rows.group.iloc[0]]
            ax.plot(values, np.full(len(values), y), "o", ms=5, color=color, alpha=.4, mec="none")
            ax.plot(values.mean(), y, "o", ms=10, color=color, mec="white", mew=1.5)
            if name == baseline:
                ax.axvline(values.mean(), color="#666666", lw=1, ls="--", zorder=0)
        ax.set_title(f"{label}\n({'więcej' if higher else 'mniej'} = lepiej)", fontsize=10)
        ax.margins(x=.12)
        ax.grid(axis="x", color="#e6e6e6", lw=.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    first = table.drop_duplicates("variant").set_index("variant")
    axes[0].set_yticks(range(len(names)), [f"{first.title[n]}\n{first.n_parameters[n]:,} parametrów".replace(",", " ")
                                           for n in names], fontsize=9)
    axes[0].invert_yaxis()
    handles = [Line2D([], [], marker="o", ls="", ms=9, color=colors["size"], label="różna wielkość sieci"),
               Line2D([], [], marker="o", ls="", ms=9, color=colors["shape"],
                      label="tyle parametrów co sieć bazowa, inny kształt"),
               Line2D([], [], marker="o", ls="", ms=5, color="#999999", label="pojedynczy seed"),
               Line2D([], [], color="#666666", lw=1, ls="--", label="średnia sieci bazowej")]
    fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False, fontsize=9)
    return _png(fig)


def model_card(title, note, kind_label, hyperparameters, metrics):
    lines = [f"# {title}", "", f"Typ modelu: {kind_label}", ""]
    if note:
        lines += [note, ""]
    lines += ["## Hiperparametry", "", "| Parametr | Wartość |", "|---|---|"]
    lines += [f"| {HYPER_LABELS.get(k, k)} | {v} |" for k, v in hyperparameters.items()]
    lines += ["", "## Wyniki (zbiór walidacyjny)", "", "| Miara | Wartość |", "|---|---|"]
    lines += [f"| {k} | {v:.4g} |" if isinstance(v, float) else f"| {k} | {v} |" for k, v in metrics.items()]
    lines += ["", "Wykresy: `training_curves.png`, `confusion.png`. Pełne wyniki: `evaluation/`."]
    return "\n".join(lines) + "\n"


def library_files(run, title, note, result=None):
    """Charts and the model card stored with a library model. ``result`` is the validation bundle of
    ``evaluate_load_model``, or None when the dataset is not available."""
    files = {"training_curves.png": training_png(run.history, run.best_epoch)}
    metrics = {}
    if result is not None:
        summary = result["summary"]
        files["confusion.png"] = confusion_png(summary["confusion"], "Liczba sił (walidacja)")
        metrics = {k: v for k, v in summary.items() if isinstance(v, (int, float))}
        metrics["activation_threshold_N"] = result["activation_threshold_N"]
        metrics.update({f"wykrywanie_{k}": v for k, v in result["detection"].items()})
        metrics.update({f"pole_{k}": v for k, v in result["field"].items()})
    files["README.md"] = model_card(title, note, KINDS[run.kind].label, run.hyperparameters, metrics)
    return files
