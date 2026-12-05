"""Static PNG charts and a markdown model card stored with every model saved in the library."""
import io

import numpy as np
from matplotlib.figure import Figure

from beam_project.visualization.model_charts import METRIC_LABELS, SERIES

HYPER_LABELS = {
    "hidden": "Warstwy ukryte", "activation": "Aktywacja", "dropout": "Dropout", "lr": "Learning rate",
    "weight_decay": "Weight decay", "batch_size": "Batch size", "max_epochs": "Maks. epok",
    "patience": "Early stopping (epoki)", "scheduler": "Harmonogram LR", "loss_alpha": "Waga straty sił α",
    "loss_beta": "Waga straty położeń β", "F_ref": "F_ref [N]", "seed": "Seed", "train_fraction": "Część treningu",
    "noise_levels": "Szum w augmentacji", "max_failures": "Maks. utraconych kanałów",
    "layouts": "Układy czujników w augmentacji", "stiffness_loss": "Spadek sztywności (zakres)",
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
        right.set(xlabel="Epoka", ylabel="Trafność (walidacja)", title="Trafność klasyfikacji")
    else:
        right.axis("off")
    for ax in (left, right):
        ax.grid(color="#e6e6e6", lw=.8)
        ax.spines[["top", "right"]].set_visible(False)
    return _png(fig)


def confusion_png(matrix, labels, title):
    matrix = np.asarray(matrix, dtype=float)
    share = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
    fig = Figure(figsize=(4.6, 3.9), layout="constrained")
    ax = fig.subplots()
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{share[i, j]:.0%}\n{int(matrix[i, j])}", ha="center", va="center", fontsize=9,
                    color="white" if share[i, j] > .55 else "#191919")
    ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels, yticklabels=labels,
           xlabel="Predykcja", ylabel="Prawda", title=title)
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
