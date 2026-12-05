"""Static charts of the classical inverse benchmark (plan stage 5); every function returns a matplotlib
Figure that the CLI report saves as PNG and the web application can show with ``st.pyplot``."""
import numpy as np
from matplotlib.figure import Figure

from beam_project.visualization.model_charts import SERIES, TRUTH

METHOD_COLORS = {"Siatka (5A)": SERIES[0], "Dopasowanie ciągłe (5B)": SERIES[1],
                 "Oracle K (5B, podane K)": SERIES[2], "ANN": SERIES[6]}


def _lam_label(lam):
    return "NNLS" if lam == 0 else f"L1 {lam:g}"


def grid_tuning_figure(methods, heatmap, chosen):
    """Left: best validation macro F1 per weight solver. Right: macro F1 over threshold x merge distance
    for the chosen solver (``heatmap``: DataFrame with rel_threshold, merge_distance, macro_f1)."""
    fig = Figure(figsize=(11, 3.8), layout="constrained")
    left, right = fig.subplots(1, 2)
    labels = [_lam_label(v) for v in methods.lam]
    colors = [SERIES[1] if v == chosen["lam"] else SERIES[0] for v in methods.lam]
    left.bar(labels, methods.macro_f1, color=colors)
    left.set(ylabel="Macro F1 liczby sił (walidacja)", title="Solver wag: NNLS i kara L1 (λ)",
             ylim=(max(0, methods.macro_f1.min() - .05), min(1, methods.macro_f1.max() + .03)))
    left.tick_params(axis="x", rotation=30)
    table = heatmap.pivot(index="rel_threshold", columns="merge_distance", values="macro_f1")
    image = right.imshow(table.to_numpy(), cmap="Blues", aspect="auto", origin="lower")
    right.set_xticks(range(table.shape[1]), [f"{v:g}" for v in table.columns])
    right.set_yticks(range(table.shape[0]), [f"{v:g}" for v in table.index])
    for (i, j), value in np.ndenumerate(table.to_numpy()):
        right.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=8,
                   color="white" if value > np.nanmean(table.to_numpy()) else TRUTH)
    right.set(xlabel="Odległość łączenia grup [L]", ylabel="Próg masy grupy (względem najcięższej)",
              title=f"Grupowanie dla {_lam_label(chosen['lam'])}")
    fig.colorbar(image, ax=right, label="Macro F1")
    return fig


def resolution_figure(table):
    """Accuracy and time of the grid method against the number of grid points (``table`` per n_grid)."""
    fig = Figure(figsize=(11, 3.6), layout="constrained")
    left, right = fig.subplots(1, 2)
    left.plot(table.n_grid, table.macro_f1, "o-", color=SERIES[0], label="Macro F1 K")
    left.plot(table.n_grid, table.detection_f1, "s-", color=SERIES[2], label="F1 detekcji (5% L)")
    left.set(xscale="log", xlabel="Liczba punktów siatki", ylabel="Wartość", title="Dokładność a rozdzielczość")
    twin = left.twinx()
    twin.plot(table.n_grid, table.position_mae_mm, "^--", color=SERIES[1], label="MAE położenia (trafne K)")
    twin.set_ylabel("MAE położenia [mm]")
    handles = left.get_legend_handles_labels()[0] + twin.get_legend_handles_labels()[0]
    left.legend(handles, [h.get_label() for h in handles], frameon=False, fontsize=8)
    right.plot(table.n_grid, table.build_ms_median, "o-", color=SERIES[3], label="Macierz wpływu (cache)")
    right.plot(table.n_grid, table.solve_ms_median, "s-", color=SERIES[0], label="Rozwiązanie przy gotowej macierzy")
    right.set(xscale="log", yscale="log", xlabel="Liczba punktów siatki", ylabel="Mediana czasu [ms]",
              title="Czas na przypadek")
    right.legend(frameon=False, fontsize=8)
    return fig


def k_selection_figure(table, chosen):
    """Validation macro F1 against the penalty per load for both K selection rules and every noise level."""
    rules = list(dict.fromkeys(table.rule))
    fig = Figure(figsize=(11, 3.6), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, len(rules), sharey=True))
    names = {"known": "Znany poziom szumu", "estimated": "Szum estymowany z residuum K=3"}
    for ax, rule in zip(axes, rules):
        part = table[table.rule == rule]
        for i, (level, rows) in enumerate(part.groupby("noise_level")):
            ax.plot(rows.penalty + 0.5, rows.macro_f1, "o-", color=SERIES[i], label=f"szum {level:.0%}")
        mean = part.groupby("penalty").macro_f1.mean()
        ax.plot(mean.index + 0.5, mean.values, "-", color=TRUTH, lw=2.5, label="średnia")
        if rule == chosen["rule"]:
            ax.axvline(chosen["penalty"] + 0.5, color="#888888", ls=":")
        ax.set(xscale="log", xlabel="Kara za siłę c (oś: c + 0,5)", title=names.get(rule, rule))
    axes[0].set_ylabel("Macro F1 liczby sił (walidacja)")
    axes[0].legend(frameon=False, fontsize=8)
    return fig


def multistart_figure(table):
    """Validation macro F1 and how often the best fit was found, against the number of deterministic starts."""
    fig = Figure(figsize=(11, 3.6), layout="constrained")
    left, right = fig.subplots(1, 2)
    for i, (grid_start, rows) in enumerate(table.groupby("grid_start")):
        label = "+ start z 5A" if grid_start else "bez startu z 5A"
        left.plot(rows.n_starts, rows.macro_f1, "o-", color=SERIES[i], label=label)
        right.plot(rows.n_starts, 100 * rows.best_found, "o-", color=SERIES[i], label=label)
    left.set(xlabel="Liczba deterministycznych startów", ylabel="Macro F1 liczby sił", title="Wybór K")
    right.set(xlabel="Liczba deterministycznych startów", ylabel="% dopasowań",
              title="Najlepsze RSS dla prawdziwego K osiągnięte (tol. 1e-6)")
    left.legend(frameon=False, fontsize=8)
    return fig


def noise_sweep_figure(table):
    """Test metrics against the noise level for every method (``table``: method, noise_level, metrics)."""
    metrics = [("macro_f1", "Macro F1 liczby sił"), ("detection_f1", "F1 detekcji sił (5% L)"),
               ("sum_force_mae_N", "MAE ΣF [N]"), ("moment_mae_Nm", "MAE momentu w utwierdzeniu [N·m]")]
    fig = Figure(figsize=(13, 3.8), layout="constrained")
    axes = fig.subplots(1, len(metrics))
    for ax, (key, label) in zip(axes, metrics):
        for method, rows in table.groupby("method", sort=False):
            ax.plot(100 * rows.noise_level, rows[key], "o-", color=METHOD_COLORS.get(method, SERIES[4]), label=method)
        ax.set(xlabel="Poziom szumu [%]")
        ax.set_title(label, fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False, fontsize=8)
    return fig


def confusion_figure(matrices):
    """Confusion matrices of K (rows: true K, columns: predicted 0 = no solution, 1, 2, 3)."""
    fig = Figure(figsize=(3.4 * len(matrices), 3.2), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, len(matrices)))
    for ax, (name, matrix) in zip(axes, matrices.items()):
        matrix = np.asarray(matrix, dtype=float)
        share = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, f"{int(value)}", ha="center", va="center", fontsize=9,
                    color="white" if share[i, j] > .5 else TRUTH)
        columns = ["brak", "1", "2", "3"][4 - matrix.shape[1]:]
        ax.set_xticks(range(matrix.shape[1]), columns)
        ax.set_yticks(range(3), ["1", "2", "3"])
        ax.set(xlabel="Przewidziane K", ylabel="Prawdziwe K", title=name)
    return fig


def timing_figure(times):
    """Distribution of the time per case (``times``: label -> array of seconds), log scale."""
    fig = Figure(figsize=(9, 3.4), layout="constrained")
    ax = fig.subplots()
    labels = list(times)
    ax.boxplot([1e3 * np.asarray(times[k]) for k in labels], vert=False, showfliers=True)
    ax.set_yticks(range(1, len(labels) + 1), labels)
    ax.set(xscale="log", xlabel="Czas na przypadek [ms]", title="Czas klasycznych metod (1 proces, 1 wątek BLAS)")
    return fig
