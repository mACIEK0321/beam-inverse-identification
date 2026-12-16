"""Plotly figures for the AI section: training curves, effectiveness, internals and the playground.

Colour roles follow one fixed categorical order (blue, orange, aqua, ...): train/val, K=1/2/3 and
compared runs always take the slots in the same order. Ground truth is a dark dashed line.
"""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
TRUTH = "#191919"
SEQUENTIAL = [[0, "#f4f8fd"], [0.15, "#cce3fd"], [0.35, "#84b9f3"], [0.6, "#338ced"], [0.8, "#1b64be"],
              [1, "#0e3d7e"]]
K_LABELS = ["K=1", "K=2", "K=3"]
PRED_K_LABELS = ["brak sił", *K_LABELS]  # no output may reach the activation threshold
INACTIVE = "#b9c2cc"
METRIC_LABELS = {
    "train_loss": "Strata treningowa", "val_loss": "Strata walidacyjna", "val_accuracy": "Trafność liczby sił (walidacja)",
    "val_force_mae_N": "MAE wartości sił, 3 wyjścia (walidacja) [N]",
    "val_position_mae_xi": "MAE położeń istniejących sił (walidacja) [ξ]",
    "lr": "Współczynnik uczenia", "accuracy": "Trafność liczby sił", "macro_f1": "Macro F1 (liczba sił)",
    "detection_f1": "F1 wykrywania sił (±0,05 L)", "force_mae_all_N": "MAE wartości sił, 3 wyjścia [N]",
    "force_mae_N": "MAE siły przy trafnej liczbie sił [N]",
    "position_mae_mm": "MAE położenia przy trafnej liczbie sił [mm]",
    "sum_force_mae_N": "MAE sumy sił [N]", "moment_mae_Nm": "MAE momentu utwierdzenia [N·m]",
    "sigma_rel_error": "Błąd naprężenia (mediana)",
}


def color(i):
    return SERIES[i % len(SERIES)]


def _layout(fig, height=320, x=None, y=None, legend=True):
    fig.update_layout(height=height, margin=dict(t=30, r=16, b=12, l=12), font=dict(family="Inter, sans-serif",
                      color=TEXT), plot_bgcolor="white", hovermode="x unified" if legend else "closest",
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0), showlegend=legend)
    fig.update_xaxes(title=x, gridcolor=GRID, linecolor=GRID, zeroline=False)
    fig.update_yaxes(title=y, gridcolor=GRID, linecolor=GRID, zeroline=False)
    return fig


def _integer_epochs(fig, last_epoch):
    """Epochs are integers; with few epochs Plotly would otherwise label 1.5, 2.5, ..."""
    if last_epoch and last_epoch <= 12:
        fig.update_xaxes(dtick=1, tick0=1)
    return fig


def loss_curves(history, best_epoch=None, log=False):
    """Train and validation loss of one run; the chosen (best) checkpoint is marked."""
    fig = go.Figure()
    epochs = [r["epoch"] for r in history]
    for i, key in enumerate(("train_loss", "val_loss")):
        if any(key in r for r in history):
            fig.add_scatter(x=epochs, y=[r.get(key) for r in history], name=METRIC_LABELS[key], mode="lines",
                            line=dict(color=color(i), width=2))
    if best_epoch:
        best = next((r for r in history if r["epoch"] == best_epoch), None)
        if best and "val_loss" in best:
            fig.add_scatter(x=[best_epoch], y=[best["val_loss"]], mode="markers", name="Zapisany checkpoint",
                            marker=dict(size=11, color=color(1), line=dict(color="white", width=2)))
            fig.add_vline(x=best_epoch, line=dict(color=MUTED, width=1))
    fig = _integer_epochs(_layout(fig, x="Epoka", y="Strata"), max(epochs, default=0))
    if log:
        fig.update_yaxes(type="log")
    return fig


def metric_curves(histories, metric, best_epochs=None):
    """One metric per epoch for one or several runs (comparison of hyperparameter settings)."""
    fig = go.Figure()
    for i, (name, history) in enumerate(histories.items()):
        points = [(r["epoch"], r[metric]) for r in history if r.get(metric) is not None]
        if not points:
            continue
        x, y = zip(*points)
        fig.add_scatter(x=x, y=y, name=name, mode="lines", line=dict(color=color(i), width=2))
        best = (best_epochs or {}).get(name)
        if best:
            hit = [v for e, v in points if e == best]
            if hit:
                fig.add_scatter(x=[best], y=hit, mode="markers", showlegend=False, hoverinfo="skip",
                                marker=dict(size=9, color=color(i), line=dict(color="white", width=2)))
    last = max((r["epoch"] for h in histories.values() for r in h), default=0)
    return _integer_epochs(_layout(fig, x="Epoka", y=METRIC_LABELS.get(metric, metric), legend=len(histories) > 1), last)


def confusion_chart(matrix, labels=K_LABELS, pred_labels=PRED_K_LABELS, normalize=True,
                    title_x="Liczba sił z progu aktywacji", title_y="Prawdziwa liczba sił"):
    """Row-normalised confusion matrix of the load count; every cell shows its share of the row and the count."""
    matrix = np.asarray(matrix, dtype=float)
    rows = matrix.sum(1, keepdims=True)
    share = np.divide(matrix, rows, out=np.zeros_like(matrix), where=rows > 0)
    z = share if normalize else matrix
    fig = go.Figure(go.Heatmap(z=z, x=pred_labels, y=labels, colorscale=SEQUENTIAL, zmin=0,
                               zmax=1 if normalize else None, customdata=matrix, xgap=2, ygap=2,
                               hovertemplate="prawda %{y}<br>predykcja %{x}<br>udział w wierszu %{z:.1%}"
                                             "<br>liczba %{customdata:.0f}<extra></extra>",
                               colorbar=dict(title="udział", tickformat=".0%") if normalize else None))
    top = z.max() or 1
    for i, true_label in enumerate(labels):
        for j, pred_label in enumerate(pred_labels):
            fig.add_annotation(x=pred_label, y=true_label, showarrow=False,
                               text=f"{share[i, j]:.0%}<br><span style='font-size:10px'>{int(matrix[i, j])}</span>",
                               font=dict(color="white" if z[i, j] > .55 * top else TEXT))
    fig = _layout(fig, height=330, x=title_x, y=title_y, legend=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    return fig


def parity_chart(frame, quantity="F", max_points=2500):
    """True vs predicted force or position for cases with the correct K, coloured by K."""
    unit = "N" if quantity == "F" else "mm"
    fig = go.Figure()
    same = frame[frame.true_K == frame.pred_K]
    if len(same) > max_points:
        same = same.sample(max_points, random_state=0)
    lo, hi = np.inf, -np.inf
    for k in (1, 2, 3):
        group = same[same.true_K == k]
        t = np.concatenate([group[f"true_{'F' if quantity == 'F' else 'xi'}{n+1}"] for n in range(k)]) if len(group) else []
        p = np.concatenate([group[f"pred_{'F' if quantity == 'F' else 'xi'}{n+1}"] for n in range(k)]) if len(group) else []
        if quantity != "F" and len(group):
            L = np.tile(group.L.to_numpy(), k) * 1000
            t, p = t * L, p * L
        if len(t):
            lo, hi = min(lo, np.min(t), np.min(p)), max(hi, np.max(t), np.max(p))
            fig.add_scattergl(x=t, y=p, mode="markers", name=K_LABELS[k-1],
                              marker=dict(size=5, color=color(k-1), opacity=.55),
                              hovertemplate=f"prawda %{{x:.1f}} {unit}<br>predykcja %{{y:.1f}} {unit}<extra>{K_LABELS[k-1]}</extra>")
    if np.isfinite(lo):
        fig.add_scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Idealna zgodność",
                        line=dict(color=TRUTH, width=1, dash="dash"), hoverinfo="skip")
    label = "siła" if quantity == "F" else "położenie"
    fig = _layout(fig, height=360, x=f"Prawdziwa {label} [{unit}]", y=f"Przewidziana {label} [{unit}]")
    fig.update_layout(hovermode="closest")
    return fig


def histogram(values, label, bins=40):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    fig = go.Figure(go.Histogram(x=values, nbinsx=bins, marker=dict(color=color(0), line=dict(color="white", width=1)),
                                 hovertemplate=f"{label}: %{{x}}<br>przypadków: %{{y}}<extra></extra>"))
    if len(values):
        fig.add_vline(x=float(np.median(values)), line=dict(color=TRUTH, width=1, dash="dash"),
                      annotation_text=f"mediana {np.median(values):.3g}", annotation_position="top right")
    return _layout(fig, height=300, x=label, y="Liczba przypadków", legend=False)


def noise_chart(sweeps, metric):
    """Metric vs measurement noise level for one or several models."""
    fig = go.Figure()
    for i, (name, table) in enumerate(sweeps.items()):
        fig.add_scatter(x=100 * table.noise_level, y=table[metric], name=name, mode="lines+markers",
                        line=dict(color=color(i), width=2), marker=dict(size=8))
    fig = _layout(fig, height=320, x="Poziom szumu pomiaru [% RMS kanału]", y=METRIC_LABELS.get(metric, metric),
                  legend=len(sweeps) > 1)
    if metric in ("accuracy", "macro_f1", "detection_f1"):
        fig.update_yaxes(tickformat=".0%")
    return fig


def size_chart(table, metric):
    """Metric vs number of network parameters; ``table`` has the columns model, layers, parameters and metrics.
    Models keep the colours they have in the other comparison charts (row order)."""
    percent = metric in ("accuracy", "macro_f1", "detection_f1", "sigma_rel_error")
    fig = go.Figure()
    for i, row in enumerate(table.to_dict("records")):
        fig.add_scatter(x=[row["parameters"]], y=[row[metric]], name=row["model"], mode="markers",
                        marker=dict(color=color(i), size=13, line=dict(color="white", width=2)),
                        customdata=[[row["layers"]]],
                        hovertemplate="warstwy %{customdata[0]}<br>%{x:,.0f} parametrów<br>"
                                      + ("%{y:.1%}" if percent else "%{y:.4g}"))
    fig = _layout(fig, height=360, x="Liczba parametrów sieci (skala logarytmiczna)",
                  y=METRIC_LABELS.get(metric, metric))
    # vertical legend: with eight models a legend above the plot wraps and covers the highest points
    fig.update_layout(hovermode="closest", legend=dict(orientation="v", x=1.02, y=1, yanchor="top"))
    fig.update_xaxes(type="log", dtick=1, minor=dict(showgrid=False))
    if percent:
        fig.update_yaxes(tickformat=".0%")
    return fig


def threshold_chart(table, threshold):
    """Accuracy of the load count and the shares of missing / extra loads against the activation threshold."""
    fig = go.Figure()
    series = (("accuracy", "Trafna liczba sił"), ("missing_share", "Za mało sił"), ("extra_share", "Za dużo sił"))
    for i, (key, name) in enumerate(series):
        fig.add_scatter(x=table.threshold_N, y=table[key], mode="lines+markers", name=name,
                        line=dict(color=color(i), width=2), marker=dict(size=7), hovertemplate="%{y:.1%}")
    fig.add_vline(x=threshold, line=dict(color=TRUTH, width=1, dash="dash"),
                  annotation_text=f"próg {threshold:g} N", annotation_position="top right")
    fig = _layout(fig, height=330, x="Próg aktywacji siły [N]", y="Udział przypadków")
    fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    return fig


def per_k_chart(table, metric):
    fig = go.Figure(go.Bar(x=[K_LABELS[k-1] for k in table.K], y=table[metric], marker=dict(color=color(0)),
                           text=[f"{v:.0%}" if metric == "accuracy" else f"{v:.1f}" for v in table[metric]],
                           textposition="outside", hovertemplate="%{x}: %{y:.3g}<extra></extra>"))
    fig = _layout(fig, height=300, x="Prawdziwa liczba sił", y=METRIC_LABELS.get(metric, metric), legend=False)
    if metric == "accuracy":
        fig.update_yaxes(tickformat=".0%", range=[0, 1.1])
    return fig


def field_error_profile(profile, field="w", relative=True):
    """Mean reconstruction error along the beam; sensor positions of the base layout are marked."""
    key = f"{field}_{'rel_mae' if relative else ('mae_mm' if field == 'w' else 'mae_MPa')}"
    y = profile[key] * (100 if relative else 1)
    label = ("Średni błąd względny [% maksimum pola]" if relative else
             ("Średni błąd ugięcia [mm]" if field == "w" else "Średni błąd naprężenia [MPa]"))
    fig = go.Figure()
    fig.add_scatter(x=100 * profile.xi, y=y, mode="lines", name="Błąd rekonstrukcji",
                    line=dict(color=color(0), width=2), hovertemplate="ξ=%{x:.0f}% L<br>%{y:.3g}<extra></extra>")
    sensors = profile[profile.sensor]
    fig.add_scatter(x=100 * sensors.xi, y=sensors[key] * (100 if relative else 1), mode="markers",
                    name="Pozycje czujników S8", marker=dict(size=9, color=color(1), symbol="triangle-up",
                                                              line=dict(color="white", width=1)))
    return _layout(fig, height=300, x="Położenie na belce [% L]", y=label)


def force_outputs_chart(raw_F, threshold, true_F=None):
    """The three outputs of the force head; outputs below the threshold are greyed out (non-existing loads)."""
    raw_F = np.asarray(raw_F, dtype=float)
    names = [f"F{i+1}" for i in range(len(raw_F))]
    fig = go.Figure(go.Bar(x=names, y=raw_F, marker=dict(color=[color(0) if f >= threshold else INACTIVE for f in raw_F]),
                           name="Wyjście sieci", text=[f"{f:.1f} N" for f in raw_F], textposition="outside",
                           hovertemplate="%{x}: %{y:.1f} N<extra></extra>"))
    top = raw_F.max()
    if true_F is not None:
        target = np.zeros(len(raw_F))
        target[:len(true_F)] = true_F
        top = max(top, target.max())
        fig.add_scatter(x=names, y=target, mode="markers", name="Prawda",
                        marker=dict(symbol="line-ew", size=46, line=dict(color=TRUTH, width=2)),
                        hovertemplate="prawda %{x}: %{y:.1f} N<extra></extra>")
    # the threshold is named in the legend: a label on the line would cover the values of small outputs
    fig.add_hline(y=threshold, line=dict(color=color(1), width=1.5, dash="dash"))
    fig.add_scatter(x=[None], y=[None], mode="lines", name=f"Próg {threshold:g} N",
                    line=dict(color=color(1), width=1.5, dash="dash"))
    fig = _layout(fig, height=280, y="Siła [N]")
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(range=[0, 1.2 * max(top, threshold)])
    return fig


def activation_chart(layers):
    """Signal flowing through the network for one case: inputs, hidden activations and both output heads."""
    fig = make_subplots(rows=len(layers), cols=1, subplot_titles=[name for name, _ in layers], vertical_spacing=.09)
    for i, (name, values) in enumerate(layers, 1):
        values = np.asarray(values, dtype=float)
        scale = float(np.max(abs(values))) or 1.0
        fig.add_heatmap(z=values[None] / scale, x=np.arange(1, len(values)+1), row=i, col=1, showscale=False,
                        colorscale=[[0, "#ec4647"], [.5, "#efefef"], [1, "#257de0"]], zmin=-1, zmax=1,
                        customdata=values[None], hovertemplate="neuron %{x}<br>wartość %{customdata:.3g}<extra></extra>")
        fig.update_yaxes(visible=False, row=i, col=1)
        fig.update_xaxes(showgrid=False, dtick=1 if len(values) <= 3 else None, row=i, col=1)
    fig.update_layout(height=110 * len(layers) + 40, margin=dict(t=30, r=10, b=10, l=10),
                      font=dict(family="Inter, sans-serif", color=TEXT))
    fig.update_annotations(font=dict(size=12, color=MUTED), x=0, xanchor="left")
    return fig


def architecture_chart(widths, names, outputs=(), max_nodes=10):
    """Schematic of the MLP: one column per layer (at most ``max_nodes`` drawn, true widths in labels) and the
    output heads, given as ``(name, neuron labels)``, stacked in the last column."""
    fig = go.Figure()
    columns = []
    for c, (name, width) in enumerate(zip(names, widths)):
        shown = min(width, max_nodes)
        y = np.linspace(-1, 1, shown) if shown > 1 else np.array([0.0])
        columns.append(y)
        fig.add_annotation(x=c, y=1.28, text=f"<b>{width}</b><br>{name}", showarrow=False,
                           font=dict(size=11, color=TEXT))

    def connect(c, left, right, line):  # one trace per layer pair; NaN separates the segments
        a, b = np.repeat(left, len(right)), np.tile(right, len(left))
        fig.add_scatter(x=np.tile([c, c + 1, np.nan], len(a)), y=np.column_stack([a, b, np.full(len(a), np.nan)]).ravel(),
                        mode="lines", hoverinfo="skip", showlegend=False, line=line)

    for c in range(len(columns) - 1):
        connect(c, columns[c], columns[c + 1], dict(color="#c9d6e6", width=.6))
    x_out = len(columns)
    band = 2.0 / max(len(outputs), 1)
    for i, (name, neurons) in enumerate(outputs):
        centre = 1 - band * (i + .5)
        y = centre + np.linspace(.3, -.3, len(neurons)) * band
        connect(x_out - 1, columns[-1], y, dict(color="#f3c7ae", width=.6))
        fig.add_scatter(x=np.full(len(neurons), x_out), y=y, mode="markers+text", text=neurons,
                        textposition="middle right", textfont=dict(size=12, color=TEXT), hoverinfo="text",
                        hovertext=[f"{name}: {n}" for n in neurons], showlegend=False,
                        marker=dict(size=13, color=color(1), line=dict(color="white", width=2)))
        fig.add_annotation(x=x_out + .35, y=centre, xanchor="left", align="left", showarrow=False,
                           text=f"<b>{len(neurons)}</b><br>{name}", font=dict(size=11, color=TEXT))
    for c, ((name, width), y) in enumerate(zip(zip(names, widths), columns)):
        fig.add_scatter(x=np.full(len(y), c), y=y, mode="markers", hoverinfo="text", hovertext=f"{name}: {width}",
                        marker=dict(size=12, color=color(0), line=dict(color="white", width=2)), showlegend=False)
    fig.update_layout(height=400, margin=dict(t=20, r=10, b=10, l=10), plot_bgcolor="white",
                      xaxis=dict(visible=False, range=[-.5, x_out + 1.6]), yaxis=dict(visible=False, range=[-1.15, 1.6]))
    return fig


def sweep_charts(table, parameter, unit, threshold):
    """Predicted vs true value of the swept load and the three raw force outputs along the sweep."""
    scale = 1000 if parameter == "x" else 1
    true = table.true_x * scale if parameter == "x" else table.true_F
    pred = table.pred_x * scale if parameter == "x" else table.pred_F
    label = "Położenie przesuwanej siły" if parameter == "x" else "Wartość zmienianej siły"
    first = go.Figure()
    first.add_scatter(x=table.value * scale, y=true, mode="lines", name="Prawda",
                      line=dict(color=TRUTH, width=1.5, dash="dash"))
    first.add_scatter(x=table.value * scale, y=pred, mode="lines+markers", name="Predykcja ANN (dopasowana siła)",
                      line=dict(color=color(0), width=2), marker=dict(size=7))
    first = _layout(first, x=f"{label} [{unit}]", y=f"{'Położenie' if parameter == 'x' else 'Siła'} [{unit}]")
    second = go.Figure()
    for i in range(3):
        second.add_scatter(x=table.value * scale, y=table[f"raw_F{i+1}"], mode="lines", name=f"Wyjście F{i+1}",
                           line=dict(color=color(i), width=2), hovertemplate="%{y:.1f} N")
    wrong = table[table.pred_K != table.true_K]
    second.add_scatter(x=wrong.value * scale, y=np.zeros(len(wrong)), mode="markers", name="Błędna liczba sił",
                       marker=dict(size=9, color=color(7), symbol="x"), customdata=wrong.pred_K,
                       hovertemplate="model wskazał %{customdata}")
    second.add_hline(y=threshold, line=dict(color=TRUTH, width=1, dash="dash"), annotation_text=f"próg {threshold:g} N",
                     annotation_position="top right")
    second = _layout(second, x=f"{label} [{unit}]", y="Wyjścia głowy wartości sił [N]")
    return first, second
