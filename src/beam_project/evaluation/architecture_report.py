"""Report of the network-size study (DECISIONS.md D-032): validation scores of every architecture and seed.

Reads the runs written by ``beam_project.training.architecture_study`` and writes ``report.md``,
``architectures.png``, ``summary.json`` and ``run_metadata.json`` to ``--out``. Validation is used on purpose:
choosing an architecture is tuning, and the test split stays untouched for the final comparison.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from beam_project.config import load_config, save_run_metadata
from beam_project.evaluation.model_metrics import evaluate_load_model, json_default
from beam_project.training.architecture_study import BASELINE, STUDY_RUNS, VARIANTS, study_run
from beam_project.visualization.model_report import architectures_png

# column -> (label, decimals, factor, True when higher is better)
METRICS = {
    "accuracy": ("Trafność liczby sił [%]", 1, 100, True),
    "detection_f1": ("F1 wykrywania sił (±0,05 L)", 3, 1, True),
    "force_mae_N": ("MAE wartości sił, 3 wyjścia [N]", 1, 1, False),
    "sum_force_mae_N": ("MAE sumy sił [N]", 1, 1, False),
    "moment_mae_Nm": ("MAE momentu utwierdzenia [N·m]", 1, 1, False),
    "w_rel_error": ("Błąd ugięcia, mediana [%]", 1, 100, False),
    "sigma_rel_error": ("Błąd naprężenia, mediana [%]", 1, 100, False),
    "val_loss": ("Strata walidacyjna", 4, 1, False),
}
CHARTED = ("accuracy", "force_mae_N", "moment_mae_Nm", "sigma_rel_error")


def collect(cfg, source, folder=STUDY_RUNS, variants=VARIANTS):
    """One row per finished run, in the order of ``variants``."""
    rows = []
    for variant in variants:
        for path in sorted(Path(folder).glob(f"{variant.key}_s*")):
            run = study_run(variant, path.name.rsplit("_s", 1)[1], folder)
            if not run.checkpoint.is_file():
                continue
            if tuple(run.hyperparameters["hidden"]) != variant.hidden:
                raise ValueError(f"{path} was trained with other layers than the variant {variant.key}")
            s = run.summary
            result = evaluate_load_model(run.checkpoint, cfg, source)
            scores, field = result["summary"], result["field"]
            per_k = result["per_k"].set_index("K").accuracy
            rows.append(dict(
                variant=variant.key, title=variant.title, group=variant.group, hidden=list(variant.hidden),
                seed=s["hyperparameters"]["seed"], n_parameters=s["n_parameters"], best_epoch=s["best_epoch"],
                epochs_run=s["epochs_run"], stopped_by=s["stopped_by"], train_time_s=s["train_time_s"],
                train_loss=run.history[s["best_epoch"] - 1]["train_loss"], val_loss=s["best_val_loss"],
                accuracy=scores["accuracy"], detection_f1=result["detection"]["f1"],
                force_mae_N=scores["force_mae_all_N"], sum_force_mae_N=scores["sum_force_mae_N"],
                moment_mae_Nm=scores["moment_mae_Nm"], w_rel_error=field["w_rel_error_median"],
                sigma_rel_error=field["sigma_rel_error_median"], **{f"accuracy_K{k}": per_k[k] for k in (1, 2, 3)}))
    if not rows:
        raise FileNotFoundError(f"no finished runs in {folder}; run beam_project.training.architecture_study first")
    return pd.DataFrame(rows)


def _number(value, decimals):
    return f"{value:.{decimals}f}".replace(".", ",")


def _cell(values, column):
    _, decimals, factor, _ = METRICS[column]
    values = values * factor
    if len(values) == 1:
        return _number(values.iloc[0], decimals)
    return f"{_number(values.mean(), decimals)} ({_number(values.min(), decimals)}–{_number(values.max(), decimals)})"


def _table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(map(str, row)) + " |" for row in rows)]


def markdown(table):
    groups = list(table.groupby("variant", sort=False))
    seeds = sorted(int(s) for s in table.seed.unique())
    lines = ["# Porównanie architektur identyfikatora obciążeń", "",
             "Wygenerowano poleceniem `python -m beam_project.evaluation.architecture_report`; sieci trenuje "
             "`python -m beam_project.training.architecture_study` (D-032).", "",
             f"Sieci różnią się tylko warstwami ukrytymi. Seedy treningu: {', '.join(map(str, seeds))}. Wyniki dotyczą "
             "zbioru walidacyjnego (układ S8, szum 1%, próg aktywacji z konfiguracji). Komórki podają średnią z seedów, "
             "a w nawiasie najmniejszą i największą wartość. Różnica mniejsza od tych przedziałów nie świadczy o "
             "przewadze żadnej sieci.", "",
             "![Wyniki architektur](architectures.png)", "", "## Skuteczność", ""]
    lines += _table(["Sieć", "Parametry", *(label for label, *_ in METRICS.values())],
                    [[g.title.iloc[0], f"{g.n_parameters.iloc[0]:,}".replace(",", " "),
                      *(_cell(g[c], c) for c in METRICS)] for _, g in groups])
    lines += ["", "## Trafność według prawdziwej liczby sił (średnia z seedów)", ""]
    lines += _table(["Sieć", "K=1", "K=2", "K=3"],
                    [[g.title.iloc[0], *(f"{_number(100 * g[f'accuracy_K{k}'].mean(), 1)}%" for k in (1, 2, 3))]
                     for _, g in groups])
    lines += ["", "## Przebieg treningu", ""]
    lines += _table(["Sieć", "Seedy", "Najlepsza epoka", "Strata treningowa w najlepszej epoce", "Czas treningu [min]",
                     "Zatrzymane przez early stopping"],
                    [[g.title.iloc[0], len(g), f"{g.best_epoch.min()}–{g.best_epoch.max()}",
                      _number(g.train_loss.mean(), 4), _number(g.train_time_s.mean() / 60, 1),
                      f"{(g.stopped_by == 'early_stopping').sum()}/{len(g)}"] for _, g in groups])
    lines += ["", "Czas treningu zmierzono przy kilku treningach działających równolegle, więc służy tylko do "
              "porównania rzędu wielkości. Strata treningowa jest wyższa od walidacyjnej, bo trening losuje "
              "trudniejsze pomiary (szum do 10%, utrata kanałów, układy S3–S12)."]
    return "\n".join(lines) + "\n"


def write_report(cfg, source, out, folder=STUDY_RUNS, variants=VARIANTS):
    table = collect(cfg, source, folder, variants)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    panels = {c: (METRICS[c][0], METRICS[c][2], METRICS[c][3]) for c in CHARTED}
    (out / "architectures.png").write_bytes(architectures_png(table, panels, BASELINE))
    (out / "report.md").write_text(markdown(table), encoding="utf-8")
    mean = table.groupby("variant", sort=False)[list(METRICS)].mean()
    (out / "summary.json").write_text(json.dumps(dict(
        split="val", runs=table.to_dict("records"), mean=mean.reset_index().to_dict("records")),
        indent=2, default=json_default, ensure_ascii=False), encoding="utf-8")
    save_run_metadata(out, cfg, "beam_project.evaluation.architecture_report",
                      dict(source=str(source), n_runs=len(table), seeds=sorted(int(s) for s in table.seed.unique())))
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config")
    parser.add_argument("--source", type=Path, default=Path("data/target"))
    parser.add_argument("--runs", type=Path, default=STUDY_RUNS)
    parser.add_argument("--out", type=Path, default=Path("reports/architecture_study"))
    args = parser.parse_args()
    result = write_report(load_config(args.config), args.source, args.out, args.runs)
    print(result.groupby("title", sort=False)[list(METRICS)].mean().round(4).to_string())
