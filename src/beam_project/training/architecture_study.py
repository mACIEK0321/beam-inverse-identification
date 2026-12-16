"""Train smaller, larger, shallower and deeper load identifiers for comparison (DECISIONS.md D-032).

Only the hidden layers differ; data, loss, optimiser and early stopping stay at the configured defaults.
Every architecture is trained with each seed. All runs are kept in ``--runs`` (not listed by the app); the
run with the first seed is saved in the model library, so the app can compare the networks. The first seed is
used for every network instead of the best one, which would favour lucky runs.

Finished runs are skipped, so an interrupted study can be started again. The report is written separately by
``beam_project.evaluation.architecture_report``.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from beam_project.config import load_config
from beam_project.training import runs
from beam_project.training.hyperparams import load_hyperparameters

KIND = "loads"
STUDY_RUNS = runs.ARTIFACTS / "runs" / "architecture_study"
# High enough for early stopping to end every training: a cap that cuts some networks short would be unfair.
MAX_EPOCHS = 400


@dataclass(frozen=True)
class Variant:
    key: str
    title: str
    hidden: tuple
    group: str  # "size": same three-layer idea, growing; "shape": as many parameters as the baseline
    note: str


BASELINE = "baseline"
VARIANTS = (
    Variant("mini", "Mini 32-32", (32, 32), "size", "Najmniejsza sieć, ok. 24 razy mniej parametrów niż bazowa."),
    Variant("small", "Mała 64-64", (64, 64), "size", "Dwie wąskie warstwy, ok. 9 razy mniej parametrów niż bazowa."),
    Variant("medium", "Średnia 64-128-64", (64, 128, 64), "size", "Kształt sieci bazowej o połowę węższy."),
    Variant(BASELINE, "Bazowa 128-256-128", (128, 256, 128), "size", "Architektura modelu bazowego."),
    Variant("large", "Duża 256-512-256", (256, 512, 256), "size", "Kształt sieci bazowej dwa razy szerszy."),
    Variant("xlarge", "Bardzo duża 512-1024-512", (512, 1024, 512), "size",
            "Kształt sieci bazowej cztery razy szerszy, ok. 1,1 mln parametrów."),
    Variant("shallow", "Płytka 1×1200", (1200,), "shape",
            "Jedna szeroka warstwa; tyle samo parametrów co sieć bazowa."),
    Variant("deep", "Głęboka 6×115", (115,)*6, "shape",
            "Sześć wąskich warstw; tyle samo parametrów co sieć bazowa."),
)


def overrides(variant, seed, max_epochs=MAX_EPOCHS):
    return dict(hidden=list(variant.hidden), seed=int(seed), max_epochs=int(max_epochs))


def study_run(variant, seed, folder=STUDY_RUNS):
    return runs.Run(KIND, Path(folder) / f"{variant.key}_s{seed}", "run")


def train_one(cfg, source, variant, seed, folder, max_epochs):
    """Train (unless already done) and evaluate one network on the validation split."""
    from beam_project.evaluation.model_metrics import evaluate_load_model
    from beam_project.training.train_loads import fit

    run = study_run(variant, seed, folder)
    if not run.checkpoint.is_file():
        fit(cfg, source, run.path, overrides(variant, seed, max_epochs), progress=lambda record: None)
    evaluation = evaluate_load_model(run.checkpoint, cfg, source)
    return run.path.name, run.summary, evaluation["summary"]["accuracy"]


def save_variant(cfg, source, variant, seed, folder=STUDY_RUNS, root=None):
    """Copy the run to the model library; returns None when a model with this title is already there."""
    from beam_project.evaluation.model_metrics import evaluate_load_model
    from beam_project.visualization.model_report import library_files

    if (runs.library_dir(KIND, root) / runs.slug(variant.title)).exists():
        return None
    run = study_run(variant, seed, folder)
    note = f"{variant.note} Porównanie architektur (D-032), seed {seed}."
    return runs.save_to_library(run, variant.title, note,
                                library_files(run, variant.title, note, evaluate_load_model(run.checkpoint, cfg, source)),
                                root)


def run_study(cfg, source, seeds, folder=STUDY_RUNS, workers=3, max_epochs=MAX_EPOCHS, variants=VARIANTS, root=None):
    for variant in variants:  # fail before hours of training, not after
        load_hyperparameters(cfg, overrides(variant, seeds[0], max_epochs))
    with ProcessPoolExecutor(workers) as pool:
        jobs = [pool.submit(train_one, cfg, source, variant, seed, folder, max_epochs)
                for seed in seeds for variant in variants]
        for job in as_completed(jobs):
            name, summary, accuracy = job.result()
            print(f"{name}: {summary['n_parameters']} parameters, best epoch {summary['best_epoch']}, "
                  f"val_loss {summary['best_val_loss']:.4f}, accuracy {accuracy:.3f}, {summary['stopped_by']}",
                  flush=True)
    for variant in variants:
        if variant.key != BASELINE:  # the app already lists the baseline checkpoint
            save_variant(cfg, source, variant, seeds[0], folder, root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config")
    parser.add_argument("--source", type=Path, default=Path("data/target"))
    parser.add_argument("--runs", type=Path, default=STUDY_RUNS)
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="default: the configured training seed and the next two")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    args = parser.parse_args()
    config = load_config(args.config)
    first = int(config["seeds"]["training"])
    run_study(config, args.source, args.seeds or [first, first + 1, first + 2], args.runs, args.workers,
              args.max_epochs)
