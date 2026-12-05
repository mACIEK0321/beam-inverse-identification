"""Train and evaluate the separate detector on geometry-disjoint static probe tests."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import confusion_matrix, f1_score
from torch.nn.functional import cross_entropy

from beam_project.config import load_config, save_run_metadata
from beam_project.data.storage import output_directory
from beam_project.models.layers import n_parameters
from beam_project.models.stiffness_detector import Detector, diagnostic_features
from beam_project.physics.sensors import layout_from_config
from beam_project.physics.stiffness import probe_signatures
from beam_project.schemas import BeamGeometry, Material
from beam_project.training.hyperparams import (architecture, detector_hyperparameters, make_scheduler,
                                               step_scheduler)


def make_batch(bank, scale, cfg, settings, rng, training, level=0.01, with_severity=False):
    """Labelled probe tests; evaluation batches use the full S12 layout and a fixed noise ``level``."""
    healthy, signatures = bank
    # Every geometry has four healthy tests and one test per weakened zone.
    ids = np.repeat(np.arange(len(healthy)), 8)
    labels = np.tile([0, 0, 0, 0, 1, 2, 3, 4], len(healthy))
    severity = rng.uniform(*settings["stiffness_loss"], len(ids)) * (labels > 0)
    change = signatures[ids, np.maximum(labels-1, 0)] * (severity/(1-severity))[:, None]
    levels = rng.choice(settings["noise_levels"], size=(len(ids), 1)) if training else level
    values = healthy[ids] + change + rng.normal(size=change.shape) * levels * scale
    layouts = [layout_from_config(cfg, name, "both") for name in ("S5", "S8", "S12")]
    masks = np.array([np.r_[lay.has_w, lay.has_eps] for lay in layouts])
    if training:
        mask = masks[rng.integers(len(masks), size=len(ids))]
        order = np.argsort(np.where(mask, rng.random(mask.shape), 2), axis=1)
        n_drop = rng.integers(3, size=len(ids))
        for j in range(2):
            rows = np.flatnonzero(n_drop > j)
            mask[rows, order[rows, j]] = False
    else:
        mask = np.broadcast_to(masks[-1], values.shape)
    features = diagnostic_features(values, healthy[ids], mask, scale), torch.tensor(labels)
    return (*features, severity) if with_severity else features


def probe_banks(cfg, settings, source):
    """Healthy readings and zone signatures for every geometry, grouped by the dataset split."""
    cases = pd.read_parquet(Path(source) / "prepared/cases.parquet")
    if cases.groupby("geometry_id").split.nunique().max() != 1:
        raise ValueError("geometry leakage across splits")
    groups = cases.drop_duplicates("geometry_id")
    banks = {}
    for split in ("train", "val", "test"):
        pairs = []
        for r in groups[groups.split == split].itertuples():
            g = BeamGeometry(r.L, r.b, r.h0, r.h1, r.h2)
            pairs.append(probe_signatures(g, Material(r.material, r.E, r.fy), cfg["sensors"]["candidate_xi"], settings))
        banks[split] = tuple(np.stack(a) for a in zip(*pairs))
    return banks


def classification_metrics(truth, pred):
    damaged = truth > 0
    return dict(n_test=len(truth), accuracy=float(np.mean(pred == truth)),
                macro_f1=float(f1_score(truth, pred, average="macro")),
                sensitivity=float(np.mean(pred[damaged] > 0)), specificity=float(np.mean(pred[~damaged] == 0)),
                correct_zone_all_weakened=float(np.mean(pred[damaged] == truth[damaged])),
                confusion=confusion_matrix(truth, pred, labels=range(5)).tolist())


def fit(cfg, settings, source, out, hyper=None, progress=None, should_stop=None):
    """Train the detector; ``progress``/``should_stop`` work as in ``train_loads.fit``."""
    hp = detector_hyperparameters(settings, hyper)
    settings = dict(settings, seed=hp["seed"], max_epochs=hp["max_epochs"], patience=hp["patience"],
                    stiffness_loss=hp["stiffness_loss"], noise_levels=hp["noise_levels"])
    torch.set_num_threads(2)
    torch.manual_seed(settings["seed"])
    sensor_xi = cfg["sensors"]["candidate_xi"]
    banks = probe_banks(cfg, settings, source)
    w, eps = np.split(banks["train"][0], 2, axis=1)
    scale = np.repeat([np.sqrt(np.mean(w*w)), np.sqrt(np.mean(eps*eps))], len(sensor_xi))
    seed = settings["seed"]
    xval, yval = make_batch(banks["val"], scale, cfg, settings, np.random.default_rng([seed, 1]), False)
    model = Detector(architecture(hp))
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    scheduler = make_scheduler(opt, hp)
    history = []
    best, best_epoch, stopped = float("inf"), 0, "max_epochs"
    started = time.perf_counter()
    with output_directory(out) as dest:
        for epoch in range(1, settings["max_epochs"] + 1):
            model.train()
            x, y = make_batch(banks["train"], scale, cfg, settings, np.random.default_rng([seed, 0, epoch]), True)
            total = 0.
            for batch in torch.randperm(len(x)).split(hp["batch_size"]):
                loss = cross_entropy(model(x[batch]), y[batch])
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(batch)
            model.eval()
            with torch.no_grad():
                logits = model(xval)
                val = cross_entropy(logits, yval).item()
                acc = (logits.argmax(1) == yval).float().mean().item()
            record = dict(epoch=epoch, train_loss=total/len(x), val_loss=val, val_accuracy=acc,
                          lr=opt.param_groups[0]["lr"], time_s=time.perf_counter() - started)
            history.append(record)
            if val < best:
                best, best_epoch = val, epoch
                torch.save(dict(version=2, weights=model.state_dict(), architecture=model.architecture,
                                scale=scale.tolist(), settings=settings, sensor_xi=sensor_xi, epoch=epoch),
                           dest / "best.pt")
            step_scheduler(scheduler, val)
            if progress:
                progress(record)
            elif epoch % 10 == 0:
                print(f"diagnostic epoch {epoch}: val_loss={val:.4f}", flush=True)
            if epoch - best_epoch >= settings["patience"]:
                stopped = "early_stopping"
                break
            if should_stop and should_stop():
                stopped = "user"
                break
        model.load_state_dict(torch.load(dest / "best.pt", weights_only=True)["weights"])
        model.eval()
        with torch.no_grad():
            val_pred = model(xval).argmax(1).numpy()
            xtest, ytest = make_batch(banks["test"], scale, cfg, settings, np.random.default_rng([seed, 2]), False)
            pred = model(xtest).argmax(1).numpy()
        metrics = dict(best_epoch=best_epoch, test_geometries=len(banks["test"][0]),
                       **classification_metrics(ytest.numpy(), pred),
                       validation=classification_metrics(yval.numpy(), val_pred))
        (dest / "metrics.json").write_text(json.dumps(metrics, indent=2))
        (dest / "history.json").write_text(json.dumps(history, indent=2))
        summary = dict(source=str(source), diagnostic=settings, geometries={s: len(b[0]) for s, b in banks.items()},
                       best_epoch=best_epoch, best_val_loss=best, epochs_run=len(history), stopped_by=stopped,
                       hyperparameters=hp, n_parameters=n_parameters(model), train_time_s=history[-1]["time_s"])
        save_run_metadata(dest, cfg, "beam_project.training.train_stiffness", summary)
        if not progress:
            print(json.dumps(metrics), flush=True)
    return dict(summary, metrics=metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--diagnostic", type=Path, default=Path("configs/damage.yaml"))
    parser.add_argument("--source", type=Path, default=Path("data/target"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/stiffness_detector"))
    parser.add_argument("--hyper", type=json.loads, default=None, help="JSON hyperparameter overrides")
    args = parser.parse_args()
    fit(load_config(args.config), yaml.safe_load(args.diagnostic.read_text("utf8")), args.source, args.out,
        args.hyper)
