"""Train the load identifier and publish the lowest-validation-loss checkpoint."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from beam_project.config import load_config, save_run_metadata
from beam_project.data.dataset import LoadData
from beam_project.data.storage import output_directory
from beam_project.models.layers import n_parameters
from beam_project.models.load_identifier import (CHECKPOINT_VERSION, LoadIdentifier, checkpoint, objective,
                                                 output_errors)
from beam_project.training.hyperparams import (architecture, load_hyperparameters, make_scheduler,
                                               step_scheduler)


def pilot(data, cfg, settings, arch=None):
    """Overfitting check on a few dozen clean cases (plan, stage 7)."""
    idx = np.concatenate([data.train_ids[data.classes[data.train_ids].numpy() == k][:12] for k in range(3)])
    mask = np.ones((len(idx), 12), dtype=bool)
    x, _, force, xi = data.dataset(idx, data.w[idx], data.eps[idx], mask, mask).tensors
    model = LoadIdentifier(cfg["domain"], arch)
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    history = []
    for _ in range(400):
        loss = objective(model(x), force, xi, settings)
        opt.zero_grad()
        loss.backward()
        opt.step()
        history.append(loss.item())
    with torch.no_grad():
        errors = output_errors(model(x), force, xi, cfg["domain"], settings["activation_threshold"])
    return dict(n=len(idx), loss_start=history[0], loss_end=history[-1], count_accuracy=errors["accuracy"],
                force_mae_N=errors["force_mae_N"], position_mae_xi=errors["position_mae_xi"])


def fit(cfg, source, out, hyper=None, progress=None, should_stop=None, sanity=True):
    """Train with the given hyperparameter overrides.

    ``progress(record)`` is called after every epoch with the history record; ``should_stop()``
    is polled after every epoch and ends training early (the best checkpoint is kept).
    Returns the run summary stored in ``run_metadata.json``.
    """
    hp = load_hyperparameters(cfg, hyper)
    settings = {key: hp[key] for key in ("loss_alpha", "loss_beta", "F_ref", "smooth_l1_delta",
                                         "activation_threshold")}
    torch.set_num_threads(2)
    data = LoadData(source, cfg)
    val_x, _, val_force, val_xi = data.frozen("val", cfg["noise"]["base_level"]).tensors
    ids = data.train_ids
    if hp["train_fraction"] < 1:
        rng = np.random.default_rng([hp["seed"], 7])
        ids = np.sort(rng.choice(ids, size=max(3, round(hp["train_fraction"] * len(ids))), replace=False))
    with output_directory(out) as dest:
        check = pilot(data, cfg, settings, architecture(hp)) if sanity else None
        torch.manual_seed(hp["seed"])
        model = LoadIdentifier(cfg["domain"], architecture(hp), hp["activation_threshold"])
        opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
        scheduler = make_scheduler(opt, hp)
        best, best_epoch, stopped = float("inf"), 0, "max_epochs"
        history = []
        started = time.perf_counter()
        for epoch in range(1, hp["max_epochs"] + 1):
            model.train()
            x, _, force, xi = data.training(epoch, ids, hp["noise_levels"], hp["max_failures"],
                                            hp["layouts"]).tensors
            total_loss = 0.
            for batch in torch.randperm(len(x)).split(hp["batch_size"]):
                loss = objective(model(x[batch]), force[batch], xi[batch], settings)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total_loss += loss.item() * len(batch)
            model.eval()
            with torch.no_grad():
                outputs = model(val_x)
                val = objective(outputs, val_force, val_xi, settings).item()
                errors = output_errors(outputs, val_force, val_xi, cfg["domain"], hp["activation_threshold"])
            record = dict(epoch=epoch, train_loss=total_loss/len(x), val_loss=val, val_accuracy=errors["accuracy"],
                          val_force_mae_N=errors["force_mae_N"], val_position_mae_xi=errors["position_mae_xi"],
                          lr=opt.param_groups[0]["lr"], time_s=time.perf_counter() - started)
            history.append(record)
            if val < best:
                best, best_epoch = val, epoch
                torch.save(checkpoint(model, data.prep, epoch=epoch, validation_loss=val), dest / "best.pt")
            step_scheduler(scheduler, val)
            if progress:
                progress(record)
            elif epoch == 1 or epoch % 10 == 0:
                print(f"epoch {epoch}: val_loss={val:.4f}, accuracy={errors['accuracy']:.3f}", flush=True)
            if epoch - best_epoch >= hp["patience"]:
                stopped = "early_stopping"
                break
            if should_stop and should_stop():
                stopped = "user"
                break
        (dest / "history.json").write_text(json.dumps(history, indent=2))
        summary = dict(model_format=CHECKPOINT_VERSION, source=str(source), n_train=len(ids), n_val=len(val_x),
                       best_epoch=best_epoch, best_val_loss=best, epochs_run=len(history), stopped_by=stopped,
                       max_epochs=hp["max_epochs"], hyperparameters=hp, n_parameters=n_parameters(model),
                       train_time_s=history[-1]["time_s"], pilot=check)
        save_run_metadata(dest, cfg, "beam_project.training.train_loads", summary)
    return summary


def train(cfg, source, out, max_epochs=None, hyper=None):
    overrides = dict(hyper or {})
    if max_epochs:
        overrides["max_epochs"] = max_epochs
    return fit(cfg, source, out, overrides)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--source", type=Path, default=Path("data/target"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/load_identifier"))
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--hyper", type=json.loads, default=None,
                        help='JSON overrides, e.g. \'{"hidden": [256, 256], "lr": 0.002}\'')
    args = parser.parse_args()
    train(load_config(args.config), args.source, args.out, args.max_epochs, args.hyper)
