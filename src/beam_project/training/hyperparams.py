"""Hyperparameters of both networks: defaults from the configuration and validation of overrides.

The web application and the CLIs share these functions, so a run started from the browser is
described by exactly the same dictionary that is stored in its ``run_metadata.json``.
"""
from beam_project.models.layers import ACTIVATIONS

SCHEDULERS = ("none", "cosine", "plateau")


def load_hyperparameters(cfg, overrides=None):
    """Load-identifier settings: stage-7 start values (config ``training``) + architecture."""
    t = cfg["training"]
    hp = dict(hidden=[128, 256, 128], activation="relu", dropout=0.0,
              lr=float(t["lr"]), weight_decay=0.01, batch_size=int(t["batch_size"]),
              max_epochs=int(t["max_epochs"]), patience=int(t["early_stopping_patience"]),
              scheduler="none", loss_alpha=float(t["loss_alpha"]), loss_beta=float(t["loss_beta"]),
              F_ref=float(t["F_ref"]), seed=int(cfg["seeds"]["training"]), train_fraction=1.0,
              noise_levels=[float(r) for r in cfg["noise"]["levels"]], max_failures=2,
              layouts=list(cfg["sensors"]["layouts"]))
    unknown = set(overrides or {}) - set(hp)
    if unknown:
        raise ValueError(f"unknown hyperparameters: {sorted(unknown)}")
    hp.update(overrides or {})
    _check_common(hp)
    if not 0 < hp["train_fraction"] <= 1:
        raise ValueError("train_fraction must lie in (0, 1]")
    if hp["loss_alpha"] < 0 or hp["loss_beta"] < 0 or hp["F_ref"] <= 0:
        raise ValueError("loss weights must be non-negative and F_ref positive")
    if not hp["noise_levels"] or min(hp["noise_levels"]) < 0:
        raise ValueError("select at least one non-negative noise level")
    if not hp["layouts"] or not set(hp["layouts"]) <= set(cfg["sensors"]["layouts"]):
        raise ValueError("augmentation layouts must come from the configuration")
    if hp["max_failures"] not in (0, 1, 2, 3):
        raise ValueError("max_failures must be between 0 and 3")
    return hp


def detector_hyperparameters(settings, overrides=None):
    """Stiffness-detector settings: experiment (configs/damage.yaml) + architecture + optimiser."""
    hp = dict(hidden=[96, 64], activation="relu", dropout=0.0, lr=1e-3, weight_decay=0.01, batch_size=256,
              max_epochs=int(settings["max_epochs"]), patience=int(settings["patience"]), scheduler="none",
              seed=int(settings["seed"]), stiffness_loss=[float(v) for v in settings["stiffness_loss"]],
              noise_levels=[float(r) for r in settings["noise_levels"]])
    unknown = set(overrides or {}) - set(hp)
    if unknown:
        raise ValueError(f"unknown hyperparameters: {sorted(unknown)}")
    hp.update(overrides or {})
    _check_common(hp)
    low, high = hp["stiffness_loss"]
    if not 0 < low <= high < 1:
        raise ValueError("stiffness loss range must satisfy 0 < low <= high < 1")
    if not hp["noise_levels"] or min(hp["noise_levels"]) < 0:
        raise ValueError("select at least one non-negative noise level")
    return hp


def _check_common(hp):
    hp["hidden"] = [int(h) for h in hp["hidden"]]
    if not hp["hidden"] or min(hp["hidden"]) < 1:
        raise ValueError("at least one hidden layer with a positive width is required")
    if hp["activation"] not in ACTIVATIONS:
        raise ValueError(f"activation must be one of {sorted(ACTIVATIONS)}")
    if hp["scheduler"] not in SCHEDULERS:
        raise ValueError(f"scheduler must be one of {SCHEDULERS}")
    if not 0 <= hp["dropout"] < 1 or hp["lr"] <= 0 or hp["weight_decay"] < 0:
        raise ValueError("invalid dropout, learning rate or weight decay")
    if hp["batch_size"] < 1 or hp["max_epochs"] < 1 or hp["patience"] < 1:
        raise ValueError("batch size, epoch limit and patience must be positive")


def architecture(hp):
    return dict(hidden=hp["hidden"], activation=hp["activation"], dropout=hp["dropout"])


def make_scheduler(optimizer, hp):
    import torch

    if hp["scheduler"] == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=hp["max_epochs"])
    if hp["scheduler"] == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=max(2, hp["patience"]//3))
    return None


def step_scheduler(scheduler, val_loss):
    import torch

    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        scheduler.step(val_loss)
    elif scheduler is not None:
        scheduler.step()
