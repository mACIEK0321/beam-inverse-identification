"""Regression-only inverse MLP (DECISIONS.md D-031) and inference from geometry and observed channels.

A shared encoder feeds two linear heads with three neurons each: force values ``[F1, F2, F3]`` and force
positions ``[xi1, xi2, xi3]``. Slots follow the dataset contract: existing loads come first, sorted by
position, and a load that does not exist has the value 0 N. There is no classifier; the number of loads is
the number of force outputs that reach the activation threshold (:func:`activate_loads`).
"""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn

from beam_project.data.dataset import N_FEATURES, encode
from beam_project.models.layers import check_architecture, mlp
from beam_project.schemas import InversePrediction

DEFAULT_MODEL = Path(__file__).resolve().parents[3] / "artifacts/load_identifier/best.pt"
DEFAULT_ARCHITECTURE = dict(hidden=[128, 256, 128], activation="relu", dropout=0.0)
DEFAULT_THRESHOLD = 5.0  # [N]
MAX_LOADS = 3
CHECKPOINT_VERSION = 3  # 1 and 2: the former count classifier with one regression head per K


class LoadIdentifier(nn.Module):
    """Shared encoder, a head of three force values and a head of three positions."""

    def __init__(self, domain, architecture=None, activation_threshold=DEFAULT_THRESHOLD):
        super().__init__()
        self.domain = domain
        self.activation_threshold = float(activation_threshold)
        self.architecture = check_architecture({**DEFAULT_ARCHITECTURE, **(architecture or {})})
        arch = self.architecture
        self.encoder = nn.Sequential(*mlp([N_FEATURES, *arch["hidden"]], arch["activation"], arch["dropout"]))
        self.force_head = nn.Linear(arch["hidden"][-1], MAX_LOADS)
        self.position_head = nn.Linear(arch["hidden"][-1], MAX_LOADS)

    def decode(self, hidden):
        """Force values in [0, F_max] N and ordered positions, both of shape (n, 3).

        Positions use stick-breaking (as in ``inverse/parametrization.py``), so ``xi_i`` depends only on
        outputs 1..i and neighbours are always at least the minimum spacing apart. Every slot can reach the
        end of the admissible range, because a single load (slot 1) may lie anywhere in it. The common upper
        limit depends on how many loads are active, so :func:`activate_loads` applies it after thresholding.
        """
        lo, hi = self.domain["load_xi"]
        force = self.domain["F"][1] * self.force_head(hidden).sigmoid()
        used = 1 - torch.cumprod(torch.sigmoid(-self.position_head(hidden)), dim=-1)
        slots = torch.arange(MAX_LOADS, device=hidden.device)
        return force, lo + (hi - lo) * used + self.domain["min_load_spacing_xi"] * slots

    def forward(self, x):
        return self.decode(self.encoder(x))


def objective(outputs, force, xi, settings):
    """``alpha * SmoothL1(F / F_ref)`` over all three slots (absent loads have the target 0 N) plus
    ``beta * SmoothL1(xi)`` averaged over the loads that exist.

    ``delta`` is the transition from the quadratic to the linear branch. Normalised errors never exceed 1, so
    the PyTorch default of 1 would be a plain squared error, which answers an uncertain load with a small
    phantom force instead of 0 N (D-031).
    """
    fhat, xhat = outputs
    delta = settings["smooth_l1_delta"]
    exists = (force > 0).to(xhat.dtype)
    force_loss = fn.smooth_l1_loss(fhat / settings["F_ref"], force / settings["F_ref"], beta=delta)
    position_loss = fn.smooth_l1_loss(xhat, xi, reduction="none", beta=delta)
    return settings["loss_alpha"] * force_loss \
        + settings["loss_beta"] * (position_loss * exists).sum() / exists.sum().clamp(min=1)


def activate_loads(force, xi, domain, threshold=DEFAULT_THRESHOLD):
    """Turn raw outputs (n, 3) into load configurations.

    Outputs of at least ``threshold`` newtons are existing loads. They are moved to the first slots (their
    order along the beam is kept) and shifted back into the admissible range if the last one exceeds it;
    values and positions of inactive loads are set to 0. Returns ``(K, F, xi)`` with the padding of the dataset.
    """
    force, xi = np.asarray(force, dtype=float), np.asarray(xi, dtype=float)
    active = force >= threshold
    count = active.sum(1)
    order = np.argsort(~active, axis=1, kind="stable")
    force, xi = np.take_along_axis(force, order, 1), np.take_along_axis(xi, order, 1)
    offsets = domain["min_load_spacing_xi"] * np.arange(MAX_LOADS)
    limit = domain["load_xi"][1] - domain["min_load_spacing_xi"] * (count - 1)
    # xi - offsets is non-decreasing, so clipping it keeps both the order and the minimum spacing
    xi = np.minimum(xi - offsets, limit[:, None]) + offsets
    exists = np.arange(MAX_LOADS)[None] < count[:, None]
    return count, np.where(exists, force, 0.0), np.where(exists, xi, 0.0)


def output_errors(outputs, force, xi, domain, threshold):
    """Accuracy of the load count from the threshold, mean absolute force error over all three slots after
    zeroing inactive loads, and mean absolute position error of the existing loads (network output)."""
    fhat, xhat = (v.numpy() for v in outputs)
    force, xi = force.numpy(), xi.numpy()
    exists = force > 0
    count, values, _ = activate_loads(fhat, xhat, domain, threshold)
    return dict(accuracy=float(np.mean(count == exists.sum(1))),
                force_mae_N=float(np.mean(abs(values - force))),
                position_mae_xi=float(abs(xhat - xi)[exists].mean()))


def checkpoint(model, preprocessing, **extra):
    return dict(version=CHECKPOINT_VERSION, weights=model.state_dict(), domain=model.domain,
                architecture=model.architecture, activation_threshold=model.activation_threshold,
                preprocessing=preprocessing, **extra)


def load_model(path=DEFAULT_MODEL):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["version"] != CHECKPOINT_VERSION:
        raise ValueError(f"unsupported model format {state['version']}: the classifier-based networks were replaced "
                         f"by the regression model (format {CHECKPOINT_VERSION}); train the model again")
    model = LoadIdentifier(state["domain"], state["architecture"], state["activation_threshold"])
    model.load_state_dict(state["weights"])
    return model.eval(), state["preprocessing"]


@torch.inference_mode()
def predict_arrays(model, x, threshold=None):
    """Batch prediction: raw outputs and the configurations after thresholding (inactive loads are 0)."""
    raw_F, raw_xi = (v.numpy() for v in model(x))
    count, force, xi = activate_loads(raw_F, raw_xi, model.domain,
                                      model.activation_threshold if threshold is None else threshold)
    return dict(K=count, F=force, xi=xi, raw_F=raw_F, raw_xi=raw_xi)


@torch.inference_mode()
def layer_activations(model, x):
    """Inputs, hidden activations (after the nonlinearity) and both output heads for one encoded case."""
    layers = [("Wejście (54 cechy)", x[0].numpy())]
    hidden = x
    number = 0
    for module in model.encoder:
        hidden = module(hidden)
        if not isinstance(module, (nn.Linear, nn.Dropout)):
            number += 1
            layers.append((f"Warstwa ukryta {number} ({hidden.shape[1]})", hidden[0].numpy()))
    force, xi = model.decode(hidden)
    layers.append(("Głowa wartości sił (F1, F2, F3) [N]", force[0].numpy()))
    layers.append(("Głowa położeń (ξ1, ξ2, ξ3)", xi[0].numpy()))
    return layers


def identify(model, prep, geometry, material, observation, threshold=None):
    """Loads for one observation. ``K`` may be 0 when no output reaches the threshold; ``extra`` keeps the
    three raw force outputs and the threshold for the diagnostics view."""
    threshold = model.activation_threshold if threshold is None else float(threshold)
    pred = predict_arrays(model, encode_observation(prep, geometry, material, observation).unsqueeze(0), threshold)
    k = int(pred["K"][0])
    return InversePrediction("ANN", k, pred["F"][0, :k], pred["xi"][0, :k],
                             extra=dict(raw_F=pred["raw_F"][0].astype(float), threshold=threshold))


def encode_observation(prep, geometry, material, observation):
    if not np.allclose(observation.layout.xi, prep["sensor_xi"], rtol=0, atol=1e-10):
        raise ValueError("sensor positions differ from those used for training")
    if observation.n_active == 0:
        raise ValueError("at least one active measurement is required")
    return encode(np.r_[geometry.as_vector(), material.E], observation.w, observation.eps,
                  observation.mask_w, observation.mask_eps, prep)
