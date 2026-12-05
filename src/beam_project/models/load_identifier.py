"""Four-head inverse MLP and inference from geometry and observed channels."""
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
CHECKPOINT_VERSION = 2


class LoadIdentifier(nn.Module):
    """Shared encoder, a count head for K=1..3 and one constrained regression head per K."""

    def __init__(self, domain, architecture=None):
        super().__init__()
        self.domain = domain
        self.architecture = check_architecture({**DEFAULT_ARCHITECTURE, **(architecture or {})})
        arch = self.architecture
        self.encoder = nn.Sequential(*mlp([N_FEATURES, *arch["hidden"]], arch["activation"], arch["dropout"]))
        width = arch["hidden"][-1]
        self.count = nn.Linear(width, 3)
        self.heads = nn.ModuleList(nn.Linear(width, 2*k + 1) for k in (1, 2, 3))

    def decode(self, hidden):
        flo, fhi = self.domain["F"]
        lo, hi = self.domain["load_xi"]
        gap = self.domain["min_load_spacing_xi"]
        heads = []
        for k, head in enumerate(self.heads, 1):
            raw = head(hidden)
            force = flo + (fhi - flo) * raw[:, :k].sigmoid()
            shares = raw[:, k:].softmax(-1).cumsum(-1)[:, :k]
            xi = lo + (hi - lo - (k-1)*gap) * shares + gap * torch.arange(k, device=hidden.device)
            heads.append((force, xi))
        return self.count(hidden), heads

    def forward(self, x):
        return self.decode(self.encoder(x))


def objective(outputs, classes, force, xi, settings):
    logits, heads = outputs
    loss = fn.cross_entropy(logits, classes)
    for k, (fhat, xhat) in enumerate(heads, 1):
        active = (classes == k - 1).float().unsqueeze(1)
        fref = settings["F_ref"]
        ferr = fn.smooth_l1_loss(fhat/fref, force[:, :k]/fref, reduction="none")
        xerr = fn.smooth_l1_loss(xhat, xi[:, :k], reduction="none")
        loss = loss + ((settings["loss_alpha"]*ferr + settings["loss_beta"]*xerr) * active).sum() / (k*len(classes))
    return loss


def head_errors(outputs, classes, force, xi):
    """Count accuracy and the mean absolute force / position errors on cases with the correct K."""
    logits, heads = outputs
    predicted = logits.argmax(1)
    force_err, xi_err, n = 0.0, 0.0, 0
    for k, (fhat, xhat) in enumerate(heads, 1):
        rows = (classes == k - 1) & (predicted == k - 1)
        if rows.any():
            force_err += (fhat[rows] - force[rows, :k]).abs().sum().item()
            xi_err += (xhat[rows] - xi[rows, :k]).abs().sum().item()
            n += int(rows.sum()) * k
    return dict(accuracy=(predicted == classes).float().mean().item(),
                force_mae_N=force_err / n if n else float("nan"),
                position_mae_xi=xi_err / n if n else float("nan"))


def checkpoint(model, preprocessing, **extra):
    return dict(version=CHECKPOINT_VERSION, weights=model.state_dict(), domain=model.domain,
                architecture=model.architecture, preprocessing=preprocessing, **extra)


def load_model(path=DEFAULT_MODEL):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["version"] not in (1, CHECKPOINT_VERSION):
        raise ValueError("unsupported model format")
    model = LoadIdentifier(state["domain"], state.get("architecture"))
    model.load_state_dict(state["weights"])
    return model.eval(), state["preprocessing"]


@torch.inference_mode()
def predict_arrays(model, x):
    """Batch prediction: K probabilities, chosen K and its forces/positions padded with NaN to 3."""
    logits, heads = model(x)
    prob = logits.softmax(-1).numpy()
    k_hat = prob.argmax(1) + 1
    force = np.full((len(x), 3), np.nan)
    xi = np.full((len(x), 3), np.nan)
    for k, (f, positions) in enumerate(heads, 1):
        rows = k_hat == k
        force[rows, :k] = f.numpy()[rows]
        xi[rows, :k] = positions.numpy()[rows]
    return dict(prob=prob, K=k_hat, F=force, xi=xi)


@torch.inference_mode()
def layer_activations(model, x):
    """Inputs, hidden activations (after the nonlinearity) and K logits for one encoded case."""
    layers = [("Wejście (54 cechy)", x[0].numpy())]
    hidden = x
    number = 0
    for module in model.encoder:
        hidden = module(hidden)
        if not isinstance(module, (nn.Linear, nn.Dropout)):
            number += 1
            layers.append((f"Warstwa ukryta {number} ({hidden.shape[1]})", hidden[0].numpy()))
    logits, _ = model.decode(hidden)
    layers.append(("Głowa liczby sił (logity K=1,2,3)", logits[0].numpy()))
    return layers


@torch.inference_mode()
def identify(model, prep, geometry, material, observation):
    x = encode_observation(prep, geometry, material, observation)
    logits, heads = model(x.unsqueeze(0))
    prob = logits.softmax(-1)[0].numpy()
    proposals = [InversePrediction("ANN", k, f[0].numpy(), xi[0].numpy(), prob_K=prob.copy())
                 for k, (f, xi) in enumerate(heads, 1)]
    best = proposals.pop(int(prob.argmax()))
    best.alternatives = proposals
    return best


def encode_observation(prep, geometry, material, observation):
    if not np.allclose(observation.layout.xi, prep["sensor_xi"], rtol=0, atol=1e-10):
        raise ValueError("sensor positions differ from those used for training")
    if observation.n_active == 0:
        raise ValueError("at least one active measurement is required")
    return encode(np.r_[geometry.as_vector(), material.E], observation.w, observation.eps,
                  observation.mask_w, observation.mask_eps, prep)
