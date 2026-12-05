"""Independent healthy/four-zone classifier for a known static probe load."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from beam_project.models.layers import check_architecture, mlp

DEFAULT_DETECTOR = Path(__file__).resolve().parents[3] / "artifacts/stiffness_detector/best.pt"
DEFAULT_DETECTOR_ARCHITECTURE = dict(hidden=[96, 64], activation="relu", dropout=0.0)
N_DIAGNOSTIC_FEATURES = 72
CLASSES = 5


def diagnostic_features(observed, healthy, mask, scale):
    if not np.all(np.isfinite(np.asarray(observed)[mask])):
        raise ValueError("available diagnostic readings must be finite")
    features = np.concatenate((healthy / scale, np.where(mask, (observed-healthy)/scale, 0), mask), axis=-1)
    return torch.as_tensor(features, dtype=torch.float32)


class Detector(nn.Sequential):
    def __init__(self, architecture=None):
        arch = check_architecture({**DEFAULT_DETECTOR_ARCHITECTURE, **(architecture or {})})
        body = mlp([N_DIAGNOSTIC_FEATURES, *arch["hidden"]], arch["activation"], arch["dropout"])
        super().__init__(*body, nn.Linear(arch["hidden"][-1], CLASSES))
        self.architecture = arch


def load_detector(path=DEFAULT_DETECTOR):
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle["version"] not in (1, 2):
        raise ValueError("unsupported diagnostic checkpoint")
    model = Detector(bundle.get("architecture"))
    model.load_state_dict(bundle["weights"])
    return model.eval(), bundle


@torch.inference_mode()
def diagnose(model, bundle, healthy, observation):
    if not observation.n_active or not np.allclose(observation.layout.xi, bundle["sensor_xi"], atol=1e-10, rtol=0):
        raise ValueError("expected available readings on the diagnostic sensor grid")
    values = np.r_[observation.w, observation.eps]
    mask = np.r_[observation.mask_w, observation.mask_eps]
    x = diagnostic_features(values, healthy, mask, np.array(bundle["scale"]))
    probabilities = model(x).softmax(-1).numpy()
    return int(probabilities.argmax()), probabilities
