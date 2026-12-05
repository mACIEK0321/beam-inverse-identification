"""Shared building blocks for the configurable multilayer perceptrons."""
from torch import nn

ACTIVATIONS = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU, "tanh": nn.Tanh}


def mlp(sizes, activation="relu", dropout=0.0):
    """Linear + activation (+ dropout) blocks for consecutive widths in ``sizes``.

    Without dropout the module indices are 0, 2, 4, ... for the linear layers, which keeps
    the state dicts of the original fixed architectures loadable.
    """
    if activation not in ACTIVATIONS:
        raise ValueError(f"unknown activation {activation!r}; expected one of {sorted(ACTIVATIONS)}")
    if not 0 <= dropout < 1:
        raise ValueError("dropout must lie in [0, 1)")
    layers = []
    for width_in, width_out in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(int(width_in), int(width_out)), ACTIVATIONS[activation]()]
        if dropout:
            layers.append(nn.Dropout(dropout))
    return layers


def n_parameters(model):
    return sum(p.numel() for p in model.parameters())


def check_architecture(arch):
    hidden = [int(h) for h in arch["hidden"]]
    if not hidden or min(hidden) < 1:
        raise ValueError("at least one hidden layer with a positive width is required")
    return dict(arch, hidden=hidden, dropout=float(arch.get("dropout", 0.0)))
