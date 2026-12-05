"""Shared feature encoding and training/evaluation splits for load identification."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset

from beam_project.data.split import FEATURES
from beam_project.physics.sensors import CHANNEL_SETS, layout_from_config

N_FEATURES = 54


def preprocessing(source, cfg):
    prepared = Path(source) / "prepared"
    norm = json.loads((prepared / "normalization.json").read_text())
    scales = json.loads((prepared / "noise_scales.json").read_text())
    if norm["features"] != FEATURES or scales["source"] != "train":
        raise ValueError("incompatible preprocessing contract")
    return dict(normalization=norm, scales=scales, sensor_xi=cfg["sensors"]["candidate_xi"])


def encode(geometry, w, eps, mw, me, prep):
    """Encode a case or batch, preserving the distinction between absent and zero."""
    norm, scales = prep["normalization"], prep["scales"]
    g = (np.asarray(geometry) - norm["mean"]) / norm["std"]
    result = np.concatenate((g, np.where(mw, w / scales["s_w"], 0),
                             np.where(me, eps / scales["s_eps"], 0), mw, me), axis=-1)
    if result.shape[-1] != N_FEATURES or not np.isfinite(result).all():
        raise ValueError("expected 54 finite features")
    return torch.as_tensor(result, dtype=torch.float32)


class LoadData:
    def __init__(self, source, cfg):
        self.source = Path(source)
        self.cfg = cfg
        self.prep = preprocessing(source, cfg)
        self.frame = pd.read_parquet(self.source / "prepared/cases.parquet")
        with np.load(self.source / "fields.npz") as f:
            if not np.array_equal(f["case_id"], self.frame.case_id):
                raise ValueError("dataset identifiers do not match")
            self.w, self.eps = f["sensor_w_clean"], f["sensor_eps_clean"]
            self.forces = torch.tensor(f["load_F"], dtype=torch.float32)
            self.xis = torch.tensor(f["load_xi"], dtype=torch.float32)
        self.geo = self.frame[FEATURES].to_numpy()
        self.classes = torch.tensor(self.frame.K.to_numpy() - 1)
        self.train_ids = np.flatnonzero(self.frame.split == "train")
        self.layout_names, self.layouts = [], []
        for name in cfg["sensors"]["layouts"]:
            for ch in CHANNEL_SETS:
                lay = layout_from_config(cfg, name, ch)
                self.layout_names.append(name)
                self.layouts.append(np.r_[lay.has_w, lay.has_eps])
        self.layouts = np.array(self.layouts)

    def dataset(self, idx, w, eps, mw, me):
        return TensorDataset(encode(self.geo[idx], w, eps, mw, me, self.prep), self.classes[idx],
                             self.forces[idx], self.xis[idx])

    def training(self, epoch, ids=None, levels=None, max_failures=2, layouts=None):
        """Fresh augmented observations: random layout and channel set, noise level and 0..max_failures
        lost channels per case. The defaults reproduce the stage-7 baseline augmentation (D-024)."""
        idx = self.train_ids if ids is None else np.asarray(ids)
        options = self.layouts
        if layouts is not None:
            options = self.layouts[np.isin(self.layout_names, list(layouts))]
            if not len(options):
                raise ValueError("select at least one sensor layout for augmentation")
        rng = np.random.default_rng([self.cfg["seeds"]["noise"], epoch])
        mask = options[rng.integers(len(options), size=len(idx))]
        order = np.argsort(np.where(mask, rng.random(mask.shape), 2), axis=1)
        drops = np.minimum(rng.integers(max_failures + 1, size=len(idx)), mask.sum(1) - 1)
        for j in range(max_failures):
            rows = np.flatnonzero(drops > j)
            mask[rows, order[rows, j]] = False
        level = rng.choice(self.cfg["noise"]["levels"] if levels is None else levels, size=(len(idx), 1))
        scale = self.prep["scales"]
        w = self.w[idx] + rng.normal(size=(len(idx), 12)) * level * scale["s_w"]
        eps = self.eps[idx] + rng.normal(size=(len(idx), 12)) * level * scale["s_eps"]
        return self.dataset(idx, w, eps, mask[:, :12], mask[:, 12:])

    def frozen_observations(self, split, level):
        """Raw frozen readings of a split (rows of ``self.frame``, w, eps, mask_w, mask_eps), the same
        observations the networks see through :meth:`frozen`; classical solvers use only active channels."""
        idx = np.flatnonzero(self.frame.split == split)
        number = self.cfg["noise"]["levels"].index(level)
        with np.load(self.source / f"prepared/{split}_{number}.npz") as f:
            if not np.array_equal(f["case_id"], self.frame.case_id.iloc[idx]):
                raise ValueError("frozen observation identifiers do not match")
            return idx, f["sensor_w"], f["sensor_eps"], f["mask_w"], f["mask_eps"]

    def frozen(self, split, level):
        idx, w, eps, mw, me = self.frozen_observations(split, level)
        return self.dataset(idx, w, eps, mw, me)
