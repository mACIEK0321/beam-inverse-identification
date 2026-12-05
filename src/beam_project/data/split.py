"""Split clean cases by geometry, fit train-only scales and freeze evaluation observations."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from beam_project.config import derive_rng, load_config, save_run_metadata
from beam_project.data.noise import compute_noise_scales, make_observation
from beam_project.data.storage import output_directory
from beam_project.physics.sensors import CHANNEL_SETS, layout_from_config

FEATURES = ["L", "b", "h0", "h1", "h2", "E"]


def geometry_split(frame, fractions, seed):
    names = ("train", "val", "test")
    weights = np.array([fractions[k] for k in names])
    if not np.isclose(weights.sum(), 1) or not np.all(weights > 0):
        raise ValueError("split fractions must be positive and sum to 1")
    groups = sorted(frame.loc[~frame.ood, "geometry_id"].unique())
    groups = derive_rng(seed).permutation(groups)
    counts = np.floor(len(groups) * weights).astype(int)
    remainder = len(groups) - counts.sum()
    counts[np.argsort(-(len(groups) * weights - counts), kind="stable")[:remainder]] += 1
    if np.min(counts) < 1:
        raise ValueError("too few geometries to populate all three splits")
    mapping = {g: name for name, ids in zip(names, np.split(groups, counts.cumsum()[:-1])) for g in ids}
    return frame.geometry_id.map(mapping).fillna("ood")


def observation_seed(seed, case_id, stream, epoch=0):
    """Separate frozen evaluation draws (0) from per-epoch training draws (1)."""
    key = int.from_bytes(case_id.encode("utf-8"), "big")
    rng = derive_rng(seed, key, stream, epoch)
    return int(rng.bit_generator.random_raw())


def training_observation(cfg, scales, case_id, w, eps, epoch):
    """Draw a reproducible layout, noise level and channel dropout for a training case."""
    seed = observation_seed(cfg["seeds"]["noise"], case_id, 1, epoch)
    rng = np.random.default_rng(seed)
    layout = layout_from_config(cfg, rng.choice(list(cfg["sensors"]["layouts"])), rng.choice(list(CHANNEL_SETS)))
    return make_observation(w, eps, layout, rng.choice(cfg["noise"]["levels"]), scales, rng,
                            n_fail=int(rng.integers(0, 3)), noise_seed=seed)


def prepare(cfg, source: Path, out: Path):
    meta = json.loads((source / "run_metadata.json").read_text("utf-8"))
    if cfg["seeds"]["generator"] != meta["config"]["seeds"]["generator"]:
        raise ValueError("generator seed differs from the clean dataset configuration")
    for section in ("domain", "filters", "grid", "sensors", "solver", "dataset"):
        if meta["config"][section] != cfg[section]:
            raise ValueError(f"{section} differs from the clean dataset configuration")
    frame = pd.read_parquet(source / "cases.parquet")
    with output_directory(out) as dest, np.load(source / "fields.npz", allow_pickle=False) as fields:
        if not frame.case_id.is_unique or not np.array_equal(frame.case_id, fields["case_id"]):
            raise ValueError("case_id mismatch between Parquet and NPZ")
        frame["split"] = geometry_split(frame, cfg["dataset"]["split_fractions"], cfg["seeds"]["split"])
        if (frame.groupby("geometry_id").split.nunique() != 1).any():
            raise ValueError("a geometry occurs in multiple splits")
        frame.to_parquet(dest / "cases.parquet", index=False)
        w, eps = fields["sensor_w_clean"], fields["sensor_eps_clean"]
        train = frame.split.eq("train")
        scales = compute_noise_scales(w[train], eps[train])
        scales.save(dest / "noise_scales.json")
        features = frame.loc[train, FEATURES]
        std = features.std(ddof=0).replace(0, 1)
        norm = dict(features=FEATURES, mean=features.mean().tolist(), std=std.tolist(), n_train=int(train.sum()))
        (dest / "normalization.json").write_text(json.dumps(norm, indent=2), "utf-8")
        layout = layout_from_config(cfg)
        for name in ("val", "test", "ood"):
            indices = np.flatnonzero(frame.split == name)
            ids = frame.case_id.to_numpy(dtype=str)[indices]
            seeds = [observation_seed(cfg["seeds"]["noise"], cid, 0) for cid in ids]
            for i, level in enumerate(cfg["noise"]["levels"]):
                obs = [make_observation(w[j], eps[j], layout, level, scales, np.random.default_rng(seed))
                       for j, seed in zip(indices, seeds)]
                np.savez_compressed(dest / f"{name}_{i}.npz", case_id=ids, layout_id=layout.layout_id,
                                    noise_level=level, noise_seed=np.asarray(seeds, dtype=np.uint64),
                                    sensor_w=[o.w for o in obs], sensor_eps=[o.eps for o in obs],
                                    mask_w=[o.mask_w for o in obs], mask_eps=[o.mask_eps for o in obs])
        from beam_project.evaluation.dataset_report import write_report
        write_report(dest, frame, meta["extra"], scales)
        save_run_metadata(dest, cfg, "beam_project.data.split", {"source": str(source), "generator": meta["extra"]})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--source", type=Path, default=Path("data/pilot"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    out = args.out or args.source / "prepared"
    prepare(load_config(args.config), args.source, out)
    print(out.resolve())


if __name__ == "__main__":
    main()
