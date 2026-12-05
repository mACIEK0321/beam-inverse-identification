"""Configuration loading, independent seed streams and run-metadata logging (stage 0).

Seed policy (DECISIONS.md D-008): the config holds one integer per purpose
(``generator``, ``split``, ``noise``, ``training``). Never draw two purposes from one
stream. Derived per-item streams (e.g. noise for case i) use :func:`derive_rng`, which
combines the purpose seed with extra integer keys through ``numpy.random.SeedSequence``
so results do not depend on iteration order.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"

SEED_PURPOSES = ("generator", "split", "noise", "training")


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    path = Path(path) if path is not None else DEFAULT_CONFIG
    if not path.is_file():
        raise FileNotFoundError(f"config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"config {path} does not contain a mapping")
    validate_config(cfg)
    cfg.setdefault("_meta", {})["path"] = str(path)
    return cfg


def validate_config(cfg: dict[str, Any]) -> None:
    """Light structural validation; raises ValueError with a readable message."""
    for key in ("domain", "filters", "grid", "solver", "sensors", "noise", "seeds", "dataset", "training"):
        if key not in cfg:
            raise ValueError(f"config is missing section '{key}'")
    seeds = cfg["seeds"]
    for p in SEED_PURPOSES:
        if p not in seeds or not isinstance(seeds[p], int):
            raise ValueError(f"config.seeds.{p} must be an integer")
    if len({seeds[p] for p in SEED_PURPOSES}) != len(SEED_PURPOSES):
        raise ValueError("config.seeds must be pairwise different (independent streams)")
    d = cfg["domain"]
    for key in ("L", "b", "h", "F", "load_xi"):
        lo, hi = d[key]
        if not (0 < lo <= hi):
            raise ValueError(f"domain.{key} must satisfy 0 < lo <= hi, got {d[key]}")
    lo, hi = d["load_xi"]
    if hi > 1.0:
        raise ValueError("domain.load_xi upper bound must be <= 1")
    cand = np.asarray(cfg["sensors"]["candidate_xi"], dtype=float)
    if (cand.ndim != 1 or not cand.size or not np.isfinite(cand).all()
            or np.any(np.diff(cand) <= 0) or cand.min() < 0 or cand.max() > 1):
        raise ValueError("sensors.candidate_xi must be strictly increasing in [0, 1]")
    for name, xs in cfg["sensors"]["layouts"].items():
        missing = set(np.round(xs, 10)) - set(np.round(cand, 10))
        if missing:
            raise ValueError(f"layout {name} uses positions not in candidate_xi: {sorted(missing)}")


def seed_for(cfg: dict[str, Any], purpose: str) -> int:
    if purpose not in SEED_PURPOSES:
        raise KeyError(f"unknown seed purpose {purpose!r}; allowed: {SEED_PURPOSES}")
    return int(cfg["seeds"][purpose])


def derive_rng(base_seed: int, *keys: int) -> np.random.Generator:
    """Independent, order-free RNG for (base_seed, key1, key2, ...)."""
    return np.random.default_rng(np.random.SeedSequence([int(base_seed), *[int(k) for k in keys]]))


def stable_int(text: str) -> int:
    """Deterministic 32-bit integer from a string id (python's hash() is salted)."""
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "little")


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=5
        )
        return out.stdout.strip() or None
    except Exception:  # pragma: no cover - git not available
        return None


def environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "numpy": np.__version__,
    }
    for mod in ("scipy", "pandas", "torch", "sklearn"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None
    return info


def save_run_metadata(out_dir: str | Path, cfg: dict[str, Any], command: str, extra: dict | None = None) -> Path:
    """Write config + seeds + environment next to the outputs of a run. Returns the file path."""
    from beam_project.schemas import SCHEMA_VERSION

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "command": command,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "schema_version": SCHEMA_VERSION,
        "git_commit": _git_commit(),
        "environment": environment_info(),
        "config": {k: v for k, v in cfg.items() if k != "_meta"},
        "config_path": cfg.get("_meta", {}).get("path"),
        "extra": extra or {},
    }
    path = out_dir / "run_metadata.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str, ensure_ascii=False)
    return path
