"""Automatic import test of every module + config / seed contracts (stage 0)."""

import importlib
import pkgutil

import numpy as np
import pytest

import beam_project
from beam_project.config import derive_rng, load_config, seed_for, stable_int, validate_config

# modules that need optional heavy dependencies are allowed to be skipped if missing
OPTIONAL_DEPS = {"torch", "streamlit"}


def _all_modules():
    return sorted(m.name for m in pkgutil.walk_packages(beam_project.__path__, prefix="beam_project."))


@pytest.mark.parametrize("name", _all_modules())
def test_module_imports(name):
    try:
        importlib.import_module(name)
    except ModuleNotFoundError as e:  # pragma: no cover
        if e.name in OPTIONAL_DEPS:
            pytest.skip(f"optional dependency {e.name} missing")
        raise


def test_default_config_loads_and_is_valid():
    cfg = load_config()
    assert cfg["grid"]["n_field"] == 101
    assert cfg["sensors"]["base_layout"] in cfg["sensors"]["layouts"]
    assert len(cfg["sensors"]["candidate_xi"]) == 12
    seeds = [seed_for(cfg, p) for p in ("generator", "split", "noise", "training")]
    assert len(set(seeds)) == 4


def test_config_rejects_shared_seeds():
    cfg = load_config()
    cfg["seeds"]["noise"] = cfg["seeds"]["split"]
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_config_rejects_layout_outside_candidates():
    cfg = load_config()
    cfg["sensors"]["layouts"]["bad"] = [0.33]
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_derived_rng_is_reproducible_and_independent():
    a = derive_rng(5, 1, 2).normal(size=4)
    b = derive_rng(5, 1, 2).normal(size=4)
    c = derive_rng(5, 2, 1).normal(size=4)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)
    assert stable_int("geom_000001") == stable_int("geom_000001")
