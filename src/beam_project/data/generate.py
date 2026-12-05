"""Random sampling of beam cases (plan stage 4, first two items).

Sampling design (D-015):
* geometry: L, b, h0, h1, h2 independently uniform in the config ranges; the
  geometry-only filters (slenderness, taper) are applied by re-sampling the geometry;
* material: uniform over the config materials;
* K: chosen by the caller (the generator should cycle K to keep classes balanced);
* positions: EXACTLY uniform over the valid set {ordered, in [lo, hi], gaps >= d}
  via sorted uniforms on the free length S plus (i-1) d (no rejection loop);
* forces: independently uniform in [F_lo, F_hi];
* load-dependent filters (stress, deflection): the loads are re-drawn up to
  ``max_load_tries`` times for the SAME geometry; rejection reasons are counted.
"""

from __future__ import annotations

from collections import Counter
import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from beam_project.physics.forward import DEFAULT_FILTERS, physical_limit_violations, solve_forward
from beam_project.physics.geometry import field_grid, materials_from_config, slenderness, taper_ratio
from beam_project.schemas import BeamCase, BeamGeometry, BeamResponse, Material
from beam_project.config import derive_rng, load_config, save_run_metadata
from beam_project.data.storage import output_directory


def _filters(cfg: dict[str, Any]) -> dict[str, float]:
    return {**DEFAULT_FILTERS, **cfg.get("filters", {})}


def sample_geometry(rng: np.random.Generator, cfg: dict[str, Any], max_tries: int = 10_000,
                    rejections: Counter | None = None) -> BeamGeometry:
    d, f = cfg["domain"], _filters(cfg)
    for _ in range(max_tries):
        g = BeamGeometry(rng.uniform(*d["L"]), rng.uniform(*d["b"]), *rng.uniform(*d["h"], size=3))
        reasons = []
        if slenderness(g) < f["min_slenderness"]:
            reasons.append("slenderness")
        if taper_ratio(g) > f["max_taper_ratio"]:
            reasons.append("taper_ratio")
        if not reasons:
            return g
        if rejections is not None:
            rejections.update(reasons)
    raise RuntimeError("could not sample a valid geometry; check domain and filters")


def sample_material(rng: np.random.Generator, cfg: dict[str, Any]) -> Material:
    mats = materials_from_config(cfg)
    return mats[int(rng.integers(len(mats)))]


def sample_load_positions(rng: np.random.Generator, K: int, lo: float, hi: float, d: float) -> np.ndarray:
    """Uniform over {lo <= xi_1 < ... < xi_K <= hi, gaps >= d}."""
    S = hi - lo - (K - 1) * d
    if S < 0:
        raise ValueError(f"K={K} loads with spacing {d} do not fit in [{lo}, {hi}]")
    return lo + np.sort(rng.uniform(0.0, S, size=K)) + d * np.arange(K)


def sample_loads(rng: np.random.Generator, cfg: dict[str, Any], K: int) -> tuple[np.ndarray, np.ndarray]:
    d = cfg["domain"]
    xi = sample_load_positions(rng, K, *d["load_xi"], d["min_load_spacing_xi"])
    F = rng.uniform(*d["F"], size=K)
    return F, xi


def sample_case_for_geometry(
    rng: np.random.Generator,
    cfg: dict[str, Any],
    geometry: BeamGeometry,
    material: Material,
    K: int,
    max_load_tries: int = 50,
    rejections: Counter | None = None,
    x_eval: np.ndarray | None = None,
    **case_kw: Any,
) -> tuple[BeamCase, BeamResponse] | None:
    """Draw loads for a fixed geometry until the physical filters pass (None if impossible)."""
    f = _filters(cfg)
    if x_eval is None:
        x_eval = field_grid(geometry.L, cfg["grid"]["n_field"])
    for _ in range(max_load_tries):
        F, xi = sample_loads(rng, cfg, K)
        case = BeamCase.from_xi(geometry, material, F, xi, **case_kw)
        settings = cfg["solver"]
        method = settings["method"]
        resp = solve_forward(case, x_eval=x_eval, method=method, n_base=settings["fast_n_base"],
                             n_gauss=settings[f"{method}_n_gauss"])
        reasons = physical_limit_violations(case, resp, f)
        if not reasons:
            return case, resp
        if rejections is not None:
            rejections.update(reasons)
    return None


def sample_valid_case(rng: np.random.Generator, cfg: dict[str, Any], K: int | None = None,
                      max_geometry_tries: int = 200, rejections: Counter | None = None) -> tuple[BeamCase, BeamResponse]:
    """Convenience sampler of one filtered case (used by analyses / tests, not the generator)."""
    for _ in range(max_geometry_tries):
        g = sample_geometry(rng, cfg, rejections=rejections)
        m = sample_material(rng, cfg)
        k = int(rng.choice(cfg["domain"]["K"])) if K is None else int(K)
        out = sample_case_for_geometry(rng, cfg, g, m, k, rejections=rejections)
        if out is not None:
            return out
        if rejections is not None:
            rejections.update(["geometry_without_valid_loads"])
    raise RuntimeError("could not sample a valid case")


def generate(cfg: dict, out: Path, size: str = "pilot", n_cases: int | None = None):
    """Write clean, keyed cases and fields. OOD cases are additional to n_cases."""
    data = cfg["dataset"]
    n = data[f"{size}_cases"] if n_cases is None else n_cases
    per_geometry = data["loads_per_geometry"]
    cutoff = data["ood_h2_threshold"]
    if not cfg["domain"]["h"][0] < cutoff < cfg["domain"]["h"][1]:
        raise ValueError("ood_h2_threshold must be inside domain.h")
    if n < 1 or per_geometry < 1 or not 0 < data["ood_fraction"] <= 1:
        raise ValueError("invalid dataset size, loads_per_geometry or ood_fraction")
    materials = materials_from_config(cfg)
    classes = cfg["domain"]["K"]
    if not classes or not set(classes) <= {1, 2, 3}:
        raise ValueError("the dataset contract supports K in {1, 2, 3}")
    field_xi = np.linspace(0, 1, cfg["grid"]["n_field"])
    sensor_xi = np.asarray(cfg["sensors"]["candidate_xi"])
    grid = np.union1d(field_xi, sensor_xi)
    fields, sensors = np.searchsorted(grid, field_xi), np.searchsorted(grid, sensor_xi)
    rows = []
    arrays = {key: [] for key in ("field_w", "field_sigma", "field_M", "sensor_w_clean", "sensor_eps_clean",
                                  "load_F", "load_xi", "load_mask")}
    seen = set()
    rejections = Counter()
    with output_directory(out) as dest:
        for is_ood, count in enumerate((n, max(1, round(n * data["ood_fraction"])))):
            prefix = f"{size}-{'ood' if is_ood else 'id'}"
            for group, start in enumerate(range(0, count, per_geometry)):
                rng = derive_rng(cfg["seeds"]["generator"], 0, int(size == "target"), is_ood, group)
                mat = materials[group % len(materials)]
                gid = f"{prefix}-g{group:06d}"
                for _ in range(10000):
                    geom = sample_geometry(rng, cfg, rejections=rejections)
                    if (geom.h2 >= cutoff) != bool(is_ood) or geom in seen:
                        continue
                    batch = []
                    for j in range(start, min(start + per_geometry, count)):
                        case_id = f"{prefix}-c{j:07d}"
                        pair = sample_case_for_geometry(rng, cfg, geom, mat, classes[j % len(classes)],
                                                        rejections=rejections, x_eval=grid * geom.L,
                                                        case_id=case_id, geometry_id=gid)
                        if pair is None:
                            rejections["geometry_without_batch"] += 1
                            break
                        batch.append(pair)
                    else:
                        break
                else:
                    raise RuntimeError(f"could not sample a complete geometry group for {gid}")
                seen.add(geom)
                for case, response in batch:
                    rows.append(dict(case_id=case.case_id, geometry_id=gid, ood=bool(is_ood), **vars(geom),
                                     material=mat.name, E=mat.E, fy=mat.fy, K=case.K, sigma_max=response.sigma_max,
                                     sigma_max_xi=response.sigma_max_x / geom.L, w_max=response.w_max))
                    arrays["field_w"].append(response.w[fields])
                    arrays["field_sigma"].append(response.sigma_top[fields])
                    arrays["field_M"].append(response.M[fields])
                    arrays["sensor_w_clean"].append(response.w[sensors])
                    arrays["sensor_eps_clean"].append(response.eps_top[sensors])
                    arrays["load_F"].append(np.pad(case.load_F, (0, 3 - case.K)))
                    arrays["load_xi"].append(np.pad(case.load_xi, (0, 3 - case.K)))
                    arrays["load_mask"].append(np.arange(3) < case.K)
        frame = pd.DataFrame(rows)
        frame.to_parquet(dest / "cases.parquet", index=False)
        np.savez_compressed(dest / "fields.npz", case_id=np.asarray(frame.case_id, dtype=str),
                            field_xi=field_xi, sensor_xi=sensor_xi, **arrays)
        save_run_metadata(dest, cfg, "beam_project.data.generate",
                          {"size": size, "in_domain": n, "ood": int(frame.ood.sum()), "rejections": dict(rejections)})


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate clean beam cases and fields.")
    parser.add_argument("--config")
    parser.add_argument("--size", choices=("pilot", "target"), default="pilot")
    parser.add_argument("--n-cases", type=int, help="Override the in-domain count.")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    out = args.out or Path("data") / args.size
    generate(load_config(args.config), out, args.size, args.n_cases)
    print(out.resolve())


if __name__ == "__main__":
    main()
