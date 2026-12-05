"""Sensor identifiability study (plan stage 3) + filtering pilot.

    python -m beam_project.evaluation.identifiability_report --out reports/identifiability

Steps
1. Pilot sample of filtered cases (balanced K) -> rejection statistics and PILOT noise
   scales (global RMS over 12 candidate positions). The final scales are recomputed from
   the training split in stage 4; the pilot ones are only for this analysis.
2. Local identifiability: finite-difference Jacobian of the scaled observations w.r.t.
   (F/F_ref, xi) for every layout S3/S5/S8/S12 x channels w/eps/both -> rank, condition.
3. Global ambiguity: for each case search for a DIFFERENT configuration (K-1, K, K+1
   loads) that reproduces the clean observation; misfit d = ||dy||_2 of the noise-scaled
   channels (d < r means "within 1 sigma at noise level r", e.g. r = 0.01 for 1 % noise).
4. Figures + report.md + hard_cases.json (input for experiment E11 / stage 9) +
   ambiguity_rows.json (all fits).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from beam_project import units  # noqa: E402
from beam_project.config import derive_rng, load_config, save_run_metadata, seed_for  # noqa: E402
from beam_project.data.generate import sample_valid_case  # noqa: E402
from beam_project.data.noise import NoiseScales, compute_noise_scales  # noqa: E402
from beam_project.physics.forward import solve_forward  # noqa: E402
from beam_project.physics.identifiability import find_alternative, jacobian_summary, sensitivity_jacobian  # noqa: E402
from beam_project.physics.sensors import clean_all_candidates, layout_from_config  # noqa: E402
from beam_project.schemas import BeamCase, BeamGeometry, Material  # noqa: E402

ANALYSIS_STREAM = 3  # derive_rng(seed.generator, ANALYSIS_STREAM, ...) - not used by the dataset generator
JAC_LAYOUTS = [(lay, ch) for lay in ("S3", "S5", "S8", "S12") for ch in ("w", "eps", "both")]
AMB_LAYOUTS = [("S3", "both"), ("S8", "w"), ("S8", "eps"), ("S8", "both"), ("S12", "both")]
THRESHOLDS = (0.01, 0.05, 0.10)
# alternative-load lower bound: 'free' = full domain (10 N), 'sig30' = only loads >= 30 N
VARIANTS = {"free": None, "sig30": 30.0}


def case_to_dict(c: BeamCase) -> dict:
    g = c.geometry
    return {"L": g.L, "b": g.b, "h0": g.h0, "h1": g.h1, "h2": g.h2, "material": c.material.name,
            "E": c.material.E, "fy": c.material.fy, "F": c.load_F.tolist(), "xi": c.load_xi.tolist()}


def case_from_dict(d: dict) -> BeamCase:
    g = BeamGeometry(d["L"], d["b"], d["h0"], d["h1"], d["h2"])
    return BeamCase.from_xi(g, Material(d["material"], d["E"], d["fy"]), d["F"], d["xi"])


def _ambiguity_job(args):
    idx, cdict, scales_d, n_starts, seed, cfg = args
    case = case_from_dict(cdict)
    scales = NoiseScales(**scales_d)
    rows = []
    for vi, (variant, F_lo) in enumerate(VARIANTS.items()):
        for li, (lay, ch) in enumerate(AMB_LAYOUTS):
            layout = layout_from_config(cfg, lay, ch)
            for K_alt in (case.K - 1, case.K, case.K + 1):
                if K_alt not in cfg["domain"]["K"] or (F_lo is not None and F_lo >= cfg["domain"]["F"][1]):
                    continue
                alt = find_alternative(case, layout, scales, K_alt, derive_rng(seed, idx, vi, li, K_alt),
                                       n_starts=n_starts, F_lo=F_lo, domain=cfg["domain"])
                rows.append({"case": idx, "K": case.K, "layout": f"{lay}_{ch}", "K_alt": K_alt, "variant": variant,
                             "rms": None if alt is None else alt["rms"],
                             "n_obs": layout.n_channels,
                             "dist": None if alt is None else alt["rms"] * np.sqrt(layout.n_channels),
                             "F_alt": None if alt is None else alt["F"].tolist(),
                             "xi_alt": None if alt is None else alt["xi"].tolist()})
    return rows


def ambiguity_of_count(rows):
    """Count distinct cases with a close fit of different K, over all attempted cases."""
    groups = defaultdict(dict)
    for row in rows:
        group = groups[(row["variant"], row["layout"], row["K"])]
        close = row["K_alt"] != row["K"] and row["dist"] is not None and row["dist"] < 0.01
        group[row["case"]] = group.get(row["case"], False) or close
    return [dict(variant=v, layout=layout, K=k, n=len(cases), close=sum(cases.values()))
            for (v, layout, k), cases in sorted(groups.items())]


def run(cfg: dict, out: Path, n_pilot_per_K: int, n_jac_per_K: int, n_amb_per_K: int, n_starts: int, workers: int):
    out.mkdir(parents=True, exist_ok=True)
    base = seed_for(cfg, "generator")
    rng = derive_rng(base, ANALYSIS_STREAM)

    # ------------------------------------------------------------- 1. pilot
    rej = Counter()
    cases: list[BeamCase] = []
    for K in (1, 2, 3):
        for _ in range(n_pilot_per_K):
            cases.append(sample_valid_case(rng, cfg, K=K, rejections=rej)[0])
    clean = np.array([np.concatenate(clean_all_candidates(c, cfg["sensors"]["candidate_xi"])) for c in cases])
    scales = compute_noise_scales(clean[:, :12], clean[:, 12:], source="pilot")
    scales.save(out / "pilot_noise_scales.json")
    mats = Counter(c.material.name for c in cases)
    pilot = {
        "n_cases": len(cases),
        "rejections": dict(rej),
        "materials_accepted": dict(mats),
        "noise_scales": {"s_w_mm": units.m_to_mm(scales.s_w).item(), "s_eps_microstrain": units.strain_to_microstrain(scales.s_eps).item()},
        "per_position_rms_w_mm": units.m_to_mm(np.sqrt(np.mean(clean[:, :12] ** 2, axis=0))).tolist(),
        "per_position_rms_eps_microstrain": units.strain_to_microstrain(np.sqrt(np.mean(clean[:, 12:] ** 2, axis=0))).tolist(),
        "geometry_stats": {k: [float(np.min(v)), float(np.median(v)), float(np.max(v))] for k, v in {
            "L": [c.geometry.L for c in cases], "b": [c.geometry.b for c in cases],
            "h_max": [c.geometry.h_max for c in cases], "h_min": [c.geometry.h_min for c in cases]}.items()},
        "sigma_max_not_at_clamp_fraction": float(np.mean([solve_forward(c).sigma_max_x > 0 for c in cases])),
    }

    # ------------------------------------------------------------- 2. Jacobian
    by_K = {K: [c for c in cases if c.K == K][:n_jac_per_K] for K in (1, 2, 3)}
    jac = defaultdict(list)
    for K, cs in by_K.items():
        for c in cs:
            for lay, ch in JAC_LAYOUTS:
                s = jacobian_summary(sensitivity_jacobian(c, layout_from_config(cfg, lay, ch), scales))
                jac[(lay, ch, K)].append(s)
    jac_table = []
    for (lay, ch, K), ss in jac.items():
        conds = [s["cond"] for s in ss if s["full_rank"]]
        jac_table.append({
            "layout": lay, "channels": ch, "K": K, "n_obs": ss[0]["n_obs"], "n_params": 2 * K,
            "full_rank_frac": float(np.mean([s["full_rank"] for s in ss])),
            "median_rank": float(np.median([s["rank"] for s in ss])),
            "median_log10_cond": float(np.median(np.log10(conds))) if conds else None,
            "p90_log10_cond": float(np.percentile(np.log10(conds), 90)) if conds else None,
            "median_sigma_min": float(np.median([s["sigma_min"] for s in ss])),
        })

    # ------------------------------------------------------------- 3. ambiguity
    amb_cases = [c for K in (1, 2, 3) for c in [x for x in cases if x.K == K][:n_amb_per_K]]
    jobs = [(i, case_to_dict(c), {"s_w": scales.s_w, "s_eps": scales.s_eps, "source": "pilot"}, n_starts, base + 17, cfg)
            for i, c in enumerate(amb_cases)]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            rows = [r for rr in ex.map(_ambiguity_job, jobs) for r in rr]
    else:
        rows = [r for j in jobs for r in _ambiguity_job(j)]
    with open(out / "ambiguity_rows.json", "w", encoding="utf-8") as f:
        json.dump(rows, f)
    # minimal misfit of ANY different configuration per (case, layout, variant)
    best = {}
    for r in rows:
        key = (r["case"], r["layout"], r["variant"])
        if r["dist"] is not None and (key not in best or r["dist"] < best[key]["dist"]):
            best[key] = r
    amb_table = []
    for variant in VARIANTS:
        for lay, ch in AMB_LAYOUTS:
            name = f"{lay}_{ch}"
            for K in (1, 2, 3):
                for K_alt in (K - 1, K, K + 1):
                    sel = [r for r in rows if r["layout"] == name and r["K"] == K and r["K_alt"] == K_alt
                           and r["variant"] == variant and r["dist"] is not None]
                    if not sel:
                        continue
                    rr = np.array([r["dist"] for r in sel])
                    amb_table.append({"variant": variant, "layout": name, "K": K, "K_alt": K_alt, "n": len(rr),
                                      "median_dist": float(np.median(rr)),
                                      "median_min_F_alt": float(np.median([min(r["F_alt"]) for r in sel])),
                                      **{f"frac_below_{t}": float(np.mean(rr < t)) for t in THRESHOLDS}})
    any_table = []
    for variant in VARIANTS:
        for lay, ch in AMB_LAYOUTS:
            name = f"{lay}_{ch}"
            for K in (1, 2, 3):
                rr = [b["dist"] for (ci, ln, v), b in best.items() if ln == name and v == variant and b["K"] == K]
                if rr:
                    any_table.append({"variant": variant, "layout": name, "K": K, "n": len(rr),
                                      "median_dist": float(np.median(rr)),
                                      **{f"frac_below_{t}": float(np.mean(np.array(rr) < t)) for t in THRESHOLDS}})
    hard = []
    for (ci, ln, v), b in sorted(best.items()):
        if ln == "S8_both" and b["dist"] < 0.01:
            hard.append({"variant": v, "true": case_to_dict(amb_cases[ci]),
                         "alternative": {"K": b["K_alt"], "F": b["F_alt"], "xi": b["xi_alt"]},
                         "dist_noise_units": b["dist"], "rms_noise_units": b["rms"], "layout": ln})
    with open(out / "hard_cases.json", "w", encoding="utf-8") as f:
        json.dump(hard, f, indent=2)

    # ------------------------------------------------------------- 4. figures
    _figures(out, jac_table, any_table, hard, scales, cfg)
    summary = {"pilot": pilot, "noise_scales_pilot": {"s_w": scales.s_w, "s_eps": scales.s_eps},
               "jacobian": jac_table, "ambiguity_by_K_alt": amb_table, "ambiguity_any": any_table,
               "n_hard_cases_S8_both_below_1pct": {v: sum(h["variant"] == v for h in hard) for v in VARIANTS},
               "n_ambiguity_cases": len(amb_cases), "ambiguity_different_K": ambiguity_of_count(rows)}
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    _markdown(out / "report.md", summary)
    return summary


def _figures(out, jac_table, any_table, hard, scales, cfg):
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.4))
    names = [f"{lay}_{ch}" for lay, ch in JAC_LAYOUTS]
    for K, mk in zip((1, 2, 3), "os^"):
        fr = [next(r["full_rank_frac"] for r in jac_table if f"{r['layout']}_{r['channels']}" == n and r["K"] == K) for n in names]
        axes[0].plot(range(len(names)), fr, mk + "-", label=f"K={K}")
        lc = [next(r["median_log10_cond"] for r in jac_table if f"{r['layout']}_{r['channels']}" == n and r["K"] == K) for n in names]
        axes[1].plot(range(len(names)), [np.nan if v is None else v for v in lc], mk + "-", label=f"K={K}")
    for ax, t in zip(axes[:2], ("fraction with full-rank Jacobian", "median log10 cond (full-rank cases)")):
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=70, fontsize=8)
        ax.set_title(t)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    lays = [f"{lay}_{ch}" for lay, ch in AMB_LAYOUTS]
    width = 0.25
    for ax, variant in zip(axes[2:], VARIANTS):
        for j, K in enumerate((1, 2, 3)):
            vals = [next((r["frac_below_0.01"] for r in any_table
                          if r["layout"] == n and r["K"] == K and r["variant"] == variant), np.nan) for n in lays]
            ax.bar(np.arange(len(lays)) + (j - 1) * width, vals, width, label=f"K={K}")
        ax.set_xticks(range(len(lays)))
        ax.set_xticklabels(lays, rotation=30, fontsize=8)
        ax.set_title(f"[{variant}: alt. loads >= {max(cfg['domain']['F'][0], VARIANTS[variant] or 0):g} N]\nfraction with a different config. "
                     "within 1 sigma\nat 1 % noise (||dy|| < 0.01)", fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out / "identifiability.png", dpi=120)
    plt.close(fig)

    pool = [h for h in hard if h["variant"] == "sig30"] or hard
    if pool:  # E11-style example: two different load configurations, nearly identical sensors
        h = min(pool, key=lambda d: d["dist_noise_units"])
        true = case_from_dict(h["true"])
        alt = true.with_loads(h["alternative"]["F"], h["alternative"]["xi"])
        rt, ra = solve_forward(true), solve_forward(alt)
        lay = layout_from_config(cfg, "S8", "both")
        fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
        L_mm = units.m_to_mm(true.geometry.L)
        for c, col, lab in ((true, "C3", "true"), (alt, "C0", "alternative")):
            for f, s in zip(c.load_F, c.load_xi):
                axes[0].annotate("", xy=(s * L_mm, 0), xytext=(s * L_mm, f), arrowprops=dict(arrowstyle="-|>", color=col, lw=2))
            axes[0].plot([], [], color=col, lw=2, label=f"{lab}: K={c.K}, F={np.round(c.load_F, 1).tolist()} N")
        axes[0].set_ylim(0, 270)
        axes[0].invert_yaxis()
        axes[0].set_ylabel("F [N]")
        axes[0].legend(fontsize=8)
        for ax, key, conv, yl in ((axes[1], "w", units.m_to_mm, "w [mm]"), (axes[2], "eps_top", units.strain_to_microstrain, "ε_top [µε]")):
            ax.plot(units.m_to_mm(rt.x), conv(getattr(rt, key)), "C3-", label="true")
            ax.plot(units.m_to_mm(ra.x), conv(getattr(ra, key)), "C0--", label="alternative")
            xs = lay.xi * L_mm
            ax.plot(xs[lay.has_w], conv(np.interp(xs[lay.has_w], units.m_to_mm(rt.x), getattr(rt, key)))[: lay.has_w.sum()],
                    "k|", ms=14, label="S8 sensors")
            ax.set_ylabel(yl)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        axes[2].set_xlabel("x [mm]")
        fig.suptitle(f"Ambiguity example (S8, both channels): misfit ||Δy|| = {h['dist_noise_units']:.4f} (scaled units) "
                     f"(s_w={units.m_to_mm(scales.s_w):.3f} mm, s_eps={units.strain_to_microstrain(scales.s_eps):.1f} µε)",
                     fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "ambiguity_example.png", dpi=120)
        plt.close(fig)


def _fmt(v, f="{:.2f}"):
    return "–" if v is None else f.format(v)


def _markdown(path: Path, s: dict):
    p = s["pilot"]
    L = ["# Sensor identifiability report (stage 3)", "",
         "Generated by `python -m beam_project.evaluation.identifiability_report`. Misfit measure: "
         "d = ||y_alt - y_true||_2 over the active channels, each channel scaled by its global noise scale "
         "(s_w or s_eps). With noise level r every scaled channel has std r, so d is the Mahalanobis distance "
         "in units of r: an alternative with d < r is statistically indistinguishable at noise level r "
         "(less than 1 sigma apart). The fit is a multi-start local search, so the reported ambiguity "
         "fractions are LOWER bounds.", "",
         "## 1. Filtering pilot", "",
         f"Accepted cases: {p['n_cases']} (balanced K). Rejection counts (one count per failed draw/reason): "
         + ", ".join(f"{k}: {v}" for k, v in sorted(p["rejections"].items())) + ".", "",
         f"Accepted by material: {p['materials_accepted']}. max|σ| lies away from the clamp in "
         f"{100 * p['sigma_max_not_at_clamp_fraction']:.1f} % of accepted cases.", "",
         f"Pilot noise scales (global RMS over 12 positions): s_w = {p['noise_scales']['s_w_mm']:.4f} mm, "
         f"s_eps = {p['noise_scales']['s_eps_microstrain']:.2f} µε. Per-position RMS of w [mm]: "
         + ", ".join(f"{v:.3f}" for v in p["per_position_rms_w_mm"]) + "; of ε [µε]: "
         + ", ".join(f"{v:.1f}" for v in p["per_position_rms_eps_microstrain"]) + ".", "",
         "Note: with a GLOBAL scale the relative noise is large near the clamp (w is tiny there) and "
         "small at the tip. This is the plan's definition and is kept.", "",
         "## 2. Local identifiability (Jacobian of scaled observations w.r.t. F/250 N and ξ)", "",
         "| layout | channels | K | n_obs | n_par | full-rank frac. | median rank | median log10 cond | P90 log10 cond |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(s["jacobian"], key=lambda r: (["S3", "S5", "S8", "S12"].index(r["layout"]), r["channels"], r["K"])):
        L.append(f"| {r['layout']} | {r['channels']} | {r['K']} | {r['n_obs']} | {r['n_params']} | {r['full_rank_frac']:.2f} | "
                 f"{r['median_rank']:.0f} | {_fmt(r['median_log10_cond'])} | {_fmt(r['p90_log10_cond'])} |")
    L += ["", "![identifiability](identifiability.png)", "",
          "## 3. Global ambiguity: best DIFFERENT configuration (K' ∈ {K-1, K, K+1})", "",
          f"{s['n_ambiguity_cases']} clean cases; multi-start bounded least squares inside the load domain. "
          "'Different' = other K, or same K with some |Δξ| > 0.05 or |ΔF| > 15 N. Two variants: "
          "**free** = alternative loads anywhere in the configured domain; **sig30** also requires F ≥ 30 N. "
          "These fractions include alternatives with the same K. They do not measure classification accuracy.", ""]
    for variant in VARIANTS:
        L += [f"### Any K' — variant `{variant}`", "",
              "| layout | K | n | median d | frac d < 0.01 | frac d < 0.05 | frac d < 0.10 |", "|---|---|---|---|---|---|---|"]
        for r in s["ambiguity_any"]:
            if r["variant"] == variant:
                L.append(f"| {r['layout']} | {r['K']} | {r['n']} | {r['median_dist']:.4f} | {r['frac_below_0.01']:.2f} | "
                         f"{r['frac_below_0.05']:.2f} | {r['frac_below_0.1']:.2f} |")
        L.append("")
    L += ["### Different load count at 1% noise (S8, both channels)", "",
          "| variant | true K | different K within threshold | cases examined |",
          "|---|---:|---:|---:|"]
    for r in s["ambiguity_different_K"]:
        if r["layout"] == "S8_both":
            L.append(f"| {r['variant']} | {r['K']} | {r['close']} | {r['n']} |")
    L += ["", "### Split by alternative K'", "",
          "In this table n counts the fits that yielded a different configuration. Fractions are conditional on finding one.", "",
          "| variant | layout | K | K' | n | median d | median min F' [N] | frac d < 0.01 | frac d < 0.05 | frac d < 0.10 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in s["ambiguity_by_K_alt"]:
        L.append(f"| {r['variant']} | {r['layout']} | {r['K']} | {r['K_alt']} | {r['n']} | {r['median_dist']:.4f} | "
                 f"{r['median_min_F_alt']:.1f} | {r['frac_below_0.01']:.2f} | {r['frac_below_0.05']:.2f} | {r['frac_below_0.1']:.2f} |")
    L += ["", f"Hard cases for the base layout S8_both with d < 0.01: {s['n_hard_cases_S8_both_below_1pct']} "
          "(stored in `hard_cases.json` with the variant -> use in E11 and stage 9).", "",
          "![ambiguity example](ambiguity_example.png)", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="reports/identifiability")
    ap.add_argument("--n-pilot-per-k", type=int, default=300)
    ap.add_argument("--n-jac-per-k", type=int, default=60)
    ap.add_argument("--n-amb-per-k", type=int, default=20)
    ap.add_argument("--n-starts", type=int, default=6)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    out = Path(a.out)
    s = run(cfg, out, a.n_pilot_per_k, a.n_jac_per_k, a.n_amb_per_k, a.n_starts, a.workers)
    save_run_metadata(out, cfg, "beam_project.evaluation.identifiability_report", extra=vars(a))
    print(json.dumps({"pilot": s["pilot"]["rejections"], "hard_S8": s["n_hard_cases_S8_both_below_1pct"]}, indent=2))


if __name__ == "__main__":
    main()
