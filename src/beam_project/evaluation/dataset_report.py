"""Report distributions after filtering, by split, from the generated stage-4 data."""

import json

from beam_project.visualization.plots import plot_dataset_distributions

from beam_project.units import m_to_mm, strain_to_microstrain


def write_report(dest, frame, generator, scales):
    lines = ["# Zbiór syntetyczny belek", "",
             "Jedna geometria z przypisanym materiałem ma kilka konfiguracji obciążenia. "
             "Każda geometria należy w całości do jednego podzbioru.", "",
             "| Podzbiór | Geometrie | Przypadki | K=1 / 2 / 3 | Materiały (liczby przypadków) | Zakres h₂ [mm] |",
             "|---|---:|---:|---|---|---|"]
    summary = {}
    for name in ("train", "val", "test", "ood"):
        part = frame[frame.split == name]
        counts = part.K.value_counts().reindex([1, 2, 3], fill_value=0)
        mats = part.material.value_counts().to_dict()
        h2 = m_to_mm(part.h2)
        summary[name] = dict(n_cases=len(part), geometries=part.geometry_id.nunique(), K=counts.tolist(),
                             materials=mats, h2_mm=[h2.min(), h2.max()])
        lines.append(f"| {name} | {part.geometry_id.nunique()} | {len(part)} | "
                     + " / ".join(map(str, counts)) + " | " + ", ".join(f"{k} {v}" for k, v in mats.items())
                     + f" | {h2.min():.2f}–{h2.max():.2f} |")
    plot_dataset_distributions(frame).savefig(dest / "distributions.png", dpi=125)
    lines += ["", "![Rozkłady zbioru treningowego i OOD](distributions.png)", "",
              f"Globalne RMS czystych odczytów z {scales.n_cases} przypadków treningowych wynosi "
              f"{m_to_mm(scales.s_w):.4f} mm dla ugięć i {strain_to_microstrain(scales.s_eps):.2f} µε dla odkształceń.",
              "", "Liczby odrzuceń według przyczyny (jedna próba może naruszać kilka filtrów): "
              + ", ".join(f"{k} = {v}" for k, v in sorted(generator["rejections"].items())) + ".", ""]
    (dest / "report.md").write_text("\n".join(lines), "utf-8")
    (dest / "summary.json").write_text(json.dumps(summary, indent=2), "utf-8")
