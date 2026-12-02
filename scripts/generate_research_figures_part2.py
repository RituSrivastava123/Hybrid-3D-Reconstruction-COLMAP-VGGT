import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs/research_figures"

OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "axes.grid": True,
    "grid.alpha": 0.2,
    "axes.axisbelow": True
})

BLUE = "#35689A"
GREEN = "#27866F"
ORANGE = "#D58B39"

generated = []

def load_csv(path):
    return pd.read_csv(ROOT / "outputs" / path)

def load_json(path):
    return json.loads(
        (ROOT / "outputs" / path).read_text(
            encoding="utf-8-sig"
        )
    )

def save(fig, name):
    fig.tight_layout()

    for ext in ["png", "pdf"]:
        path = OUT / f"{name}.{ext}"
        fig.savefig(path, bbox_inches="tight")
        generated.append(path.name)

    plt.close(fig)
    print("Saved:", name)

def bars(labels, values, ylabel, title, filename):
    fig, ax = plt.subplots(figsize=(8, 4.8))

    ax.bar(labels, values, color=BLUE)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    save(fig, filename)

def grouped(labels, a, b, names, ylabel, title, filename):
    fig, ax = plt.subplots(figsize=(9, 4.8))

    x = np.arange(len(labels))
    width = 0.36

    ax.bar(
        x - width/2, a, width,
        label=names[0], color=BLUE
    )

    ax.bar(
        x + width/2, b, width,
        label=names[1], color=GREEN
    )

    ax.set_xticks(x, labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False)

    save(fig, filename)

geometry = load_csv(
    "geometric_evaluation_stride4/geometric_metrics.csv"
)

geometry["key"] = geometry["method"].str.lower()

print("Available point-cloud methods:")
print(geometry["method"].tolist())

# Identify confidence variants from recorded method names

variants = {}

for p in [25, 50, 75, 90]:

    matches = geometry[
        geometry["key"].str.contains(
            rf"p{p}(?![0-9])", regex=True
        )
    ]

    assert len(matches) == 1, (
        f"Unexpected P{p} method count"
    )

    variants[p] = matches.iloc[0]

# Figure 09: Baseline comparison
# COLMAP excluded because it is the evaluation reference.

baseline = geometry.set_index("key")

baseline_values = [
    baseline.loc["vggt", "fscore_0_08"],
    baseline.loc["fusion_v0", "fscore_0_08"],
    variants[75]["fscore_0_08"]
]

bars(
    ["VGGT", "Fusion V0", "Fusion V1 P75"],
    np.asarray(baseline_values) * 100,
    "COLMAP-reference F-score (%)",
    "Baseline and confidence-guided fusion",
    "fig09_baseline_comparison"
)

# Figure 10: Confidence threshold ablation

fig, ax = plt.subplots(figsize=(7, 4.8))

percentiles = [25, 50, 75, 90]

for metric, label, color in [
    ("precision_0_08", "Precision", BLUE),
    ("recall_0_08", "Recall", ORANGE),
    ("fscore_0_08", "F-score", GREEN)
]:

    ax.plot(
        percentiles,
        [variants[p][metric] * 100
         for p in percentiles],
        marker="o",
        linewidth=2,
        label=label,
        color=color
    )

ax.set_xticks(percentiles)
ax.set_ylim(0, 105)
ax.set_xlabel("Confidence percentile")
ax.set_ylabel("Reference consistency (%)")
ax.set_title("Confidence threshold ablation")
ax.legend(frameon=False)

save(fig, "fig10_confidence_ablation")

# Figure 11: POCO mesh complexity

resolution = pd.DataFrame(
    load_json(
        "poco_meshes_stride4/resolution_evaluation.json"
    )
).sort_values("resolution")

grouped(
    resolution["resolution"].astype(str),
    resolution["vertices"],
    resolution["triangles"],
    ["Vertices", "Triangles"],
    "Mesh element count",
    "POCO resolution and mesh complexity",
    "fig11_poco_resolution_complexity"
)

# Figure 12: POCO connectivity

fig, ax = plt.subplots(figsize=(7, 4.8))

ax.plot(
    resolution["resolution"],
    resolution["largest_component_percentage"],
    marker="o",
    linewidth=2,
    color=BLUE
)

ax.set_xticks(resolution["resolution"])
ax.set_ylim(0, 105)
ax.set_xlabel("POCO resolution")
ax.set_ylabel("Largest component (% of triangles)")
ax.set_title("POCO resolution and mesh connectivity")

save(fig, "fig12_poco_resolution_connectivity")

# Figure 13: Complete Poisson vs POCO comparison

mesh = load_csv(
    "complete_mesh_evaluation_stride4/geometry_metrics.csv"
)

mesh = mesh[mesh["reference"] == "COLMAP"]

order = [
    "colmap", "vggt", "fusion_v0",
    "fusion_v1_p25", "fusion_v1_p50",
    "fusion_v1_p75", "fusion_v1_p90"
]

pivot = mesh.pivot(
    index="method",
    columns="algorithm",
    values="fscore_0_08"
).loc[order]

grouped(
    ["COLMAP", "VGGT", "V0",
     "P25", "P50", "P75", "P90"],
    pivot["Poisson"] * 100,
    pivot["POCO"] * 100,
    ["Poisson", "POCO"],
    "COLMAP-reference F-score (%)",
    "Comparative mesh reconstruction",
    "fig13_complete_mesh_comparison"
)

# Figure 14: RGB equivalence

rgb = load_json(
    "prefilter_equivalence_stride4/"
    "rgb_difference_report.json"
)

identical = (
    rgb["total_vertices"] -
    rgb["different_rgb_vertices"]
)

different = rgb["different_rgb_vertices"]

fig, ax = plt.subplots(figsize=(6.5, 5))

ax.pie(
    [identical, different],
    labels=["Exact RGB match", "One-level difference"],
    colors=[GREEN, ORANGE],
    autopct="%1.2f%%",
    startangle=90,
    wedgeprops={"width": 0.38}
)

ax.set_title("Prefiltered fusion RGB equivalence")

save(fig, "fig14_rgb_equivalence")

# Figure 15: Confidence stability

confidence = pd.DataFrame(
    load_json(
        "full_density_diagnostics/"
        "confidence_density_report.json"
    )
).set_index("stride").loc[[4, 2, 1]]

fig, ax = plt.subplots(figsize=(7, 4.8))

for p, color in [
    (25, BLUE),
    (50, ORANGE),
    (75, GREEN),
    (90, "#775A9E")
]:

    ax.plot(
        ["Stride 4", "Stride 2", "Stride 1"],
        confidence[f"p{p}_cutoff"],
        marker="o",
        linewidth=2,
        label=f"P{p}",
        color=color
    )

ax.set_ylabel("Raw VGGT confidence cutoff")
ax.set_title("Confidence stability across sampling densities")
ax.legend(frameon=False)

save(fig, "fig15_confidence_stability")

print("\n===== SECOND FIGURE BATCH COMPLETED =====")
print("New figures:", len(generated) // 2)
print("New files:", len(generated))
print("Saved:", OUT)
