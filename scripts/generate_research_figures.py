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
    "figure.dpi": 150,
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

def load(path):
    return pd.read_csv(ROOT / "outputs" / path)

def save(fig, name):
    fig.tight_layout()

    for ext in ["png", "pdf"]:
        path = OUT / f"{name}.{ext}"
        fig.savefig(path, bbox_inches="tight")
        generated.append(path.name)

    plt.close(fig)
    print("Saved:", name)

def bars(labels, values, ylabel, title, name):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(labels, values, color=BLUE)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    save(fig, name)

def grouped(labels, a, b, names, ylabel, title, filename):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(len(labels))
    width = 0.36

    ax.bar(x - width/2, a, width,
           label=names[0], color=BLUE)

    ax.bar(x + width/2, b, width,
           label=names[1], color=GREEN)

    ax.set_xticks(x, labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False)

    save(fig, filename)

# Figure 01: Point-cloud density comparison

density = load(
    "full_density_evaluation/density_comparison.csv"
).set_index("method").loc[
    ["stride4", "stride2", "stride1"]
]

labels = ["Stride 4", "Stride 2", "Stride 1"]

bars(
    labels,
    density["chamfer_l1"],
    "Chamfer-L1 (COLMAP units)",
    "Point-cloud density ablation",
    "fig01_density_chamfer"
)

# Figure 02: Multi-threshold F-score

fig, ax = plt.subplots(figsize=(7, 4.8))

thresholds = [0.04, 0.08, 0.10, 0.20]

columns = [
    "fscore_0_04",
    "fscore_0_08",
    "fscore_0_1",
    "fscore_0_2"
]

for method, label, color in zip(
    density.index,
    labels,
    [BLUE, GREEN, ORANGE]
):
    ax.plot(
        thresholds,
        density.loc[method, columns].to_numpy(
            dtype=float
        ) * 100,
        marker="o",
        linewidth=2,
        label=label,
        color=color
    )

ax.set_xlabel("Distance threshold (COLMAP units)")
ax.set_ylabel("F-score (%)")
ax.set_title("Reference consistency across thresholds")
ax.legend(frameon=False)

save(fig, "fig02_density_fscore_thresholds")

# Figure 03: Poisson density ablation

poisson = load(
    "poisson_three_density_evaluation/comparison.csv"
).set_index("stride").loc[[4, 2, 1]]

bars(
    labels,
    poisson["fscore_0_08"] * 100,
    "COLMAP-reference F-score (%)",
    "Poisson reconstruction density ablation",
    "fig03_poisson_density"
)

# Figure 04: Connected-component cleaning

cleaning = load(
    "mesh_cleaning_p75_stride4/cleaning_summary.csv"
)

grouped(
    cleaning["experiment"].str.upper(),
    cleaning["surface_area_retained_pct"],
    100 - cleaning["triangles_removed_pct"],
    ["Surface area", "Triangles"],
    "Retained percentage (%)",
    "Connected-component mesh cleaning",
    "fig04_mesh_cleaning"
)

# Figure 05: Point-supported refinement

refinement = load(
    "point_supported_refinement/refinement_summary.csv"
)

grouped(
    refinement["experiment"].str.upper(),
    refinement["surface_area_retained_pct"],
    100 - refinement["triangles_removed_pct"],
    ["Surface area", "Triangles"],
    "Retained percentage (%)",
    "Point-supported surface refinement",
    "fig05_surface_refinement"
)

# Figure 06: Refinement Chamfer comparison

metrics = load(
    "point_supported_refinement_evaluation/"
    "refinement_metrics.csv"
)

order = ["original", "d08", "d12", "d16", "d20"]

pivot = metrics.pivot(
    index="method",
    columns="reference",
    values="chamfer_l1"
).loc[order]

grouped(
    [x.upper() for x in order],
    pivot["COLMAP"],
    pivot["Fusion_P75"],
    ["COLMAP reference", "Fused input"],
    "Chamfer-L1 (COLMAP units)",
    "Geometric consistency after refinement",
    "fig06_refinement_chamfer"
)

# Figure 07: Poisson vs POCO refinement

comparative = load(
    "comparative_surface_refinement_evaluation_stride4/"
    "refinement_metrics.csv"
)

subset = comparative[
    comparative["reference"] == "COLMAP"
]

pivot = subset.pivot(
    index="method",
    columns="algorithm",
    values="fscore_0_08"
).loc[order]

grouped(
    [x.upper() for x in order],
    pivot["poisson"] * 100,
    pivot["poco"] * 100,
    ["Poisson", "POCO"],
    "COLMAP-reference F-score (%)",
    "Comparative surface refinement",
    "fig07_poisson_vs_poco"
)

# Figure 08: Point-count reduction

import json

report = json.loads(
    (ROOT / "outputs/full_density_diagnostics/"
     "confidence_density_report.json").read_text()
)

raw = {
    item["stride"]: item["total_points"]
    for item in report
}

fig, ax = plt.subplots(figsize=(8, 4.8))

x = np.arange(3)
width = 0.36

ax.bar(
    x - width/2,
    [raw[s] for s in [4, 2, 1]],
    width,
    label="Raw VGGT points",
    color=BLUE
)

ax.bar(
    x + width/2,
    density["points"],
    width,
    label="Fused points",
    color=GREEN
)

ax.set_yscale("log")
ax.set_xticks(x, labels)
ax.set_ylabel("Point count (log scale)")
ax.set_title("Confidence-guided point-count reduction")
ax.legend(frameon=False)

save(fig, "fig08_point_count_reduction")

print("\n===== RESEARCH FIGURES COMPLETED =====")
print("Figures:", len(generated) // 2)
print("Files generated:", len(generated))
print("Saved:", OUT)
