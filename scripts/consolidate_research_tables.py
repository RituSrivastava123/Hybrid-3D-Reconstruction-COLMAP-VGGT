import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs/research_tables"

assert not OUT.exists(), "Output directory already exists"

OUT.mkdir(parents=True)

tables = []

def load_csv(path):
    return pd.read_csv(ROOT / "outputs" / path)

def load_json(path):
    return json.loads(
        (ROOT / "outputs" / path).read_text(
            encoding="utf-8-sig"
        )
    )

def save_table(df, name, title):

    df.to_csv(
        OUT / f"{name}.csv",
        index=False
    )

    display = df.copy()

    for col in display.select_dtypes(
        include=["float"]
    ).columns:
        display[col] = display[col].map(
            lambda x: f"{x:.6f}"
        )

    headers = list(display.columns)

    lines = [
        f"## {title}",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |"
    ]

    for row in display.itertuples(
        index=False, name=None
    ):
        lines.append(
            "| " + " | ".join(map(str, row)) + " |"
        )

    text = "\n".join(lines)

    (OUT / f"{name}.md").write_text(
        text, encoding="utf-8"
    )

    tables.append({
        "name": name,
        "title": title,
        "rows": len(df),
        "markdown": text
    })

    print("Saved:", name, "| Rows:", len(df))


# TABLE 01: Point-cloud baseline comparison

geometry = load_csv(
    "geometric_evaluation_stride4/geometric_metrics.csv"
)

cols = [
    "method",
    "num_points",
    "chamfer_l1_sum",
    "point_to_reference_rmse",
    "precision_0_08",
    "recall_0_08",
    "fscore_0_08"
]

baseline = geometry[
    geometry["method"].str.lower() != "colmap"
]

save_table(
    baseline[cols],
    "table01_point_cloud_comparison",
    "Point-cloud consistency against COLMAP"
)


# TABLE 02: Confidence threshold ablation

confidence = geometry[
    geometry["method"].str.contains(
        r"p(?:25|50|75|90)(?![0-9])",
        case=False,
        regex=True
    )
]

assert len(confidence) == 4

save_table(
    confidence[cols],
    "table02_confidence_ablation",
    "Confidence percentile ablation"
)


# TABLE 03: POCO resolution ablation

resolution = pd.DataFrame(
    load_json(
        "poco_meshes_stride4/resolution_evaluation.json"
    )
)

save_table(
    resolution[[
        "resolution",
        "vertices",
        "triangles",
        "connected_components",
        "largest_component_percentage",
        "surface_area",
        "watertight"
    ]],
    "table03_poco_resolution",
    "POCO resolution ablation"
)


# TABLE 04: Complete mesh comparison

mesh = load_csv(
    "complete_mesh_evaluation_stride4/geometry_metrics.csv"
)

save_table(
    mesh[mesh["reference"] == "COLMAP"][
        [
            "method",
            "algorithm",
            "chamfer_l1",
            "rmse",
            "precision_0_08",
            "recall_0_08",
            "fscore_0_08"
        ]
    ],
    "table04_mesh_comparison",
    "Poisson and POCO mesh comparison"
)


# TABLE 05: Point-cloud density ablation

density = load_csv(
    "full_density_evaluation/density_comparison.csv"
)

save_table(
    density[[
        "method",
        "points",
        "chamfer_l1",
        "rmse",
        "fscore_0_04",
        "fscore_0_08",
        "fscore_0_1",
        "fscore_0_2"
    ]],
    "table05_density_ablation",
    "Point-cloud sampling density ablation"
)


# TABLE 06: Connected-component cleaning

cleaning = load_csv(
    "post_cleaning_evaluation_stride4/cleaning_metrics.csv"
)

metric_cols = [
    "method",
    "reference",
    "vertices",
    "triangles",
    "chamfer_l1",
    "rmse",
    "precision_0_08",
    "recall_0_08",
    "fscore_0_08"
]

save_table(
    cleaning[metric_cols],
    "table06_mesh_cleaning",
    "Connected-component mesh cleaning"
)


# TABLE 07: Full-density surface refinement

refinement = load_csv(
    "point_supported_refinement_evaluation/"
    "refinement_metrics.csv"
)

save_table(
    refinement[metric_cols],
    "table07_surface_refinement",
    "Point-supported surface refinement"
)


# TABLE 08: Comparative surface refinement

comparative = load_csv(
    "comparative_surface_refinement_evaluation_stride4/"
    "refinement_metrics.csv"
)

save_table(
    comparative[["algorithm"] + metric_cols],
    "table08_comparative_refinement",
    "Comparative Poisson and POCO refinement"
)


# TABLE 09: RGB and geometric equivalence

equivalence = load_json(
    "prefilter_equivalence_stride4/equivalence_report.json"
)

rgb = load_json(
    "prefilter_equivalence_stride4/rgb_difference_report.json"
)

records = []

for group, report in [
    ("Geometry", equivalence),
    ("RGB", rgb)
]:
    for key, value in report.items():
        records.append({
            "category": group,
            "metric": key,
            "value": value
        })

save_table(
    pd.DataFrame(records),
    "table09_equivalence",
    "Memory-efficient fusion equivalence"
)


# TABLE 10: Current selected mesh candidates

candidates = comparative[
    comparative["method"] == "d08"
].copy()

candidates["density"] = "stride4"

full = refinement[
    refinement["method"] == "d08"
].copy()

full["algorithm"] = "poisson"
full["density"] = "stride1"

selected = pd.concat(
    [candidates, full],
    ignore_index=True
)

save_table(
    selected[
        ["density", "algorithm"] + metric_cols
    ],
    "table10_current_candidates",
    "Provisional optimized reconstruction candidates"
)


# Combined research tables document

header = """# Major Project Experimental Results

## Evaluation limitations

- Dataset: Gerrard Hall.
- Distances are in COLMAP coordinate units.
- F-scores are reference-consistency metrics.
- COLMAP and fused input clouds are not independent ground truth.
- Higher-density POCO experiments remain pending.
- Final reconstruction selection remains provisional.

"""

combined = header + "\n\n".join(
    t["markdown"] for t in tables
)

(OUT / "all_research_tables.md").write_text(
    combined, encoding="utf-8"
)

manifest = [
    {k: v for k, v in t.items() if k != "markdown"}
    for t in tables
]

(OUT / "table_manifest.json").write_text(
    json.dumps(manifest, indent=2)
)

assert len(tables) == 10

print("\nRESEARCH TABLE CONSOLIDATION: COMPLETED")
print("Tables:", len(tables))
print("Saved:", OUT)
