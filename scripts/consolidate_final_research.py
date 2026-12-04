
"""Consolidate verified major project research evidence."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "outputs"
OUT = SOURCE / "final_research"

COUNTS = [5, 10, 20, 30, 50, 75]

tables = []
figures = []


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_table(df, name, title, source):

    assert not df.empty, name

    csv_path = OUT / "tables" / f"{name}.csv"
    md_path = OUT / "tables" / f"{name}.md"

    df.to_csv(csv_path, index=False)

    display = df.copy()

    for col in display.select_dtypes(
        include=["float"]
    ).columns:
        display[col] = display[col].map(
            lambda x: f"{x:.6f}"
        )

    def cell(value):
        return str(value).replace("|", r"\|").replace("\n", " ")

    headers = list(display.columns)

    lines = [
        f"## {title}",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(
            ["---"] * len(headers)
        ) + " |"
    ]

    for row in display.itertuples(
        index=False, name=None
    ):
        lines.append(
            "| " + " | ".join(
                cell(v) for v in row
            ) + " |"
        )

    text = "\n".join(lines)

    md_path.write_text(text, encoding="utf-8")

    tables.append({
        "name": name,
        "title": title,
        "rows": len(df),
        "source": source,
        "markdown": text
    })

    print("TABLE:", name, "| Rows:", len(df))


def load_csv(path, expected_rows=None):

    file = SOURCE / path

    assert file.is_file(), file

    df = pd.read_csv(file)

    if expected_rows is not None:
        assert len(df) == expected_rows, path

    return df


def copy_original_tables():

    folder = SOURCE / "research_tables"

    files = sorted(folder.glob("table*.csv"))

    assert len(files) == 10

    for path in files:

        md = path.with_suffix(".md")

        assert md.is_file()

        shutil.copy2(path, OUT / "tables" / path.name)
        shutil.copy2(md, OUT / "tables" / md.name)

        df = pd.read_csv(path)
        text = md.read_text(encoding="utf-8")

        tables.append({
            "name": path.stem,
            "title": text.splitlines()[0].lstrip("# "),
            "rows": len(df),
            "source": str(path.relative_to(SOURCE)),
            "markdown": text
        })

        print("PRESERVED:", path.name)


def main():

    assert not OUT.exists(), OUT

    OUT.mkdir(parents=True)

    for folder in ["tables", "figures", "metadata"]:
        (OUT / folder).mkdir()

    copy_original_tables()

    # Higher-density POCO evidence:
    # Discover candidate metrics without guessing their schema.

    poco_files = [
        p for p in SOURCE.rglob("*.csv")
        if "poco" in str(p.relative_to(SOURCE)).lower()
        and "density" in str(p.relative_to(SOURCE)).lower()
        and OUT not in p.parents
        and "research_tables" not in p.parts
    ]

    poco_inventory = []

    for path in sorted(poco_files):

        df = pd.read_csv(path)

        poco_inventory.append({
            "source": path.relative_to(SOURCE).as_posix(),
            "rows": len(df),
            "columns": list(df.columns)
        })

        target = (
            OUT / "metadata" / "poco_evidence"
            / path.relative_to(SOURCE)
        )

        target.parent.mkdir(parents=True, exist_ok=True)

        shutil.copy2(path, target)

    # TABLE 12: CPU scalability

    path = "vggt_cpu_scalability/cpu_scalability_metrics.csv"

    cpu = load_csv(path, 6)

    assert sorted(cpu["image_count"].tolist()) == COUNTS

    save_table(
        cpu[[
            "image_count",
            "raw_points",
            "runtime_seconds",
            "reported_memory_gib",
            "average_cpu_cores",
            "mean_confidence",
            "npz_size_mib"
        ]],
        "table12_cpu_scalability",
        "VGGT CPU computational scalability",
        path
    )

    # TABLE 13: Confidence distributions

    confidence_rows = []

    for n in COUNTS:

        scene = (
            "gerrard_hall_50_real"
            if n == 50
            else f"gerrard_hall_cpu{n}"
        )

        path = (
            SOURCE / "vggt_cpu_experiments"
            / "test_scenes" / scene
            / "vggt_output_real.npz"
        )

        with np.load(path, allow_pickle=False) as data:

            conf = data["world_points_conf"]

            assert conf.shape == (n, 518, 518)
            assert np.isfinite(conf).all()

            p25, p50, p75, p90 = np.percentile(
                conf, [25, 50, 75, 90]
            )

            confidence_rows.append({
                "image_count": n,
                "raw_points": conf.size,
                "minimum": float(conf.min()),
                "maximum": float(conf.max()),
                "mean": float(conf.mean()),
                "p25": float(p25),
                "p50": float(p50),
                "p75": float(p75),
                "p90": float(p90)
            })

            del conf

    save_table(
        pd.DataFrame(confidence_rows),
        "table13_confidence_distribution",
        "Empirical VGGT confidence distributions",
        "Verified VGGT NPZ confidence arrays"
    )

    # TABLE 14: Camera alignment

    path = (
        "vggt_image_count_alignment/"
        "image_count_alignment_metrics.csv"
    )

    alignment = load_csv(path, 6)

    save_table(
        alignment[[
            "image_count",
            "matched_cameras",
            "inliers",
            "inlier_ratio",
            "scale",
            "position_rmse_all",
            "position_rmse_inliers",
            "rotation_rmse_all_deg",
            "validation_passed"
        ]],
        "table14_camera_alignment",
        "Image-count camera alignment",
        path
    )

    # TABLE 15: Geometric comparison

    path = (
        "vggt_image_count_geometry/"
        "image_count_geometry_metrics.csv"
    )

    geometry = load_csv(path, 12)

    metric_cols = [
        "points",
        "chamfer_l1",
        "rmse",
        "precision_0_08",
        "recall_0_08",
        "fscore_0_08"
    ]

    save_table(
        geometry[["image_count", "method"] + metric_cols],
        "table15_image_count_geometry",
        "Full-reference point-cloud comparison",
        path
    )

    # TABLE 16: Fusion contributions

    contributions = []

    for n in COUNTS:

        path = (
            SOURCE / "vggt_image_count_geometry"
            / f"cpu{n}" / "fusion_report.json"
        )

        r = json.loads(path.read_text())

        c = r["colmap_retained_in_voxels"]
        v = r["vggt_retained_in_voxels"]
        total = r["final_fused_points"]

        assert c + v == total

        contributions.append({
            "image_count": n,
            "colmap_points": c,
            "vggt_points": v,
            "fused_points": total,
            "neural_fraction": v / total,
            "gap_candidates":
                r["gap_filling_points_added"],
            "support_candidates":
                r["support_points_added"]
        })

    save_table(
        pd.DataFrame(contributions),
        "table16_fusion_contributions",
        "COLMAP and VGGT fusion contributions",
        "Six image-count fusion reports"
    )

    # TABLE 17: Observation coverage

    path = (
        "restricted_input_fusion/"
        "fusion_contribution_summary.csv"
    )

    restricted = load_csv(path, 6)

    observation = restricted[[
        "image_count",
        "multi_view_input_points",
        "single_view_points",
        "heldout_points"
    ]].copy()

    totals = (
        observation["multi_view_input_points"]
        + observation["single_view_points"]
        + observation["heldout_points"]
    )

    assert (totals == 43188).all()

    observation["multi_view_coverage"] = (
        observation["multi_view_input_points"]
        / totals
    )

    save_table(
        observation,
        "table17_observation_coverage",
        "COLMAP observation-track coverage",
        path
    )

    # TABLE 18: Restricted geometry

    path = (
        "restricted_input_fusion/"
        "restricted_geometry_metrics.csv"
    )

    restricted_geometry = load_csv(path, 36)

    save_table(
        restricted_geometry[[
            "image_count",
            "method",
            "reference",
            "reference_points"
        ] + metric_cols],
        "table18_restricted_geometry",
        "Observation-track-restricted geometry evaluation",
        path
    )

    # TABLE 19: Held-out coverage

    path = (
        "restricted_input_fusion/"
        "heldout_coverage_metrics.csv"
    )

    coverage = load_csv(path, 24)

    save_table(
        coverage,
        "table19_heldout_coverage",
        "Held-out neural gap-filling coverage",
        path
    )

    # TABLE 20: Poisson reconstruction

    path = "image_count_poisson/poisson_mesh_metrics.csv"

    poisson = load_csv(path, 9)

    save_table(
        poisson[[
            "image_count",
            "method",
            "input_points",
            "final_vertices",
            "final_triangles",
            "connected_components",
            "largest_component_percentage",
            "total_runtime_seconds"
        ]],
        "table20_poisson_reconstruction",
        "Comparative RGB Poisson reconstruction",
        path
    )

    # TABLE 21: Mesh geometry

    path = (
        "image_count_poisson_evaluation/"
        "mesh_geometry_metrics.csv"
    )

    meshes = load_csv(path, 9)

    save_table(
        meshes[[
            "image_count",
            "method",
            "chamfer_l1",
            "fscore_0_08",
            "mesh_support_0_08",
            "heldout_recall_0_08",
            "unsupported_fraction_0_08"
        ]],
        "table21_mesh_geometry",
        "Comparative mesh geometric evaluation",
        path
    )

    # TABLE 22: Final refinement

    path = (
        "final_hybrid_refinement_cpu50/"
        "refinement_metrics.csv"
    )

    refinement = load_csv(path, 6)

    save_table(
        refinement[[
            "method",
            "triangles",
            "chamfer_l1",
            "fscore_0_08",
            "original_input_support_0_08",
            "original_input_coverage_0_08",
            "heldout_recall_0_08",
            "area_retained_pct"
        ]],
        "table22_final_refinement",
        "Final hybrid surface refinement",
        path
    )

    # TABLE 23: Final demonstration

    path = "final_demonstration/final_model_metrics.csv"

    final = load_csv(path, 1)

    assert int(final.iloc[0]["triangles"]) == 132201

    save_table(
        final[[
            "model",
            "vertices",
            "triangles",
            "connected_components",
            "largest_component_pct",
            "chamfer_l1",
            "fscore_0_08",
            "surface_support_0_08",
            "input_coverage_0_08",
            "heldout_recall_0_08",
            "watertight"
        ]],
        "table23_final_model",
        "Final RGB architectural demonstration",
        path
    )

    # Consolidate figures without demonstration duplicates.

    figure_dirs = [
        "research_figures",
        "vggt_cpu_scalability",
        "vggt_image_count_alignment",
        "vggt_image_count_geometry",
        "restricted_input_fusion",
        "image_count_poisson_evaluation",
        "final_hybrid_refinement_cpu50/research_figures"
    ]

    for directory in figure_dirs:

        folder = SOURCE / directory

        for path in sorted(folder.glob("*.png")):

            target = (
                OUT / "figures" / directory / path.name
            )

            target.parent.mkdir(
                parents=True, exist_ok=True
            )

            shutil.copy2(path, target)

            assert sha256(path) == sha256(target)

            figures.append({
                "source": path.relative_to(SOURCE).as_posix(),
                "file": target.relative_to(OUT).as_posix(),
                "sha256": sha256(target)
            })

            print("FIGURE:", path.name)

    # Preserve experimental protocols and final reports.

    for path in [
        "vggt_image_count_geometry/experiment_protocol.json",
        "restricted_input_fusion/experiment_protocol.json",
        "image_count_poisson_evaluation/evaluation_protocol.json",
        "final_hybrid_refinement_cpu50/experiment_protocol.json",
        "final_demonstration/final_model_report.json"
    ]:

        source = SOURCE / path
        assert source.is_file(), source

        target = OUT / "metadata" / path
        target.parent.mkdir(parents=True, exist_ok=True)

        shutil.copy2(source, target)

    limitations = """# Research evaluation limitations

- Dataset: Gerrard Hall, one architectural scene.
- Distances are expressed in COLMAP coordinate units.
- COLMAP is not independent geometric ground truth.
- Full-reference hybrid fusion incorporates reference geometry.
- Observation-track restriction is not fresh subset COLMAP reconstruction.
- Held-out reference points differ across image counts.
- CPU75 has only 30 held-out reference points.
- CPU20 and CPU30 are not fully nested.
- CPU scalability measurements represent single runs.
- Confidence values are not calibrated probabilities.
- Surface support is not reconstruction accuracy.
- Refinement parameters were selected experimentally.
- Equivalent final refinement was not applied to every baseline.
- The final demonstration mesh is not watertight.
- CPU100 results remain unavailable locally.
- Original tables are preserved as historical experimental evidence.
- Table 11 is reserved pending review of higher-density POCO evidence.
"""

    (OUT / "research_limitations.md").write_text(
        limitations, encoding="utf-8"
    )

    combined = limitations + "\n\n" + "\n\n".join(
        t["markdown"] for t in tables
    )

    (OUT / "all_research_tables.md").write_text(
        combined, encoding="utf-8"
    )

    manifest = {
        "tables": [
            {k: v for k, v in t.items() if k != "markdown"}
            for t in tables
        ],
        "figures": figures,
        "poco_evidence_inventory": poco_inventory,
        "pending_table": "table11_higher_density_poco",
        "cpu100": "deferred"
    }

    (OUT / "research_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8"
    )

    checksums = []

    for path in sorted(OUT.rglob("*")):

        if path.is_file():

            checksums.append(
                f"{sha256(path)}  "
                f"{path.relative_to(OUT).as_posix()}"
            )

    (OUT / "checksums.sha256").write_text(
        "\n".join(checksums) + "\n",
        encoding="utf-8"
    )

    print("\nFINAL RESEARCH CONSOLIDATION: COMPLETED")
    print("Tables:", len(tables))
    print("Figures:", len(figures))
    print("POCO candidate CSV files:", len(poco_inventory))
    print("Checksummed files:", len(checksums))
    print("Saved:", OUT)


if __name__ == "__main__":
    main()
