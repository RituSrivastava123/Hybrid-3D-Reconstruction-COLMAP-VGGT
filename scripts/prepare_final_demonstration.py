
"""Prepare and validate the final RGB architectural demonstration mesh."""

import json
import shutil
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import open3d as o3d

from scipy.spatial import cKDTree

from evaluate_vggt_image_count_geometry import evaluate_geometry


ROOT = Path(__file__).resolve().parent.parent

SOURCE = ROOT / "outputs/final_hybrid_refinement_cpu50"

OUTPUT = ROOT / "outputs/final_demonstration"

REFERENCE = (
    ROOT / "outputs/vggt_image_count_geometry"
    / "baseline_colmap_full_rgb.ply"
)

INPUT_CLOUD = (
    ROOT / "outputs/restricted_input_fusion/cpu50"
    / "restricted_hybrid_rgb.ply"
)

HELDOUT = (
    ROOT / "outputs/restricted_input_fusion/cpu50"
    / "heldout_reference_rgb.ply"
)

MIN_TRIANGLES = 50
SAMPLES = 100000
SEED = 42


def load_points(path):

    assert path.is_file(), path

    cloud = o3d.io.read_point_cloud(str(path))

    points = np.asarray(cloud.points).copy()

    assert len(points) > 0
    assert np.isfinite(points).all()

    return points


def main():

    assert not OUTPUT.exists(), OUTPUT

    mesh = o3d.io.read_triangle_mesh(
        str(SOURCE / "cleaned_d08.ply")
    )

    assert len(mesh.triangles) == 132860
    assert mesh.has_vertex_colors()

    original_area = mesh.get_surface_area()

    labels, counts, areas = (
        mesh.cluster_connected_triangles()
    )

    labels = np.asarray(labels)
    counts = np.asarray(counts)

    remove_mask = counts[labels] < MIN_TRIANGLES

    removed_triangles = int(remove_mask.sum())

    assert removed_triangles == 659

    mesh.remove_triangles_by_mask(remove_mask)
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()

    assert len(mesh.triangles) == 132201
    assert mesh.has_vertex_colors()

    vertices = np.asarray(mesh.vertices)
    colors = np.asarray(mesh.vertex_colors)

    assert np.isfinite(vertices).all()
    assert np.isfinite(colors).all()
    assert colors.shape == vertices.shape
    assert colors.min() >= 0
    assert colors.max() <= 1

    _, final_counts, _ = (
        mesh.cluster_connected_triangles()
    )

    reference = load_points(REFERENCE)
    source_points = load_points(INPUT_CLOUD)
    heldout = load_points(HELDOUT)

    assert len(reference) == 43188
    assert len(source_points) == 33252
    assert len(heldout) == 890

    o3d.utility.random.seed(SEED)

    sampled = mesh.sample_points_uniformly(
        number_of_points=SAMPLES
    )

    points = np.asarray(sampled.points)

    metrics = evaluate_geometry(
        points,
        reference,
        cKDTree(reference)
    )

    support_dist, _ = cKDTree(
        source_points
    ).query(points, workers=2)

    sample_tree = cKDTree(points)

    coverage_dist, _ = sample_tree.query(
        source_points, workers=2
    )

    heldout_dist, _ = sample_tree.query(
        heldout, workers=2
    )

    report = {
        "model": "CPU50 Hybrid D08",
        "image_count": 50,
        "minimum_component_triangles": MIN_TRIANGLES,
        "vertices": len(mesh.vertices),
        "triangles": len(mesh.triangles),
        "removed_triangles": removed_triangles,
        "connected_components": len(final_counts),
        "largest_component_pct": float(
            100 * max(final_counts) /
            len(mesh.triangles)
        ),
        "surface_area": float(
            mesh.get_surface_area()
        ),
        "surface_area_retained_pct": float(
            100 * mesh.get_surface_area() /
            original_area
        ),
        "has_rgb": bool(mesh.has_vertex_colors()),
        "watertight": bool(mesh.is_watertight()),
        "surface_support_0_08": float(
            np.mean(support_dist <= 0.08)
        ),
        "input_coverage_0_08": float(
            np.mean(coverage_dist <= 0.08)
        ),
        "heldout_recall_0_08": float(
            np.mean(heldout_dist <= 0.08)
        ),
        "independent_ground_truth": False,
        "distance_units": "COLMAP coordinate units",
        "seed": SEED,
        "samples": SAMPLES,
        **metrics
    }

    OUTPUT.mkdir(parents=True)

    model_path = OUTPUT / "final_hybrid_rgb_mesh.ply"

    assert o3d.io.write_triangle_mesh(
        str(model_path), mesh
    )

    verified = o3d.io.read_triangle_mesh(
        str(model_path)
    )

    assert len(verified.vertices) == len(mesh.vertices)
    assert len(verified.triangles) == len(mesh.triangles)
    assert verified.has_vertex_colors()

    shutil.copy2(
        SOURCE / "cleaned_hybrid_rgb.ply",
        OUTPUT / "final_hybrid_rgb_pointcloud.ply"
    )

    shutil.copy2(
        SOURCE / "original.ply",
        OUTPUT / "original_poisson_comparison.ply"
    )

    shutil.copy2(
        SOURCE / "refinement_metrics.csv",
        OUTPUT / "refinement_metrics.csv"
    )

    shutil.copytree(
        SOURCE / "research_figures",
        OUTPUT / "research_figures"
    )

    (OUTPUT / "final_model_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    pd.DataFrame([report]).to_csv(
        OUTPUT / "final_model_metrics.csv",
        index=False
    )

    checksums = []

    for path in sorted(OUTPUT.rglob("*")):

        if path.is_file():

            digest = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()

            relative = path.relative_to(
                OUTPUT
            ).as_posix()

            checksums.append(
                f"{digest}  {relative}"
            )

    (OUTPUT / "checksums.sha256").write_text(
        "\n".join(checksums) + "\n",
        encoding="utf-8"
    )

    print("\n===== FINAL DEMONSTRATION MODEL =====")

    for key, value in report.items():
        print(key, ":", value)

    print("\nFINAL DEMONSTRATION PACKAGE: COMPLETED")
    print("Saved:", OUTPUT)


if __name__ == "__main__":
    main()
