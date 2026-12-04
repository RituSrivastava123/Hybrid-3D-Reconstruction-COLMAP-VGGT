
"""Geometric evaluation of comparative RGB Poisson meshes."""

import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import open3d as o3d

from scipy.spatial import cKDTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluate_vggt_image_count_geometry import (
    evaluate_geometry
)


ROOT = Path(__file__).resolve().parent.parent

SOURCE = ROOT / "outputs/image_count_poisson"

GEOMETRY = ROOT / "outputs/vggt_image_count_geometry"

RESTRICTED = ROOT / "outputs/restricted_input_fusion"

OUTPUT = ROOT / "outputs/image_count_poisson_evaluation"

COUNTS = [30, 50, 75]

METHODS = [
    "Restricted_COLMAP",
    "VGGT_only",
    "Restricted_Hybrid",
]

SAMPLES = 100000
SEED = 42
THRESHOLD = 0.08


def load_points(path):

    assert path.is_file(), path

    cloud = o3d.io.read_point_cloud(str(path))

    points = np.asarray(cloud.points).copy()

    assert len(points) > 0
    assert np.isfinite(points).all()

    return points


def input_path(n, method):

    if method == "VGGT_only":

        return (
            GEOMETRY / f"cpu{n}"
            / "vggt_only_p75_rgb.ply"
        )

    filename = (
        "restricted_colmap_rgb.ply"
        if method == "Restricted_COLMAP"
        else "restricted_hybrid_rgb.ply"
    )

    return RESTRICTED / f"cpu{n}" / filename


def evaluate_mesh(n, method, reference, ref_tree):

    start = perf_counter()

    folder = SOURCE / f"cpu{n}" / method

    path = folder / "poisson_rgb.ply"

    report = json.loads(
        (folder / "mesh_report.json").read_text()
    )

    mesh = o3d.io.read_triangle_mesh(str(path))

    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)

    assert len(vertices) == report["final_vertices"]
    assert len(triangles) == report["final_triangles"]

    assert len(vertices) > 0
    assert len(triangles) > 0

    assert np.isfinite(vertices).all()

    assert triangles.min() >= 0
    assert triangles.max() < len(vertices)

    assert mesh.has_vertex_colors()

    colors = np.asarray(mesh.vertex_colors)

    assert colors.shape == vertices.shape
    assert np.isfinite(colors).all()
    assert colors.min() >= 0
    assert colors.max() <= 1

    # Equal sampling budget for every mesh.
    o3d.utility.random.seed(SEED)

    sampled = mesh.sample_points_uniformly(
        number_of_points=SAMPLES
    )

    points = np.asarray(sampled.points).copy()

    assert len(points) == SAMPLES
    assert np.isfinite(points).all()

    metrics = evaluate_geometry(
        points,
        reference,
        ref_tree
    )

    source = load_points(
        input_path(n, method)
    )

    source_tree = cKDTree(source)

    support_dist, _ = source_tree.query(
        points,
        k=1,
        workers=2
    )

    sample_tree = cKDTree(points)

    input_dist, _ = sample_tree.query(
        source,
        k=1,
        workers=2
    )

    heldout = load_points(
        RESTRICTED / f"cpu{n}"
        / "heldout_reference_rgb.ply"
    )

    heldout_dist, _ = sample_tree.query(
        heldout,
        k=1,
        workers=2
    )

    result = {
        "image_count": n,
        "method": method,
        "vertices": len(vertices),
        "triangles": len(triangles),
        "input_points": len(source),
        "sample_count": SAMPLES,
        "seed": SEED,
        "surface_area": float(
            mesh.get_surface_area()
        ),
        "connected_components":
            report["connected_components"],
        "largest_component_percentage":
            report["largest_component_percentage"],
        "has_vertex_colors": True,
        "edge_manifold": bool(
            mesh.is_edge_manifold()
        ),
        "vertex_manifold": bool(
            mesh.is_vertex_manifold()
        ),
        "mesh_support_0_08": float(
            np.mean(support_dist <= THRESHOLD)
        ),
        "unsupported_fraction_0_08": float(
            np.mean(support_dist > THRESHOLD)
        ),
        "input_coverage_0_08": float(
            np.mean(input_dist <= THRESHOLD)
        ),
        "support_mean_distance": float(
            support_dist.mean()
        ),
        "support_p95_distance": float(
            np.percentile(support_dist, 95)
        ),
        "heldout_points": len(heldout),
        "heldout_recall_0_08": float(
            np.mean(heldout_dist <= THRESHOLD)
        ),
        "heldout_mean_distance": float(
            heldout_dist.mean()
        ),
        **metrics,
        "evaluation_runtime_seconds":
            perf_counter() - start,
    }

    print(
        "Chamfer:",
        round(result["chamfer_l1"], 6)
    )

    print(
        "F-score:",
        round(result["fscore_0_08"], 6)
    )

    print(
        "Mesh support:",
        round(result["mesh_support_0_08"], 6)
    )

    print(
        "Held-out recall:",
        round(result["heldout_recall_0_08"], 6)
    )

    del mesh, sampled
    gc.collect()

    return result


def plot_comparison(df, metric, ylabel, filename):

    fig, ax = plt.subplots(figsize=(9, 5))

    x = np.arange(len(COUNTS))
    width = 0.25

    for i, method in enumerate(METHODS):

        subset = (
            df[df["method"] == method]
            .sort_values("image_count")
        )

        ax.bar(
            x + (i - 1) * width,
            subset[metric],
            width=width,
            label=method
        )

    ax.set_xticks(x)
    ax.set_xticklabels(COUNTS)
    ax.set_xlabel("Number of input images")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def main():

    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)

    reference = load_points(
        GEOMETRY / "baseline_colmap_full_rgb.ply"
    )

    assert len(reference) == 43188

    ref_tree = cKDTree(reference)

    OUTPUT.mkdir(parents=True)

    rows = []

    for n in COUNTS:

        for method in METHODS:

            print(
                f"\n===== CPU{n} {method} =====",
                flush=True
            )

            row = evaluate_mesh(
                n, method, reference, ref_tree
            )

            rows.append(row)

            pd.DataFrame(rows).to_csv(
                OUTPUT / "mesh_geometry_metrics.csv",
                index=False
            )

            print("MESH EVALUATION: PASSED")

    df = pd.DataFrame(rows)

    assert len(df) == 9

    plots = [
        (
            "chamfer_l1",
            "Chamfer L1 (COLMAP units)",
            "mesh_chamfer.png"
        ),
        (
            "fscore_0_08",
            "F-score at 0.08",
            "mesh_fscore.png"
        ),
        (
            "mesh_support_0_08",
            "Input point support at 0.08",
            "mesh_support.png"
        ),
        (
            "heldout_recall_0_08",
            "Held-out recall at 0.08",
            "mesh_heldout_recall.png"
        ),
        (
            "largest_component_percentage",
            "Largest component (%)",
            "mesh_connectedness.png"
        ),
        (
            "unsupported_fraction_0_08",
            "Unsupported surface fraction",
            "mesh_unsupported_fraction.png"
        ),
    ]

    for metric, ylabel, filename in plots:

        plot_comparison(
            df, metric, ylabel, filename
        )

    protocol = {
        "image_counts": COUNTS,
        "methods": METHODS,
        "samples_per_mesh": SAMPLES,
        "sampling": "Uniform triangle surface sampling",
        "random_seed": SEED,
        "reference_points": len(reference),
        "independent_ground_truth": False,
        "distance_units": "COLMAP coordinate units",
        "support_threshold": THRESHOLD,
        "heldout_definition":
            "Zero selected-image observations",
        "support_definition":
            "Sampled surface within threshold of input points",
    }

    (OUTPUT / "evaluation_protocol.json").write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8"
    )

    print("\n===== FINAL MESH GEOMETRY RESULTS =====")

    print(df[[
        "image_count",
        "method",
        "chamfer_l1",
        "fscore_0_08",
        "mesh_support_0_08",
        "heldout_recall_0_08",
    ]].to_string(index=False))

    print("\nALL NINE MESHES: VERIFIED")
    print("MESH GEOMETRIC EVALUATION: COMPLETED")
    print("Saved:", OUTPUT)


if __name__ == "__main__":
    main()
