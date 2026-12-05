
"""Extend comparative Poisson mesh evaluation to CPU100."""

import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import open3d as o3d
from scipy.spatial import cKDTree

import evaluate_image_count_poisson as base

ROOT = Path(__file__).resolve().parent.parent

SOURCE = ROOT / "outputs/image_count_poisson_100"

GEOMETRY = ROOT / "outputs/vggt_image_count_geometry_100"

PREVIOUS = ROOT / "outputs/image_count_poisson_evaluation"

OUTPUT = ROOT / "outputs/image_count_poisson_evaluation_100"

COUNTS = [30, 50, 75, 100]

METHODS = [
    "Restricted_COLMAP",
    "VGGT_only",
    "Restricted_Hybrid"
]

assert not OUTPUT.exists(), OUTPUT

assert base.SEED == 42
assert base.SAMPLES == 100000
assert base.THRESHOLD == 0.08

previous = pd.read_csv(
    PREVIOUS / "mesh_geometry_metrics.csv"
)

assert len(previous) == 9

inputs = {
    "Restricted_COLMAP":
        GEOMETRY / "baseline_colmap_full_rgb.ply",

    "VGGT_only":
        GEOMETRY / "cpu100/vggt_only_p75_rgb.ply",

    "Restricted_Hybrid":
        GEOMETRY / "cpu100/hybrid_p75_rgb.ply"
}

reference = base.load_points(
    inputs["Restricted_COLMAP"]
)

assert len(reference) == 43188

ref_tree = cKDTree(reference)

coverage = pd.read_csv(
    ROOT / "outputs/vggt_observation_coverage_100/"
    "observation_coverage_metrics.csv"
)

coverage100 = coverage[
    coverage["image_count"] == 100
]

assert len(coverage100) == 1
assert int(coverage100.iloc[0]["unseen_points"]) == 0
assert int(coverage100.iloc[0]["multi_view_points"]) == 43188

OUTPUT.mkdir(parents=True)

rows = []

for method in METHODS:

    start = perf_counter()

    print(f"\n===== CPU100 {method} =====")

    folder = SOURCE / "cpu100" / method

    report = json.loads(
        (folder / "mesh_report.json").read_text()
    )

    mesh = o3d.io.read_triangle_mesh(
        str(folder / "poisson_rgb.ply")
    )

    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    colors = np.asarray(mesh.vertex_colors)

    assert len(vertices) == report["final_vertices"]
    assert len(triangles) == report["final_triangles"]

    assert len(vertices) > 0
    assert len(triangles) > 0

    assert np.isfinite(vertices).all()

    assert triangles.min() >= 0
    assert triangles.max() < len(vertices)

    assert mesh.has_vertex_colors()
    assert colors.shape == vertices.shape
    assert np.isfinite(colors).all()
    assert colors.min() >= 0
    assert colors.max() <= 1

    o3d.utility.random.seed(base.SEED)

    sampled = mesh.sample_points_uniformly(
        number_of_points=base.SAMPLES
    )

    points = np.asarray(sampled.points).copy()

    assert len(points) == base.SAMPLES
    assert np.isfinite(points).all()

    metrics = base.evaluate_geometry(
        points,
        reference,
        ref_tree
    )

    source = base.load_points(inputs[method])

    assert len(source) == report["input_points"]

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

    result = {
        "image_count": 100,
        "method": method,
        "vertices": len(vertices),
        "triangles": len(triangles),
        "input_points": len(source),
        "sample_count": base.SAMPLES,
        "seed": base.SEED,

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
            np.mean(support_dist <= base.THRESHOLD)
        ),

        "unsupported_fraction_0_08": float(
            np.mean(support_dist > base.THRESHOLD)
        ),

        "input_coverage_0_08": float(
            np.mean(input_dist <= base.THRESHOLD)
        ),

        "support_mean_distance": float(
            support_dist.mean()
        ),

        "support_p95_distance": float(
            np.percentile(support_dist, 95)
        ),

        "heldout_points": 0,

        # Undefined because the held-out set is empty.
        "heldout_recall_0_08": np.nan,
        "heldout_mean_distance": np.nan,

        **metrics,

        "evaluation_runtime_seconds":
            perf_counter() - start
    }

    assert set(result) == set(previous.columns)

    rows.append(result)

    print("Chamfer:", result["chamfer_l1"])
    print("F-score:", result["fscore_0_08"])
    print("Mesh support:", result["mesh_support_0_08"])
    print("Held-out recall: N/A")

    print("MESH EVALUATION: PASSED")

    del mesh, sampled, points
    gc.collect()

current = pd.DataFrame(rows)

assert len(current) == 3

assert current["heldout_recall_0_08"].isna().all()

current.to_csv(
    OUTPUT / "cpu100_mesh_geometry_metrics.csv",
    index=False
)

combined = pd.concat(
    [previous, current],
    ignore_index=True
)

assert len(combined) == 12

combined.to_csv(
    OUTPUT / "mesh_geometry_metrics.csv",
    index=False
)

base.OUTPUT = OUTPUT
base.COUNTS = COUNTS
base.METHODS = METHODS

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
        "largest_component_percentage",
        "Largest component (%)",
        "mesh_connectedness.png"
    ),
    (
        "unsupported_fraction_0_08",
        "Unsupported surface fraction",
        "mesh_unsupported_fraction.png"
    )
]

for args in plots:
    base.plot_comparison(combined, *args)

# Held-out plot excludes CPU100, rather than showing
# undefined values as zero.

base.COUNTS = [30, 50, 75]

base.plot_comparison(
    previous,
    "heldout_recall_0_08",
    "Held-out recall at 0.08",
    "mesh_heldout_recall.png"
)

protocol = {
    "image_counts": COUNTS,
    "methods": METHODS,
    "samples_per_mesh": base.SAMPLES,
    "sampling": "Uniform triangle surface sampling",
    "random_seed": base.SEED,
    "reference_points": len(reference),
    "independent_ground_truth": False,
    "distance_units": "COLMAP coordinate units",
    "support_threshold": base.THRESHOLD,
    "cpu100_heldout_points": 0,
    "cpu100_heldout_applicable": False,
    "cpu100_heldout_metrics": None,
    "heldout_plot_image_counts": [30, 50, 75],
    "previous_results_reused": True
}

(OUTPUT / "evaluation_protocol.json").write_text(
    json.dumps(protocol, indent=2),
    encoding="utf-8"
)

print("\n===== FINAL CPU100 MESH RESULTS =====")

print(current[[
    "method",
    "triangles",
    "chamfer_l1",
    "fscore_0_08",
    "mesh_support_0_08",
    "input_coverage_0_08",
    "heldout_recall_0_08"
]].round(6).to_string(index=False))

print("\nALL 12 MESH EVALUATION RECORDS AVAILABLE")
print("CPU100 MESH EVALUATION: COMPLETED")
print("Saved:", OUTPUT)
