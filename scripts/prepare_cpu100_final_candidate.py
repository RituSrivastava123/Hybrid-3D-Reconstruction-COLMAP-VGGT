
"""Prepare and evaluate the CPU100 final reconstruction candidate."""

import sys
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import open3d as o3d
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluate_vggt_image_count_geometry import evaluate_geometry

SOURCE = ROOT / "outputs/final_hybrid_refinement_cpu100"

GEOMETRY = ROOT / "outputs/vggt_image_count_geometry_100"

OUTPUT = ROOT / "outputs/final_demonstration_cpu100"

SEED = 42
SAMPLES = 100000
THRESHOLD = 0.08
MIN_TRIANGLES = 50

assert not OUTPUT.exists(), OUTPUT

mesh = o3d.io.read_triangle_mesh(
    str(SOURCE / "cleaned_d08.ply")
)

assert len(mesh.triangles) == 77521
assert mesh.has_vertex_colors()

original_triangles = len(mesh.triangles)
original_area = mesh.get_surface_area()

labels, counts, areas = (
    mesh.cluster_connected_triangles()
)

labels = np.asarray(labels)
counts = np.asarray(counts)

print("===== CPU100 COMPONENT AUDIT =====")
print("Original components:", len(counts))
print("Original triangles:", original_triangles)

remove = counts[labels] < MIN_TRIANGLES

print("Triangles to remove:", int(remove.sum()))

mesh.remove_triangles_by_mask(remove)
mesh.remove_unreferenced_vertices()
mesh.compute_vertex_normals()

assert len(mesh.triangles) > 0
assert mesh.has_vertex_colors()

assert np.isfinite(
    np.asarray(mesh.vertices)
).all()

assert np.isfinite(
    np.asarray(mesh.vertex_colors)
).all()

_, final_counts, _ = (
    mesh.cluster_connected_triangles()
)

final_counts = np.asarray(final_counts)

assert final_counts.min() >= MIN_TRIANGLES

reference_cloud = o3d.io.read_point_cloud(
    str(GEOMETRY / "baseline_colmap_full_rgb.ply")
)

input_cloud = o3d.io.read_point_cloud(
    str(GEOMETRY / "cpu100/hybrid_p75_rgb.ply")
)

reference = np.asarray(reference_cloud.points).copy()
input_points = np.asarray(input_cloud.points).copy()

assert len(reference) == 43188
assert len(input_points) == 40022

ref_tree = cKDTree(reference)
input_tree = cKDTree(input_points)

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

sample_tree = cKDTree(points)

support_dist, _ = input_tree.query(
    points, k=1, workers=2
)

coverage_dist, _ = sample_tree.query(
    input_points, k=1, workers=2
)

report = {
    "model": "CPU100 Hybrid D08",
    "image_count": 100,
    "minimum_component_triangles": MIN_TRIANGLES,
    "vertices": len(mesh.vertices),
    "triangles": len(mesh.triangles),
    "removed_triangles":
        original_triangles - len(mesh.triangles),
    "connected_components": len(final_counts),
    "largest_component_pct": float(
        100 * final_counts.max() /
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
        np.mean(support_dist <= THRESHOLD)
    ),
    "input_coverage_0_08": float(
        np.mean(coverage_dist <= THRESHOLD)
    ),
    "heldout_points": 0,
    "heldout_applicable": False,
    "heldout_recall_0_08": None,
    "independent_ground_truth": False,
    "distance_units": "COLMAP coordinate units",
    "seed": SEED,
    "samples": SAMPLES,
    **metrics
}

OUTPUT.mkdir(parents=True)

assert o3d.io.write_triangle_mesh(
    str(OUTPUT / "final_hybrid_rgb_mesh.ply"),
    mesh
)

assert o3d.io.write_point_cloud(
    str(OUTPUT / "final_hybrid_rgb_pointcloud.ply"),
    input_cloud
)

(OUTPUT / "final_model_report.json").write_text(
    json.dumps(report, indent=2, allow_nan=False),
    encoding="utf-8"
)

pd.DataFrame([report]).to_csv(
    OUTPUT / "final_model_metrics.csv",
    index=False
)

checksums = []

for path in sorted(OUTPUT.iterdir()):

    if path.is_file():

        with path.open("rb") as f:
            digest = hashlib.file_digest(
                f, "sha256"
            ).hexdigest()

        checksums.append(
            f"{digest}  {path.name}"
        )

(OUTPUT / "checksums.sha256").write_text(
    "\n".join(checksums) + "\n",
    encoding="ascii"
)

print("\n===== CPU100 FINAL CANDIDATE =====")

for key, value in report.items():
    print(key, ":", value)

print("\nCPU100 FINAL CANDIDATE: COMPLETED")
print("Saved:", OUTPUT)
