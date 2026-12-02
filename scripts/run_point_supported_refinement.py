import copy
import csv
import json
from pathlib import Path

import numpy as np
import open3d as o
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent

out = ROOT / "outputs/point_supported_refinement"

assert not out.exists(), "Output directory already exists"

mesh_path = (
    ROOT / "outputs/poisson_meshes_stride1/"
    "fusion_v1_p75_poisson.ply"
)

cloud_path = (
    ROOT / "outputs/fusion_rgb_full_density_p75/"
    "fusion_v1_p75_rgb.ply"
)

assert mesh_path.is_file()
assert cloud_path.is_file()

mesh = o.io.read_triangle_mesh(str(mesh_path))
cloud = o.io.read_point_cloud(str(cloud_path))

points = np.asarray(cloud.points)
vertices = np.asarray(mesh.vertices)

assert len(points) == 40957
assert len(vertices) == 55025
assert np.isfinite(points).all()
assert np.isfinite(vertices).all()
assert mesh.has_vertex_colors()

tree = cKDTree(points)

distances, _ = tree.query(
    vertices, k=1, workers=2
)

original_area = mesh.get_surface_area()
original_triangles = len(mesh.triangles)

print("===== POINT SUPPORTED SURFACE REFINEMENT =====")

print("Input points:", len(points))
print("Original vertices:", len(vertices))
print("Original triangles:", original_triangles)

for p in [25, 50, 75, 90, 95, 99]:
    print(
        f"Distance P{p}:",
        float(np.percentile(distances, p))
    )

out.mkdir(parents=True, exist_ok=False)

results = []

experiments = [
    ("original", None),
    ("d08", 0.08),
    ("d12", 0.12),
    ("d16", 0.16),
    ("d20", 0.20)
]

for name, threshold in experiments:

    refined = copy.deepcopy(mesh)

    if threshold is not None:

        refined.remove_vertices_by_mask(
            distances > threshold
        )

        refined.remove_unreferenced_vertices()

    assert len(refined.vertices) > 0
    assert len(refined.triangles) > 0
    assert refined.has_vertex_colors()

    refined.compute_vertex_normals()

    _, counts, _ = (
        refined.cluster_connected_triangles()
    )

    counts = np.asarray(counts)

    area = refined.get_surface_area()

    result = {
        "experiment": name,
        "distance_threshold": threshold,
        "vertices": len(refined.vertices),
        "triangles": len(refined.triangles),
        "connected_components": len(counts),
        "largest_component_pct": float(
            100 * counts.max() /
            len(refined.triangles)
        ),
        "surface_area": float(area),
        "surface_area_retained_pct": float(
            100 * area / original_area
        ),
        "triangles_removed_pct": float(
            100 * (
                1 - len(refined.triangles) /
                original_triangles
            )
        ),
        "has_rgb": bool(
            refined.has_vertex_colors()
        )
    }

    path = out / f"full_density_poisson_{name}.ply"

    assert o.io.write_triangle_mesh(
        str(path), refined
    )

    results.append(result)

    print(f"\n===== {name.upper()} =====")

    for key, value in result.items():
        print(key, ":", value)

with (out / "refinement_summary.csv").open(
    "w", newline=""
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(results[0].keys())
    )

    writer.writeheader()
    writer.writerows(results)

report = {
    "source": str(mesh_path),
    "support_cloud": str(cloud_path),
    "distance_units": "COLMAP coordinate units",
    "method": "nearest_neighbor_vertex_trimming",
    "distance_percentiles": {
        str(p): float(np.percentile(distances, p))
        for p in [25, 50, 75, 90, 95, 99]
    },
    "results": results
}

(out / "refinement_summary.json").write_text(
    json.dumps(report, indent=2)
)

print("\nPOINT SUPPORTED REFINEMENT: COMPLETED")
print("Saved:", out)
