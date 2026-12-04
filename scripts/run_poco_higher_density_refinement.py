import copy
import csv
import json
from pathlib import Path

import numpy as np
import open3d as o
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent

out = ROOT / "outputs/poco_higher_density_refinement"

assert not out.exists(), "Output directory already exists"

source = ROOT / "outputs/poco_density_meshes/density_res256"

cloud_paths = {
    2: ROOT / "outputs/fusion_rgb_integrated_stride2/fusion_v1_p75_rgb.ply",
    1: ROOT / "outputs/fusion_rgb_full_density_p75/fusion_v1_p75_rgb.ply"
}

expected_points = {
    2: 37630,
    1: 40957
}

expected_vertices = {
    2: 59803,
    1: 62131
}

expected_triangles = {
    2: 119388,
    1: 124020
}

experiments = [
    ("original", None),
    ("d08", 0.08),
    ("d12", 0.12),
    ("d16", 0.16),
    ("d20", 0.20)
]

for stride in [2, 1]:
    assert cloud_paths[stride].is_file()

    assert (
        source / f"fusion_p75_stride{stride}_poco_res256.ply"
    ).is_file()

out.mkdir(parents=True, exist_ok=False)

results = []
diagnostics = []

print("===== HIGHER-DENSITY POCO REFINEMENT =====")

for stride in [2, 1]:

    cloud = o.io.read_point_cloud(
        str(cloud_paths[stride])
    )

    points = np.asarray(cloud.points)

    assert len(points) == expected_points[stride]
    assert np.isfinite(points).all()

    tree = cKDTree(points)

    mesh = o.io.read_triangle_mesh(
        str(
            source /
            f"fusion_p75_stride{stride}_poco_res256.ply"
        )
    )

    vertices = np.asarray(mesh.vertices)

    assert len(vertices) == expected_vertices[stride]
    assert len(mesh.triangles) == expected_triangles[stride]
    assert np.isfinite(vertices).all()

    distances, _ = tree.query(
        vertices, k=1, workers=2
    )

    original_area = mesh.get_surface_area()
    original_triangles = len(mesh.triangles)

    diagnostic = {
        "stride": stride,
        "input_points": len(points),
        "distance_p25": float(np.percentile(distances, 25)),
        "distance_p50": float(np.percentile(distances, 50)),
        "distance_p75": float(np.percentile(distances, 75)),
        "distance_p90": float(np.percentile(distances, 90)),
        "distance_p95": float(np.percentile(distances, 95)),
        "distance_p99": float(np.percentile(distances, 99))
    }

    diagnostics.append(diagnostic)

    print(f"\n===== STRIDE {stride} DIAGNOSTICS =====")

    for key, value in diagnostic.items():
        print(key, ":", value)

    for name, threshold in experiments:

        refined = copy.deepcopy(mesh)

        if threshold is not None:

            refined.remove_vertices_by_mask(
                distances > threshold
            )

            refined.remove_unreferenced_vertices()

        assert len(refined.vertices) > 0
        assert len(refined.triangles) > 0

        refined.compute_vertex_normals()

        _, counts, _ = (
            refined.cluster_connected_triangles()
        )

        area = refined.get_surface_area()

        result = {
            "algorithm": "poco",
            "stride": stride,
            "experiment": name,
            "threshold": threshold,
            "input_points": len(points),
            "vertices": len(refined.vertices),
            "triangles": len(refined.triangles),
            "connected_components": len(counts),
            "largest_component_pct": float(
                100 * max(counts) /
                len(refined.triangles)
            ),
            "surface_area": float(area),
            "surface_area_retained_pct": float(
                100 * area / original_area
            ),
            "triangles_retained_pct": float(
                100 * len(refined.triangles) /
                original_triangles
            ),
            "watertight": bool(
                refined.is_watertight()
            )
        }

        target = out / (
            f"poco_stride{stride}_{name}.ply"
        )

        assert o.io.write_triangle_mesh(
            str(target), refined
        )

        results.append(result)

        print(
            f"\n===== STRIDE {stride} "
            f"{name.upper()} ====="
        )

        for key, value in result.items():
            print(key, ":", value)

assert len(results) == 10

with (out / "refinement_summary.csv").open(
    "w", newline=""
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(results[0].keys())
    )

    writer.writeheader()
    writer.writerows(results)

(out / "refinement_summary.json").write_text(
    json.dumps(results, indent=2)
)

(out / "distance_diagnostics.json").write_text(
    json.dumps(diagnostics, indent=2)
)

print("\nHIGHER-DENSITY POCO REFINEMENT: COMPLETED")
print("Mesh variants:", len(results))
print("Saved:", out)
