import copy
import json
from pathlib import Path

import numpy as np
import open3d as o
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent

out = ROOT / "outputs/comparative_surface_refinement_stride4"

assert not out.exists()

cloud_path = (
    ROOT / "outputs/fusion_rgb_integrated_stride4/"
    "fusion_v1_p75_rgb.ply"
)

cloud = o.io.read_point_cloud(str(cloud_path))
points = np.asarray(cloud.points)

assert len(points) == 31782
assert np.isfinite(points).all()

tree = cKDTree(points)

sources = {
    "poisson": ROOT / "outputs/poisson_meshes_stride4/fusion_v1_p75_poisson.ply",
    "poco": ROOT / "outputs/poco_meshes_stride4/fusion_v1_p75_poco_res256.ply"
}

for path in sources.values():
    assert path.is_file(), path

out.mkdir(parents=True, exist_ok=False)

results = []

for algorithm, path in sources.items():

    mesh = o.io.read_triangle_mesh(str(path))

    assert len(mesh.triangles) > 0

    vertices = np.asarray(mesh.vertices)

    assert np.isfinite(vertices).all()

    distances, _ = tree.query(
        vertices, k=1, workers=2
    )

    original_area = mesh.get_surface_area()
    original_triangles = len(mesh.triangles)

    for name, threshold in [
        ("original", None),
        ("d08", 0.08),
        ("d12", 0.12),
        ("d16", 0.16),
        ("d20", 0.20)
    ]:

        refined = copy.deepcopy(mesh)

        if threshold is not None:

            refined.remove_vertices_by_mask(
                distances > threshold
            )

            refined.remove_unreferenced_vertices()

        assert len(refined.triangles) > 0

        refined.compute_vertex_normals()

        _, counts, _ = (
            refined.cluster_connected_triangles()
        )

        area = refined.get_surface_area()

        result = {
            "algorithm": algorithm,
            "experiment": name,
            "threshold": threshold,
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
            )
        }

        assert o.io.write_triangle_mesh(
            str(out / f"{algorithm}_{name}.ply"),
            refined
        )

        results.append(result)

        print(f"\n===== {algorithm.upper()} {name.upper()} =====")

        for key, value in result.items():
            print(key, ":", value)

assert len(results) == 10

(out / "refinement_summary.json").write_text(
    json.dumps(results, indent=2)
)

print("\nCOMPARATIVE SURFACE REFINEMENT: COMPLETED")
print("Saved:", out)
