import json
from pathlib import Path

import numpy as np
import open3d as o
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent

source = ROOT / "outputs/comparative_surface_refinement_stride4"

out = ROOT / "outputs/optimized_rgb_meshes_stride4"

assert not out.exists(), "Output directory already exists"

cloud = o.io.read_point_cloud(
    str(
        ROOT / "outputs/fusion_rgb_integrated_stride4/"
        "fusion_v1_p75_rgb.ply"
    )
)

assert cloud.has_colors()

points = np.asarray(cloud.points)
colors = np.asarray(cloud.colors)

assert len(points) == 31782
assert np.isfinite(points).all()
assert np.isfinite(colors).all()

tree = cKDTree(points)

out.mkdir(parents=True, exist_ok=False)

results = []

for algorithm in ["poisson", "poco"]:

    path = source / f"{algorithm}_d08.ply"

    assert path.is_file()

    mesh = o.io.read_triangle_mesh(str(path))

    vertices = np.asarray(mesh.vertices).copy()
    triangles = np.asarray(mesh.triangles).copy()

    assert len(vertices) > 0
    assert len(triangles) > 0

    distances, indices = tree.query(
        vertices, k=1, workers=2
    )

    supported = distances <= 0.08 + 1e-7

    vertex_colors = np.full(
        (len(vertices), 3), 0.5
    )

    vertex_colors[supported] = (
        colors[indices[supported]]
    )

    mesh.vertex_colors = (
        o.utility.Vector3dVector(vertex_colors)
    )

    mesh.compute_vertex_normals()

    np.testing.assert_array_equal(
        vertices, np.asarray(mesh.vertices)
    )

    np.testing.assert_array_equal(
        triangles, np.asarray(mesh.triangles)
    )

    target = out / f"{algorithm}_d08_rgb.ply"

    assert o.io.write_triangle_mesh(
        str(target), mesh
    )

    saved = o.io.read_triangle_mesh(str(target))

    assert saved.has_vertex_colors()

    np.testing.assert_allclose(
        vertices, np.asarray(saved.vertices),
        rtol=0, atol=1e-7
    )

    np.testing.assert_array_equal(
        triangles, np.asarray(saved.triangles)
    )

    result = {
        "algorithm": algorithm,
        "refinement": "d08",
        "vertices": len(vertices),
        "triangles": len(triangles),
        "colored_vertices": int(supported.sum()),
        "color_coverage_pct": float(
            100 * supported.mean()
        ),
        "mean_color_transfer_distance": float(
            distances.mean()
        ),
        "maximum_color_transfer_distance": float(
            distances.max()
        ),
        "geometry_unchanged": True,
        "has_rgb": True
    }

    results.append(result)

    print(f"\n===== {algorithm.upper()} D08 RGB =====")

    for key, value in result.items():
        print(key, ":", value)

(out / "color_transfer_report.json").write_text(
    json.dumps(results, indent=2)
)

print("\nOPTIMIZED RGB MESH GENERATION: COMPLETED")
print("Saved:", out)
